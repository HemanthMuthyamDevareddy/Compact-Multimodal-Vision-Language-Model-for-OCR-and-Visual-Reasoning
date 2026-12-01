#!/bin/bash
set -e

# Ensure we are in the correct Kaggle directory
cd /kaggle/working/vlm-project || echo "Directory /kaggle/working/vlm-project not found. Running from current directory."

echo "==================================================="
echo "VLM Pipeline Execution Script (Linux / Kaggle)"
echo "==================================================="

echo "[1/5] Installing dependencies..."
pip install -r requirements.txt

# Clear any stale bytecode from previous runs
echo "Clearing __pycache__..."
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

echo ""
echo "[2/4] Running Unit Tests and Sanity Checks..."
export PYTHONIOENCODING=utf-8

echo "-- Running shape and init checks --"
python scripts/sanity_check_shapes.py

echo "-- Running attention mask tests --"
python scripts/test_attention_mask.py

echo "-- Running image splicing tests --"
python scripts/test_image_splicing.py

if [ "$1" = "--smoke-test" ]; then
    echo ""
    echo "[3/3] Running Fast Synthetic Smoke Test..."
    python train.py --config configs/stage1_align.yaml --smoke-test
    echo "==================================================="
    echo "Smoke test completed successfully! Pipeline is verified."
    echo "==================================================="
    exit 0
fi

echo ""
echo "[3/4] Running Single Batch Overfit Test..."
# Create a dummy image for the test
python -c "from PIL import Image; Image.new('RGB', (100, 100), color='red').save('dummy_test_image.jpg')"
python scripts/overfit_single_batch.py --config configs/model.yaml --image dummy_test_image.jpg --caption "A red square."
rm dummy_test_image.jpg

echo ""
echo "[4/5] Commencing Training Stages..."

echo "-- Stage 1: Feature Alignment --"
accelerate launch --use_deepspeed --deepspeed_config_file deepspeed_config.json --num_processes=2 --mixed_precision fp16 train.py --config configs/stage1_align.yaml

echo "-- Stage 2: Instruction Tuning --"
accelerate launch --use_deepspeed --deepspeed_config_file deepspeed_config.json --num_processes=2 --mixed_precision fp16 train.py --config configs/stage2_instruct.yaml

echo "-- Stage 3: OCR SFT --"
accelerate launch --use_deepspeed --deepspeed_config_file deepspeed_config.json --num_processes=2 --mixed_precision fp16 train.py --config configs/stage3_ocr_sft.yaml

echo ""
echo "[5/5] Generating Training Metrics Plot..."
pip install matplotlib
python scripts/plot_metrics.py --output training_metrics.png

echo ""
echo "==================================================="
echo "Pipeline executed successfully! Metrics plot saved."
echo "==================================================="
