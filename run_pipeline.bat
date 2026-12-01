@echo off
echo ===================================================
echo VLM Pipeline Execution Script (Windows)
echo ===================================================

echo [1/4] Installing dependencies...
pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo Error installing requirements. Exiting.
    exit /b %ERRORLEVEL%
)

echo.
echo [2/4] Running Unit Tests and Sanity Checks...
set PYTHONIOENCODING=utf-8

echo -- Running shape and init checks --
python scripts\sanity_check_shapes.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo -- Running attention mask tests --
python scripts\test_attention_mask.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo -- Running image splicing tests --
python scripts\test_image_splicing.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo.
if "%1"=="--smoke-test" (
    echo [3/3] Running Fast Synthetic Smoke Test on Local GPU...
    python train.py --config configs\stage1_align.yaml --smoke-test
    if %ERRORLEVEL% neq 0 (
        echo Smoke test failed!
        exit /b %ERRORLEVEL%
    )
    echo ===================================================
    echo Smoke test completed successfully! Pipeline is verified.
    echo ===================================================
    exit /b 0
)

echo.
echo [3/4] Running Single Batch Overfit Test...
:: Note: Provide a valid dummy image for the overfit test in real usage. 
:: We create a small temporary dummy image here to ensure it runs out-of-the-box.
python -c "from PIL import Image; Image.new('RGB', (100, 100), color='red').save('dummy_test_image.jpg')"
python scripts\overfit_single_batch.py --config configs\model.yaml --image dummy_test_image.jpg --caption "A red square."
if %ERRORLEVEL% neq 0 (
    echo Overfit test failed! Check the model logic.
    exit /b %ERRORLEVEL%
)
del dummy_test_image.jpg

echo [4/5] Commencing Training Stages...

echo -- Stage 1: Feature Alignment --
python train.py --config configs\stage1_align.yaml %*
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo -- Stage 2: Instruction Tuning --
python train.py --config configs\stage2_instruct.yaml %*
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo -- Stage 3: OCR SFT --
python train.py --config configs\stage3_ocr_sft.yaml %*
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo.
echo [5/5] Generating Training Metrics Plot...
pip install matplotlib
python scripts\plot_metrics.py --output training_metrics.png
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo.
echo ===================================================
echo Pipeline executed successfully! Metrics plot saved.
echo ===================================================
pause
