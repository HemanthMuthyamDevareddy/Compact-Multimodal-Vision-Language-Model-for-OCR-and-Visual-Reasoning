"""
Setup Sample Datasets

This script generates a miniature, synthetic version of the datasets required for
all 3 training stages. Because the real datasets (LLaVA-Pretrain, DocVQA, etc.)
are hundreds of gigabytes and often require Hugging Face authentication, this 
script creates dummy images and perfectly formatted JSON annotation files so 
you can verify the entire training pipeline end-to-end locally.

When you are ready for real training, replace these folders with the real data.
"""

import json
import os
from PIL import Image, ImageDraw, ImageFont

def create_dummy_image(path, text, color="blue", size=(448, 448)):
    """Creates a simple solid-color image with text."""
    img = Image.new("RGB", size, color=color)
    draw = ImageDraw.Draw(img)
    # Draw simple text in the middle
    draw.text((50, size[1]//2), text, fill="white")
    img.save(path)

def setup_stage1():
    print("Setting up Stage 1 (Alignment) sample data...")
    os.makedirs("data/stage1/images", exist_ok=True)
    
    annotations = []
    for i in range(20):
        img_name = f"align_{i:04d}.jpg"
        create_dummy_image(f"data/stage1/images/{img_name}", f"Stage 1 - Image {i}", "darkblue")
        
        # LLaVA pretrain format
        annotations.append({
            "id": f"s1_{i}",
            "image": img_name,
            "conversations": [
                {"from": "human", "value": "<image>\nDescribe this image."},
                {"from": "gpt", "value": f"This is a dark blue image for alignment testing {i}."}
            ]
        })
        
    with open("data/stage1/chat.json", "w") as f:
        for ann in annotations:
            f.write(json.dumps(ann) + "\n")

def setup_stage2():
    print("Setting up Stage 2 (Instruction) sample data...")
    os.makedirs("data/stage2/images", exist_ok=True)
    
    annotations = []
    for i in range(20):
        img_name = f"instruct_{i:04d}.jpg"
        create_dummy_image(f"data/stage2/images/{img_name}", f"Stage 2 - Image {i}", "darkgreen")
        
        # LLaVA instruct format
        annotations.append({
            "id": f"s2_{i}",
            "image": img_name,
            "conversations": [
                {"from": "human", "value": "<image>\nWhat is the color of the background?"},
                {"from": "gpt", "value": "The background color is dark green."},
                {"from": "human", "value": "Are there any objects?"},
                {"from": "gpt", "value": "No, it is just a solid color with some text."}
            ]
        })
        
    with open("data/stage2/llava_instruct.json", "w") as f:
        json.dump(annotations, f, indent=2)

def setup_stage3():
    print("Setting up Stage 3 (OCR) sample data...")
    os.makedirs("data/stage3/images", exist_ok=True)
    
    annotations = []
    for i in range(20):
        img_name = f"ocr_{i:04d}.jpg"
        create_dummy_image(f"data/stage3/images/{img_name}", f"Invoice #{i*100}\nTotal: ${i*10}.00", "darkred")
        
        # DocVQA format
        annotations.append({
            "questionId": i,
            "image": img_name,
            "question": "What is the total amount on the invoice?",
            "answers": [f"${i*10}.00"]
        })
        
    with open("data/stage3/docvqa_train.json", "w") as f:
        json.dump(annotations, f, indent=2)

if __name__ == "__main__":
    print("========================================")
    print("GENERATING SAMPLE DATASETS")
    print("========================================")
    setup_stage1()
    setup_stage2()
    setup_stage3()
    print("Done! Dummy datasets created in data/stage1, data/stage2, and data/stage3.")
