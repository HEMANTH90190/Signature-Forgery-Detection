# utils/preprocess.py
import os
from PIL import Image

INPUT_DIR = "data/cedar"
OUTPUT_DIR = "preprocessed/cedar"
IMG_SIZE = (100, 100)  # smaller for faster CPU training

def preprocess_image(img_path, save_path):
    img = Image.open(img_path).convert("L")  # grayscale
    img = img.resize(IMG_SIZE)
    img.save(save_path)

def preprocess_folder(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for signer in os.listdir(input_dir):
        signer_input = os.path.join(input_dir, signer)
        signer_output = os.path.join(output_dir, signer)
        os.makedirs(signer_output, exist_ok=True)
        for file in os.listdir(signer_input):
            if file.endswith(".png"):
                preprocess_image(os.path.join(signer_input, file),
                                 os.path.join(signer_output, file))

if __name__ == "__main__":
    preprocess_folder(INPUT_DIR, OUTPUT_DIR)
    print("✅ Preprocessing done! Images saved in", OUTPUT_DIR)
