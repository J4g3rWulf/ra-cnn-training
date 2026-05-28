from PIL import Image, ImageOps
import os

# Configuração
DATA_DIR = "./images/train"       # Pasta de origem (estrutura de subpastas por classe)
OUTPUT_DIR = "./images/train_resized"  # Pasta de saída (não sobrescreve os originais)
TARGET_SIZE = (256, 256)          # Compatível com IMAGE_SIZE do trainer

for root, dirs, files in os.walk(DATA_DIR):
    for filename in files:
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            filepath = os.path.join(root, filename)

            # Mantém estrutura de subpastas na saída
            relative = os.path.relpath(filepath, DATA_DIR)
            out_path = os.path.join(OUTPUT_DIR, relative)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            try:
                img = Image.open(filepath)
                img = ImageOps.exif_transpose(img)   # Corrige orientação EXIF
                img = img.convert("RGB")
                img.thumbnail(TARGET_SIZE, Image.Resampling.LANCZOS)
                img_padded = ImageOps.pad(img, TARGET_SIZE, color=(128, 128, 128))
                img_padded.save(out_path, quality=90)
                print(f"OK: {relative}")
            except Exception as e:
                print(f"ERRO em {filepath}: {e}")