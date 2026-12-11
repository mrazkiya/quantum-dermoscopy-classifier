"""
Side-by-side comparison: raw HAM10000 image vs augmented version.
Layout: 2 rows x 2 cols — 2 class pairs (akiec, mel), left=original, right=augmented.
"""

import os
from pathlib import Path
import random
import glob
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parent / "MNIST10000"
RAW_DIRS = [
    str(DATA_ROOT / "dataset_raw" / "HAM10000_images_part_1"),
    str(DATA_ROOT / "dataset_raw" / "HAM10000_images_part_2"),
]
AUG_DIR = str(DATA_ROOT / "dataset_augmented")
OUTPUT  = str(HERE / "paper" / "figures" / "dataset_comparison.png")

CLASSES = [
    ("akiec", "akiec - original", "akiec - augmented"),
    ("mel",   "mel - original",   "mel - augmented"),
]

IMG_SIZE  = 300
LABEL_H   = 42
PAD       = 20
FONT_SIZE = 22

# --- build raw lookup: ISIC_id -> full path ---
raw_lookup = {}
for d in RAW_DIRS:
    for f in glob.glob(os.path.join(d, "*.jpg")):
        key = os.path.splitext(os.path.basename(f))[0]  # e.g. ISIC_0024306
        raw_lookup[key] = f

def pick_pair(cls):
    """Return (raw_path, aug_path) for a class, matching same base image."""
    aug_files = glob.glob(os.path.join(AUG_DIR, cls, "aug_*.jpg"))
    random.shuffle(aug_files)
    for aug in aug_files:
        # aug filename: aug_N_ISIC_XXXXXXX.jpg
        parts = os.path.basename(aug).split("_", 2)  # ['aug', 'N', 'ISIC_XXXXXXX.jpg']
        if len(parts) < 3:
            continue
        base_id = os.path.splitext(parts[2])[0]       # e.g. ISIC_0031823
        if base_id in raw_lookup:
            return raw_lookup[base_id], aug
    raise FileNotFoundError(f"No matching raw image found for class {cls}")

def load_img(path):
    img = Image.open(path).convert("RGB")
    return img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

def get_font(size):
    for fp in [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf",
               r"C:\Windows\Fonts\calibri.ttf"]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()

font   = get_font(FONT_SIZE)
random.seed(7)

cols = 2
rows = len(CLASSES)
cell_w = IMG_SIZE
cell_h = LABEL_H + IMG_SIZE
canvas_w = PAD + cols * cell_w + (cols - 1) * PAD + PAD
canvas_h = PAD + rows * cell_h + (rows - 1) * PAD + PAD

canvas = Image.new("RGB", (canvas_w, canvas_h), color=(235, 235, 235))
draw   = ImageDraw.Draw(canvas)

for row, (cls, label_raw, label_aug) in enumerate(CLASSES):
    raw_path, aug_path = pick_pair(cls)
    print(f"[{cls}] raw: {os.path.basename(raw_path)} | aug: {os.path.basename(aug_path)}")

    for col, (img_path, label) in enumerate([(raw_path, label_raw), (aug_path, label_aug)]):
        img = load_img(img_path)
        x = PAD + col * (cell_w + PAD)
        y = PAD + row * (cell_h + PAD)

        # Label bar
        bar_color = (40, 80, 140) if col == 0 else (30, 110, 70)
        draw.rectangle([x, y, x + cell_w, y + LABEL_H], fill=bar_color)

        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((x + (cell_w - tw) // 2, y + (LABEL_H - th) // 2),
                  label, fill=(255, 255, 255), font=font)

        canvas.paste(img, (x, y + LABEL_H))

# Vertical divider between columns
div_x = PAD + cell_w + PAD // 2
draw.line([(div_x, PAD // 2), (div_x, canvas_h - PAD // 2)],
          fill=(160, 160, 160), width=2)

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
canvas.save(OUTPUT, dpi=(300, 300))
print(f"\nSaved: {OUTPUT}  ({canvas_w}x{canvas_h} px)")
