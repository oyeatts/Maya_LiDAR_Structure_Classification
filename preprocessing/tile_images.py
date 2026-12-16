
from pathlib import Path
from PIL import Image
import numpy as np
import cv2

# -----------------------------
# SETTINGS
# -----------------------------
Image.MAX_IMAGE_PIXELS = None
IMAGE_DIR = Path("D:/Segmentation of Lidar/La_Milpa")
OUTPUT_DIR = Path("tiled_La_Milpa/images")

img = cv2.imread("D:/Segmentation of Lidar/La_Milpa/VAT general_RB25_La_Milpa.tif")

target_width = 1000
h, w = img.shape[:2]
ratio = target_width / float(w)
new_dim = (target_width, int(h * ratio))
resized_aspect = cv2.resize(img, new_dim, interpolation=cv2.INTER_AREA)

cv2.imwrite("La_Milpa.jpg", resized_aspect)

TILE_SIZE = 480
OVERLAP = 0.20

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".tif", ".tiff"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRIDE = int(TILE_SIZE * (1 - OVERLAP))


def get_tile_positions(length, tile_size, stride):

    if length <= tile_size:
        return [0]

    positions = list(range(0, length - tile_size + 1, stride))

    # Ensure the final edge is covered
    last_position = length - tile_size

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


def tile_image(image_path):

    image = Image.open(image_path).convert("RGB")
    image = np.array(image)

    height, width = image.shape[:2]

    x_positions = get_tile_positions(width, TILE_SIZE, STRIDE)
    y_positions = get_tile_positions(height, TILE_SIZE, STRIDE)

    # Pad images smaller than the tile size
    pad_height = max(0, TILE_SIZE - height)
    pad_width = max(0, TILE_SIZE - width)

    if pad_height or pad_width:
        image = np.pad(
            image,
            ((0, pad_height), (0, pad_width), (0, 0)),
            mode="constant",
            constant_values=0
        )

    for row, y in enumerate(y_positions):
        for col, x in enumerate(x_positions):

            image_tile = image[
                y:y + TILE_SIZE,
                x:x + TILE_SIZE
            ]
            
            filename = f"{image_path.stem}_{row}_{col}.png"
            
            Image.fromarray(image_tile).save(
                OUTPUT_DIR / filename
            )


# -----------------------------
# PROCESS IMAGES
# -----------------------------

image_paths = [
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in IMAGE_EXTENSIONS
]

for image_path in image_paths:

    tile_image(image_path)

    print(f"Tiled: {image_path.name}")

print("Tiling complete!")
