
import os
import rasterio
import numpy as np

# Main directory
base_folder = r"Chactun_ML_ready_masks\masks"

# Assign class values
categories = {
    "building": 1,
    "platform": 2,
    "aguada": 3
}

# Create output directory
output_folder = os.path.join(base_folder, "classified_masks")
os.makedirs(output_folder, exist_ok=True)

# Process each category
for category, class_value in categories.items():

    input_folder = os.path.join(base_folder, category)

    output_category_folder = os.path.join(output_folder, category)
    os.makedirs(output_category_folder, exist_ok=True)

    # Process each TIFF file
    for filename in os.listdir(input_folder):

        if not filename.lower().endswith(".tif"):
            continue

        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_category_folder, filename)

        # Open raster
        with rasterio.open(input_path) as src:

            # Read image
            image = src.read()

            # Save original pixel values before changing them
            original = image.copy()

            # Background (255) becomes 0
            image[original == 255] = 0

            # Original feature pixels (0) become their assigned class
            image[original == 0] = class_value

            # Preserve metadata
            profile = src.profile.copy()
            profile.update(dtype=rasterio.uint8)

            # Save classified raster
            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(image.astype(np.uint8))

        print(f"Processed {filename}: Class {class_value}")

print("All masks successfully converted!")
