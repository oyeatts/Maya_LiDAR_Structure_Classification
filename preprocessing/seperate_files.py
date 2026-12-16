
import os
import shutil

# Main folder containing your TIFF files
source_folder = r"D:\Segmentation of Lidar\Chactun_ML_ready_masks\masks"

# Categories to sort by
categories = ["aguada", "building", "platform"]

# Loop through all files
for filename in os.listdir(source_folder):

    file_path = os.path.join(source_folder, filename)

    # Skip directories and non-TIFF files
    if not os.path.isfile(file_path) or not filename.lower().endswith(".tif"):
        continue

    # Find the identifying word in the filename
    for category in categories:

        if f"_{category}.tif" in filename.lower():

            # Create category folder
            destination_folder = os.path.join(source_folder, category)
            os.makedirs(destination_folder, exist_ok=True)

            # Move file into category folder
            shutil.move(
                file_path,
                os.path.join(destination_folder, filename)
            )

            print(f"Moved {filename} to {category}")
            break

print("File organization complete!")
