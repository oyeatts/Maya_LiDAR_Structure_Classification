
import arcpy
import os
from collections import defaultdict

workspace = r"C:\Users\owenr\OneDrive\WCU\ANTH\Segmentation of Lidar\poly_ready"
arcpy.env.workspace = workspace

# Get all shapefiles
files = arcpy.ListFeatureClasses("tile_*_*.shp")

groups = defaultdict(list)

# Group by tile number
for f in files:
    # Example: tile_5_mask_building_Ready.shp
    parts = f.split("_")
    tile_id = parts[1]  # this gets "5"
    
    groups[tile_id].append(os.path.join(workspace, f))

# Merge each group
for tile_id, fc_list in groups.items():
    out_fc = os.path.join(workspace, f"tile_{tile_id}_merged.shp")
    
    arcpy.management.Merge(fc_list, out_fc)
    print(f"Merged tile {tile_id}")
