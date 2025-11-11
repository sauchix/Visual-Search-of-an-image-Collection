# %%

## This file is used to compute descriptor functions in descriptors.py to all image files
## This include global_colour_histogram(), grid_color_texture_descriptor()

import os
import numpy as np
import cv2
import scipy.io as sio
from descriptors import quantize_image, global_colour_histogram
from descriptors import grid_color_texture_descriptor

DATASET_FOLDER = 'MSRC_ObjCategImageDatabase_v2'
OUT_FOLDER = 'descriptors'
OUT_SUBFOLDER = 'globalRGBhisto'

# Ensure the output directory exists
os.makedirs(os.path.join(OUT_FOLDER, OUT_SUBFOLDER), exist_ok=True)

# Iterate through all BMP files in the dataset folder
for filename in os.listdir(os.path.join(DATASET_FOLDER, 'Images')):     # Loop over all bmp image files and change them to mat files of descriptors
    if filename.endswith(".bmp"):
        print(f"Processing file {filename}")
        img_path = os.path.join(DATASET_FOLDER, 'Images', filename)
        img = cv2.imread(img_path)
        fout = os.path.join(OUT_FOLDER, OUT_SUBFOLDER, filename.replace('.bmp', '.mat'))
        
        # Call descriptor function to extract feature per image
        F = grid_color_texture_descriptor(img)
        
        # Save the descriptor to a .mat file
        sio.savemat(fout, {'F': F})

