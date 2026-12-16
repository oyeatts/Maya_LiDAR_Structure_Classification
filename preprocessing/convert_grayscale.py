import cv2
import numpy as np
from pathlib import Path
import os
from PIL import Image



rgb_imgs = np.load('D:/Segmentation of Lidar/image_ds.npy')

gray_imgs = []
for i in range(rgb_imgs.shape[0]):
    gray = cv2.cvtColor(rgb_imgs[i,:,:,:], cv2.COLOR_RGB2GRAY)
    gray_imgs.append(gray)
    
    
gray_imgs = np.asarray(gray_imgs)

np.save('image_ds_gray.npy', gray_imgs)

os.makedirs('gray_lidar', exist_ok=True)

for i in range(gray_imgs.shape[0]):
    pil_img = Image.fromarray(gray_imgs[i,:,:])
    directory = Path('gray_lidar')
    new_path = "img_gray_" + str(i) + '.tif'
    img_path = directory / new_path
    pil_img.save(img_path)