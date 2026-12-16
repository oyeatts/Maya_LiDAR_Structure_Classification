import os
import cv2
import numpy as np
from PIL import Image
import random
from pathlib import Path

os.makedirs('yolo_2', exist_ok=True)
os.makedirs('yolo_2/images', exist_ok=True)
os.makedirs('yolo_2/masks', exist_ok=True)
os.makedirs('yolo_2/images/train', exist_ok=True)
os.makedirs('yolo_2/images/val', exist_ok=True)
os.makedirs('yolo_2/masks/train', exist_ok=True)
os.makedirs('yolo_2/masks/val', exist_ok=True)

images = np.load('image_ds.npy')

num_imgs = images.shape[0]

num_arr = list(range(num_imgs))

test_imgs_indx = random.sample(num_arr, int(float(num_imgs) * 0.2))
train_imgs_indx = [item for item in num_arr if item not in test_imgs_indx]

train_imgs_indx = np.asarray(train_imgs_indx)
test_imgs_indx = np.asarray(test_imgs_indx)
        
test_imgs = [images[i,:,:,:] for i in test_imgs_indx]
train_imgs = [images[i,:,:,:] for i in train_imgs_indx]

test_imgs = np.asarray(test_imgs)
train_imgs = np.asarray(train_imgs)

for i in range(test_imgs.shape[0]):
    num = test_imgs_indx[i]
    image = test_imgs[i,:,:,:]
    pil_img = Image.fromarray(image)
    
    directory = Path('yolo_2/images/val')
    new_path = "img_" + str(num) + '.jpg'
    img_path = directory / new_path
    pil_img.save(img_path)
    
for i in range(train_imgs.shape[0]):
    num = train_imgs_indx[i]
    image = train_imgs[i,:,:,:]
    pil_img = Image.fromarray(image)
    directory = Path('yolo_2/images/train')
    new_path = "img_" + str(num) + '.jpg'
    img_path = directory / new_path
    pil_img.save(img_path)

aguada_color = (3, 3, 3)
building_color = (1,1,1)
background_color = (0,0,0)
def transform_rgb(mask_aguada, mask_building):
    mask_seg = np.zeros(mask_aguada.shape,dtype=np.uint8)
    mask_seg [np.all(mask_seg == (0,0,0), axis = -1)] = 0
    mask_seg [np.all(mask_aguada == aguada_color,axis=-1)] = 2
    mask_seg [np.all(mask_building == building_color, axis = -1)] = 1
    #mask_seg [np.all(mask_platform == platform_color, axis = -1)] = 3
    #mask_seg [np.all(mask_aguada == background_color, axis = -1)] = 4
    mask_seg = mask_seg[:,:,0]
    
    return mask_seg

mask_aguada_ds = np.load('mask_aguada_ds.npy')
mask_building_ds = np.load('mask_building_ds.npy')

#mask_labels = np.load('mask_labels.npy')
mask_labels = []
for i in range(mask_aguada_ds.shape[0]):
    mask_label = transform_rgb(mask_aguada_ds[i], mask_building_ds[i])
    mask_labels.append(mask_label)

mask_labels = np.array(mask_labels)

test_labels = [mask_labels[i,:,:] for i in test_imgs_indx]
train_labels = [mask_labels[i,:,:] for i in train_imgs_indx]

test_labels = np.asarray(test_labels)
train_labels = np.asarray(train_labels)

for i in range(test_imgs.shape[0]):
    num = test_imgs_indx[i]
    image = test_labels[i,:,:]
    pil_img = Image.fromarray(image)
    
    directory = Path('yolo_2/masks/val')
    new_path = "img_" + str(num) + '.png'
    img_path = directory / new_path
    pil_img.save(img_path)
    
for i in range(train_imgs.shape[0]):
    num = train_imgs_indx[i]
    image = train_labels[i,:,:]
    pil_img = Image.fromarray(image)
    directory = Path('yolo_2/masks/train')
    new_path = "img_" + str(num) + '.png'
    img_path = directory / new_path
    pil_img.save(img_path)
