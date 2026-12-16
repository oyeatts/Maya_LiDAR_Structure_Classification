'''
sources:
    https://www.youtube.com/watch?v=jvZm8REF2KY&list=PLZsOBAyNTZwbR08R959iCvYT3qzhxvGOE&index=29 
    = Process of getting images and preprocessing sattelite/lidar data
    - Also watched other videos by this guy to get an idea of the different 
    Architectures that are used for Semantic Segmentation
    
    https://github.com/lakillo/archaeology-machine-learning
    = useful github page for machine-learning applications in archeology, found
    the dataset below on this page

    Kokalj, Ž., Džeroski, S., Šprajc, I. et al. Machine learning-ready remote sensing data for Maya archaeology. 
    Sci Data 10, 558 (2023). https://doi.org/10.1038/s41597-023-02455-x
    -paper where dataset comes from, explains its use cases
    
    Kokalj, Žiga; Džeroski, Sašo; Šprajc, Ivan; Štajdohar, Jasmina; Draksler, Andrej; Somrak, Maja (2023).
    Machine learning-ready remote sensing data for Maya archaeology: masks, ALS data, Sentinel-1, Sentinel-2. 
    figshare. Dataset. https://doi.org/10.6084/m9.figshare.22202395.v1
    - dataset:
        - all masks
        - lidar with image preprocessing to distinguish features
    
'''

'''
REASONS:
    - I specifically was looking for something challenging because I have been enjoying the process of machine learning
    and its applications.
    - I wanted to apply machine leanrning to something that I am actually interested in 
    - There aren't many published research papers on the uses of machine learning
    (especially using image data) in archeology, which makes it more of an interesting topic/ challenge
    - I hope to apply machine learning to this subject in the future
    - Would be a cool thing to brag about on a resume, (if it ends up having cool results)
    - I came up with the idea of using machine learning in archeology on my own (based on knowledge gained from class),
    then later looked into it and found that there are many potential use cases that haven't been studied.
    Now I can put my hypothesis to the test by training a model on the data from the dataset above,
    then eventually, maybe next semester, try to get permission from Dr. Hyde (Anth department) to use
    the lidar data from his research in belize (very close to where the test data was made) to see how it performs on
    other Maya areas.
'''

import os
import cv2
import numpy as np
import random
from matplotlib import pyplot as plt
from tensorflow.keras.metrics import MeanIoU
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from PIL import Image, ImagePalette
from keras.utils import np_utils, to_categorical
from keras.models import Sequential, Model
from keras.layers import Dense, Dropout, Flatten, Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Conv2DTranspose, BatchNormalization
from keras.layers.convolutional import Conv2D, MaxPooling2D
from sklearn.metrics import accuracy_score
from keras import Input
from sklearn.model_selection import train_test_split

image_ds = []
mask_aguada_ds = []
mask_platform_ds = []
mask_building_ds = []

masks_building = []
masks_aguada = []
masks_platform = []

for path, subdirs, files in os.walk("Chactun_ML_ready_lidar\lidar"):
    #print(path)
    dirname = path.split(os.path.sep)[-1]
    if dirname == 'lidar':
        images = os.listdir(path)
        for i, image_name in enumerate(images):
            if image_name.endswith('.tif'):
                image = cv2.imread(path+"/"+image_name,1)
                image = Image.fromarray(image)
                image = np.array(image)
                image_ds.append(image)


image_ds =np.asarray(image_ds)
np.save('image_ds.npy', image_ds)
print('saved')


for path, subdirs, files in os.walk("Chactun_ML_ready_masks\masks\classified_masks"):
    dirname = path.split(os.path.sep)[-1]
    
    if dirname == 'building':
        masks_building = os.listdir(path)
        for i, mask_name in enumerate(masks_building):
            if mask_name.endswith('tif'):
                #color_palette = [(227,188,217),(122,21,26)]
                mask_building = cv2.imread(path+"/"+mask_name,1)
                #mask_building = cv2.applyColorMap(mask_building, 10)
                mask_building = cv2.cvtColor(mask_building, cv2.COLOR_BGR2RGB)
                mask_building = Image.fromarray(mask_building)
                
                '''
                for x in range(0,480):
                    for y in range(0,480):
                        color = mask_building.getpixel((x,y))
                        if color == (255,255,255):
                            mask_building.putpixel((x,y), color_palette[0])
                        else:
                            mask_building.putpixel((x,y), color_palette[1])
                    path2 = "masks_building/recolored_" + mask_name 
                    mask_building.save(path2, "tiff") 
                    '''
                
                mask_building = np.array(mask_building)
                mask_building_ds.append(mask_building)
    '''
    cv2.imshow('building',mask_building_ds[3])
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    '''
    if dirname == 'platform':
        masks_platform = os.listdir(path)
        for i, mask_name in enumerate(masks_platform):
            if mask_name.endswith('tif'):
                #color_palette = [(227,188,217),(10,8,128)]
                mask_platform = cv2.imread(path+"/"+mask_name,1)
                #mask_building = cv2.applyColorMap(mask_building, 10)
                mask_platform = cv2.cvtColor(mask_platform, cv2.COLOR_BGR2RGB)
                '''
                cv2.imshow('platform', mask_platform)
                cv2.waitKey(0)
                '''
                mask_platform = Image.fromarray(mask_platform)
                '''
                for x in range(0,480):
                    for y in range(0,480):
                        color = mask_platform.getpixel((x,y))
                        if color == (255,255,255):
                            mask_platform.putpixel((x,y), color_palette[0])
                        else:
                            mask_platform.putpixel((x,y), color_palette[1])
                    path2 = "masks_platform/recolored_" + mask_name 
                    mask_platform.save(path2, "tiff") 
                '''
            mask_platform = np.array(mask_platform)
            mask_platform_ds.append(mask_platform)
                    
    if dirname == 'aguada':
        masks_aguada = os.listdir(path)
        for i, mask_name in enumerate(masks_aguada):
            if mask_name.endswith('tif'):
    
                #color_palette = [(227,188,217),(122,21,26)]
                mask_aguada = cv2.imread(path+"/"+mask_name,1)
                #mask_building = cv2.applyColorMap(mask_building, 10)
                mask_aguada = cv2.cvtColor(mask_aguada, cv2.COLOR_BGR2RGB)
                mask_aguada = Image.fromarray(mask_aguada)
                '''
                for x in range(0,480):
                    for y in range(0,480):
                        color = mask_aguada.getpixel((x,y))
                        if color == (255,255,255):
                            mask_aguada.putpixel((x,y), color_palette[0])
                        else:
                            mask_aguada.putpixel((x,y), color_palette[1])
                        
                    path2 = "masks_aguada/recolored_" + mask_name 
                    mask_aguada.save(path2, "tiff")            
                '''
                mask_aguada = np.array(mask_aguada)
                mask_aguada_ds.append(mask_aguada)
'''
image_ds = np.array(image_ds)
masks_aguada.pop(0)
masks_aguada = np.array(masks_aguada)
masks_platform.pop(0)
masks_platform = np.array(masks_platform)
masks_building.pop(0)
masks_building = np.array(masks_building)

image_number = random.randint(0,len(image_ds))

plt.figure(figsize=(14,5))
plt.subplot(121)
plt.title("Lidar (480x480): Tile = " + images[image_number])
plt.imshow(np.reshape(image_ds[image_number], (480, 480, 3)))
plt.subplot(311)
plt.title("Aguada filter (480x480)")
plt.imshow(np.reshape(mask_aguada_ds[image_number], (480,480,3)))
plt.subplot(312)
plt.title("Platform filter (480x480)")
plt.imshow(np.reshape(mask_platform_ds[image_number], (480,480,3)))
plt.subplot(313)
plt.title("Building filter (480x480)")
plt.imshow(np.reshape(mask_building_ds[image_number], (480,480,3)))
plt.show()
'''
mask_aguada_ds = np.array(mask_aguada_ds)
mask_platform_ds = np.array(mask_platform_ds)
mask_building_ds = np.array(mask_building_ds)

np.save('mask_aguada_ds.npy', mask_aguada_ds)
np.save('mask_platform_ds.npy', mask_platform_ds)
np.save('mask_building_ds.npy', mask_building_ds)

aguada_color = (3, 3, 3)
platform_color = (2,2,2)
building_color = (1,1,1)
background_color = (0,0,0)

def transform_rgb(mask_aguada, mask_building, mask_platform):
    mask_seg = np.zeros(mask_aguada.shape,dtype=np.uint8)
    mask_seg [np.all(mask_aguada == aguada_color,axis=-1)] = 1
    mask_seg [np.all(mask_building == building_color, axis = -1)] = 2
    mask_seg [np.all(mask_platform == platform_color, axis = -1)] = 3
    #mask_seg [np.all(mask_aguada == background_color, axis = -1)] = 0
    mask_seg = mask_seg[:,:,0]
    
    return mask_seg

def transform_rgb_aguada(mask_aguada):
    mask_seg = np.zeros(mask_aguada.shape,dtype=np.uint8)
    mask_seg [np.all(mask_aguada == aguada_color,axis=-1)] = 1
    #mask_seg [np.all(mask_aguada == background_color, axis = -1)] = 4
    mask_seg = mask_seg[:,:,0]
    
    return mask_seg

def transform_rgb_building(mask_building):
    mask_seg = np.zeros(mask_building.shape,dtype=np.uint8)
    mask_seg [np.all(mask_building == building_color, axis = -1)] = 2
    mask_seg = mask_seg[:,:,0]
    
    return mask_seg

def transform_rgb_platform(mask_platform):
    mask_seg = np.zeros(mask_platform.shape,dtype=np.uint8)
    mask_seg [np.all(mask_platform == platform_color, axis = -1)] = 3
    mask_seg = mask_seg[:,:,0]
    
    return mask_seg
mask_aguada_ds = np.load('D:/Segmentation of Lidar/mask_aguada_ds.npy')
mask_building_ds = np.load('D:/Segmentation of Lidar/mask_building_ds.npy')
mask_platform_ds = np.load('D:/Segmentation of Lidar/mask_platform_ds.npy')

#image_ds = np.load('image_ds.npy')

#mask_labels = np.load('D:/Segmentation of Lidar/mask_labels.npy')
mask_labels = []
for i in range(mask_aguada_ds.shape[0]):
    mask_label = transform_rgb(mask_aguada_ds[i], mask_building_ds[i], mask_platform_ds[i])
    mask_labels.append(mask_label)

mask_aguada_ds = mask_aguada_ds[:,:,:,0]
mask_building_ds = mask_building_ds[:,:,:,0]
mask_platform_ds = mask_platform_ds[:,:,:,0]

mask_labels = [mask_aguada_ds, mask_building_ds, mask_platform_ds]

mask_labels = np.array(mask_labels)
mask_labels = np.reshape(mask_labels, (2094, 480, 480, 3))



mask_labels = np.expand_dims(mask_labels, axis = 3)

print("Unique Labels: ",np.unique(mask_labels))

labels_categorical = to_categorical(mask_labels, num_classes = 4, dtype = 'uint8')
labels_categorical = labels_categorical[:,:,:,1:4]

np.save('mask_labels.npy', labels_categorical)
