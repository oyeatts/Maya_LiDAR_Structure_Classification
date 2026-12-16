import os
#os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
from keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')
import numpy as np
#from sklearn.preprocessing import MinMaxScaler, StandardScaler
from keras.losses import CategoricalCrossentropy, BinaryCrossentropy
from keras.utils import np_utils, to_categorical
from keras.models import Model, load_model
from keras.optimizers import Adam
from keras.layers import Dropout, Input, concatenate, Conv2DTranspose, BatchNormalization, Rescaling
from keras.layers.convolutional import Conv2D, MaxPooling2D
from keras.metrics import IoU, MeanIoU, BinaryIoU
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
import keras
import random

images_pred = np.load("D:/Segmentation of Lidar/image_ds.npy")
labels_pred = np.load("D:/Segmentation of Lidar/mask_labels.npy")

aguadas_index = []

for i in range(labels_pred.shape[0]):
    img = labels_pred[i,:,:,:]
    check = 1 in img[:,:,0]
    if check == True:
        aguadas_index.append(i)
        
temp = list(range(35,70))
        
all_index = np.concatenate([aguadas_index, temp])
#####################

labels_pred = labels_pred[all_index,:,:,:]

num_images = images_pred.shape[0]

range_of_nums = list(range(num_images))

rand_nums = random.sample(range_of_nums, 200)

images_pred = [images_pred[i,:,:,:] for i in rand_nums]
labels_pred = [labels_pred[i,:,:,:] for i in rand_nums]

images_pred = np.asarray(images_pred)
labels_pred = np.asarray(labels_pred)

CLASS_NAMES = ['aguada', 'platform', 'building']

metrics = [
    BinaryIoU(
        target_class_ids=[1],
        threshold=0.5,
        name="mean_iou"
    )
]



model_pred = load_model("UNET.keras")

predicted_images = model_pred.predict(images_pred, batch_size= 2)
predicted_images = np.asarray(predicted_images,dtype = 'uint8')

look = predicted_images[9,:,:,:]
look2 = labels_pred[9,:,:,:]

np.save('predict.npy', images_pred)
np.save('predict_labels.npy', labels_pred)
np.save('predictions.npy', predicted_images)