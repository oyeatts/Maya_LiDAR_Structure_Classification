import os
#os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
from keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')
import cv2
import numpy as np
#from sklearn.preprocessing import MinMaxScaler, StandardScaler
from keras.losses import SparseCategoricalCrossentropy, BinaryCrossentropy
from keras.utils import np_utils, to_categorical
from keras.models import Model, load_model
from keras.optimizers import Adam, SGD
from keras.layers import Dropout, Input, concatenate, Conv2DTranspose, BatchNormalization, Rescaling
from keras.layers.convolutional import Conv2D, MaxPooling2D
from keras.metrics import IoU, MeanIoU, BinaryIoU
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
import random
import tensorflow as tf
import graphlib
import pydot


#mask_aguada_ds = np.load('mask_aguada_ds.npy')
#########TRY SGD and Try Rotating data#####
'''
mask_building_ds = np.load("D:/Segmentation of Lidar/mask_building.npy")
mask_platform_ds = np.load("D:/Segmentation of Lidar/mask_platform.npy")
'''
image_ds = np.load("D:/Segmentation of Lidar/image_ds.npy")

mask_labels = np.load("D:/Segmentation of Lidar/mask_labels.npy")

aguadas_index = []

for i in range(mask_labels.shape[0]):
    img = mask_labels[i,:,:,:]
    check = 1 in img[:,:,1]
    if check == True:
        aguadas_index.append(i)
        if len(aguadas_index) == 50:
            break
        
num_images = 130

range_of_nums = list(range(image_ds.shape[0]))

rand_nums = random.sample(range_of_nums, num_images)        

'''
temp = list(range(35,160))
temp2 = list(range(1330, 1400))
        '''
all_index = np.concatenate([aguadas_index, rand_nums])
#####################

all_index = set(all_index)

all_index = list(all_index)

mask_labels = mask_labels[all_index,:,:,:]
image_ds = image_ds[all_index,:,:,:]

#image_ds = to_categorical(image_ds, num_classes = len(np.unique(image_ds)))

classes = len(np.unique(mask_labels))
labels_categorical = mask_labels
'''
cv2.imshow('blach', labels_categorical[10, :, :, :])
cv2.waitKey(0)
cv2.destroyAllWindows()
'''
X_train, X_test, y_train, y_test = train_test_split(image_ds, labels_categorical, test_size=0.2)

#################### MODEL

def model_unet(classes, height, width, channels):
    
    inputs = Input((height, width, channels))
    
    inputs = Rescaling(1./255)(inputs)
    
    con1 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(inputs)
    con1 = Conv2D(64, 3, activation='relu', padding = 'same', kernel_initializer='he_normal')(con1)
    maxpool1 = MaxPooling2D(2)(con1)
    drop1 = Dropout(0.1)(maxpool1)
    
    ######
    
    con2 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer='he_normal')(drop1)
    con2 = Conv2D(128, 3, activation='relu', padding = 'same', kernel_initializer='he_normal')(con2)
    maxpool2 = MaxPooling2D(2)(con2)
    drop2 = Dropout(0.1)(maxpool2)

    ######
    
    con3 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer='he_normal')(drop2)
    con3 = Conv2D(256, 3, activation='relu', padding = 'same', kernel_initializer='he_normal')(con3)
    maxpool3 = MaxPooling2D(2)(con3)
    drop3 = Dropout(0.2)(maxpool3)

    
    #######
    
    con4 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(drop3)
    con4 = Conv2D(512, 3, activation='relu', padding = 'same', kernel_initializer='he_normal')(con4)
    maxpool4 = MaxPooling2D(2)(con4)
    drop4 = Dropout(0.2)(maxpool4)

    ####### INTERMEDIATE BLOCK
    
    con5 = Conv2D(1024, 3, activation='relu', padding='same', kernel_initializer='he_normal')(drop4)
    con5 = Conv2D(1024, 3, activation='relu', padding = 'same', kernel_initializer='he_normal')(con5)

    ####### UPSAMPLE
    
    conT6 = Conv2DTranspose(512, 3, 2, padding = "same")(con5)
    concat6 = concatenate([conT6, con4])
    drop6 = Dropout(0.3)(concat6)
    con6 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer='he_normal')(drop6)
    con6 = Conv2D(512, 3, activation='relu', padding = 'same', kernel_initializer='he_normal')(con6)
    ############################
    
    conT7 = Conv2DTranspose(256, 3, 2, padding='same')(con6)
    concat7 = concatenate([conT7, con3])
    drop7 = Dropout(0.2)(concat7)
    con7 = Conv2D(256, 3, activation = 'relu', padding = 'same', kernel_initializer='he_normal')(drop7)
    con7 = Conv2D(256, 3, activation = 'relu', padding = 'same', kernel_initializer='he_normal')(con7)
    
    ########

    conT8 = Conv2DTranspose(128,3,2, padding='same')(con7)
    concat8 = concatenate([conT8, con2])
    drop8 = Dropout(0.1)(concat8)
    con8 = Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer='he_normal')(drop8)
    con8 = Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer='he_normal')(con8)
    
    ########
    
    conT9 = Conv2DTranspose(64, 3, 2, padding='same')(con8)
    concat9 = concatenate([conT9, con1])
    drop9 = Dropout(0.1)(concat9)
    con9 = Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer='he_normal')(drop9)
    con9 = Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer='he_normal')(con9)
    
    ########
    
    ########
    
    outputs = Conv2D(classes, (1,1), activation = 'sigmoid', dtype='float32')(con9)
    
    model = Model(inputs, outputs, name = "U-Net")
    
    ########
    
    return model

model = model_unet(3, height = X_train.shape[1], width = X_train.shape[2], channels = X_train.shape[3])


tf.keras.utils.plot_model(
    model,
    to_file="D:/Segmentation of Lidar/model_architecture.png",
    show_shapes=True,       # Displays input/output tensor shapes
    show_layer_names=True,  # Displays layer names
    dpi = 100
    )


#CLASS_NAMES = ['platform', 'building']
CLASS_NAMES = ['aguada', 'platform', 'building']

y_test = y_test[:,:,:,[1,2,3]]
y_train = y_train[:,:,:,[1,2,3]]

metrics = [
    BinaryIoU(
        target_class_ids=[1],
        threshold=0.5,
        name="mean_iou"
    )
]


@tf.keras.utils.register_keras_serializable(package="Custom")
class ChannelBinaryIoU(BinaryIoU):
    def __init__(self, channel_idx, name=None, **kwargs):
        super().__init__(target_class_ids=[1], name=name, **kwargs)
        self.channel_idx = channel_idx
        
    def get_config(self):
        config = super().get_config()
        config.update({"channel_idx": self.channel_idx})
        return config
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        return super().update_state(
            y_true[..., self.channel_idx],
            y_pred[..., self.channel_idx],
            sample_weight=sample_weight
        )

@tf.keras.utils.register_keras_serializable(package="Custom")
def custom_fx():
    for idx, class_name in enumerate(CLASS_NAMES):
        if class_name == 'aguada':
            metrics.append(ChannelBinaryIoU(channel_idx=idx, name=f"iou_{class_name}", threshold=0.3))
        else:
            metrics.append(ChannelBinaryIoU(channel_idx=idx, name=f"iou_{class_name}", threshold=0.5))

model.compile(optimizer = Adam(learning_rate=0.0001), loss = BinaryCrossentropy(from_logits=False), metrics = metrics)#IoU(4, [0]
model.summary()

model.fit(X_train, y_train, epochs = 300,batch_size = 1, validation_data= (X_test, y_test), 
          callbacks = [ReduceLROnPlateau(monitor = 'val_mean_iou', factor = 0.5, mode='max', verbose = 1, patience = 25)])#,EarlyStopping(monitor = 'val_mean_iou', mode = 'max',patience=20, restore_best_weights=True)])

model.save('UNET.keras')
#for unet with 200 epocks, batch size 3 and adam optimizer IoU == 71%

#model_pred = load_model('UNET.keras')


'''
cv2.imshow('blah', predicted_images)
cv2.waitKey(0)
cv2.destroyAllWindows()
'''