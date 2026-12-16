import os
#os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
from keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')
import cv2
import numpy as np
#from sklearn.preprocessing import MinMaxScaler, StandardScaler
from keras.losses import SparseCategoricalCrossentropy, BinaryCrossentropy, CategoricalCrossentropy, sparse_categorical_crossentropy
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
from sklearn.utils.class_weight import compute_class_weight

#mask_aguada_ds = np.load('mask_aguada_ds.npy')
#########TRY SGD and Try Rotating data#####
'''
mask_building_ds = np.load('mask_building_ds.npy')
mask_platform_ds = np.load('mask_platform_ds.npy')
'''
image_ds = np.load("D:/Segmentation of Lidar/image_ds_gray.npy")

image_ds = image_ds[..., np.newaxis]

mask_labels = np.load('D:/Segmentation of Lidar/mask_labels.npy')



#mask_labels = np.load('D:/Segmentation of Lidar/mask_labels_together.npy')

aguadas_index = []

num_images = 400
num_aguadas = round(num_images * 0.5)
num_images = num_images - num_aguadas

for i in range(mask_labels.shape[0]):
    img = mask_labels[i,:,:,:]
    check = 1 in img
    if check == True:
        aguadas_index.append(i)
        if len(aguadas_index) == num_aguadas:
            break
        
range_of_nums = list(range(image_ds.shape[0]))

rand_nums = random.sample(range_of_nums, num_images)      
'''
for i in rand_nums:
    img = mask_labels[i,:,:]
    check = 2 in img
    check3 = 3 in img
    if check == False and check3 == False:
        rand_nums.remove(i)
 '''
rand_nums = random.sample(rand_nums, num_images)
'''
temp = list(range(35,160))
temp2 = list(range(1330, 1400))
        '''
all_index = np.concatenate([aguadas_index, rand_nums])

all_index = np.asarray(all_index, dtype = 'uint8')
#####################

all_index = set(all_index)

all_index = list(all_index)

mask_labels1 = mask_labels[all_index,:,:]
image_ds1 = image_ds[all_index,:,:,:]

#___________________RandomRotation__________

height, width, depth = image_ds.shape[1], image_ds.shape[2], 3

center = (width // 2, height // 2)

number_of_rotations = 50

rotated_image_ds = []
rotated_mask_ds = []

random_indeces = []

new_height = 480
new_width = 480

for i in range(number_of_rotations):
    random_angle = random.choice(list(range(360)))
    
    rotation_matrix = cv2.getRotationMatrix2D(
    center,
    random_angle,
    1.0
    )
    
    random_num = random.choice(list(range(1000)))   
    random_img = image_ds[random_num,:,:]
    random_mask = mask_labels[random_num, :, :, :]

    rotated_img = cv2.warpAffine(
        random_img, rotation_matrix, (new_width, new_height),
        flags=cv2.INTER_LINEAR
    )
    np.append(image_ds1, rotated_img)


# Segmentation mask
    rotated_mask = cv2.warpAffine(
        random_mask, rotation_matrix, (new_width, new_height),
        flags=cv2.INTER_NEAREST
    )
    np.append(mask_labels1, rotated_mask)

mask_labels = mask_labels1
image_ds = image_ds1

#________RandomZoom______

zoom_chance = 3
warp = False
for i in range(mask_labels.shape[0]):
    
    zc = random.choice(list(range(3)))
    if zc == 2:
        warp = True
    
    zf = random.choice(list(range(1,3)))
    zw = random.choice(list(range(1,4)))
    zh = random.choice(list(range(1,4)))
    
    M = cv2.getRotationMatrix2D(
        (width / zw, height / zh),
        0,
        zf  # Zoom factor
    )
    
    if warp:
        img = image_ds[i,:,:]
        mask = mask_labels[i,:,:, :]
        zoomed_img = cv2.warpAffine(
            img,
            M,
            (width, height),
            flags=cv2.INTER_LINEAR
        )
        
        zoomed_mask = cv2.warpAffine(
            mask,
            M,
            (width, height),
            flags=cv2.INTER_NEAREST
        )
        zoomed_img = zoomed_img[:,:,np.newaxis]
        
        mask_labels[i, :, :, :] = zoomed_mask
        image_ds[i, :, :, :] = zoomed_img

for i in range(198):
    cv2.imshow('original', image_ds[i,:,:,:])
    cv2.waitKey(0)
    cv2.imshow('building', mask_labels[i, :, :, 1] * 70)
    cv2.waitKey(0)
    cv2.imshow('platform', mask_labels[i,:,:,2] * 70)
    cv2.waitKey(0)
    cv2.imshow('aguada', mask_labels[i,:,:,0] * 70)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

#image_ds = to_categorical(image_ds, num_classes = len(np.unique(image_ds)))
del(mask_labels1)
del(image_ds1)

classes = 3
labels_categorical = mask_labels
'''
cv2.imshow('blach', labels_categorical[10, :, :, :])
cv2.waitKey(0)
cv2.destroyAllWindows()
'''
X_train, X_test, y_train, y_test = train_test_split(image_ds, labels_categorical, test_size=0.2)

unique, counts = np.unique(y_train, return_counts=True)

for label, count in zip(unique, counts):
    print(label, count, count / y_train.size * 100)

del(image_ds)
del(mask_labels)

for class_id, name in [
    (1, "Aguada"),
    (2, "Building"),
    (3, "Platform")
]:

    count = sum(
        np.any(mask == class_id)
        for mask in y_train
    )

    print(f"{name}: {count}/{len(y_train)} training images")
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

model = model_unet(classes, height = X_train.shape[1], width = X_train.shape[2], channels = 1)


CLASS_NAMES = ['aguada', 'building', 'platform']
#CLASS_NAMES = ['aguada', 'platform', 'building']

#y_test = y_test[:,:,:,[1,3]]
#y_train = y_train[:,:,:,[1,3]]

class SparseClassIoU(tf.keras.metrics.MeanIoU):

    def __init__(self, class_id, num_classes=3, name=None):
        super().__init__(
            num_classes=num_classes,
            name=name
        )

        self.class_id = class_id

    def update_state(self, y_true, y_pred, sample_weight=None):

        y_pred = tf.argmax(
            y_pred,
            axis=-1,
            output_type=tf.int32
        )

        y_true = tf.cast(y_true, tf.int32)

        return super().update_state(
            y_true,
            y_pred,
            sample_weight
        )

    def result(self):
        matrix = self.total_cm

        true_positive = matrix[self.class_id, self.class_id]

        false_positive = (
            tf.reduce_sum(matrix[:, self.class_id]) - true_positive
        )

        false_negative = (
            tf.reduce_sum(matrix[self.class_id, :]) - true_positive
        )

        return tf.math.divide_no_nan(
            true_positive,
            true_positive + false_positive + false_negative
        )

    def get_config(self):
        config = super().get_config()
        config.update({"class_id": self.class_id})
        return config

classes = np.array([0, 1, 2])

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=y_train.flatten()
)

print(class_weights)

class_weights = tf.constant(class_weights, dtype=tf.float32)
'''
def weighted_sparse_ce(y_true, y_pred):

    y_true = tf.cast(y_true, tf.int32)

    weights = tf.gather(class_weights, y_true)

    loss = sparse_categorical_crossentropy(
        y_true,
        y_pred,
        from_logits = False
    )

    return tf.reduce_mean(loss * weights)
'''
@tf.keras.utils.register_keras_serializable()
class WeightedSparseCE(tf.keras.losses.Loss):

    def __init__(self, class_weights, name="weighted_sparse_ce", **kwargs):
        super().__init__(name=name, **kwargs)

        self.class_weights = class_weights

    def call(self, y_true, y_pred):

        y_true = tf.cast(y_true, tf.int32)

        weights = tf.gather(
            tf.constant(self.class_weights, dtype=tf.float32),
            y_true
        )

        loss = tf.keras.losses.sparse_categorical_crossentropy(
            y_true,
            y_pred,
            from_logits=False
        )

        return loss * weights

    def get_config(self):

        config = super().get_config()

        config.update({
            "class_weights": self.class_weights
        })

        return config

'''
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss=weighted_sparse_ce,
    metrics=[
        'sparse_categorical_accuracy',
        IoU(3, [1], name='iou_aguada'),
        IoU(3, [2], name='iou_building'),
        MeanIoU(3, name='mean_iou')
    ]
)
'''

#class_weights = [0.2, 1.0, 3.0]

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=WeightedSparseCE(class_weights=class_weights),
    metrics=[
        SparseClassIoU(class_id=1, num_classes=4),
        SparseClassIoU(class_id=2, num_classes=4),
        SparseClassIoU(class_id=3, num_classes=4)
    ]
)
'''
model.compile(
    optimizer=Adam(learning_rate=0.00001),

    loss=weighted_sparse_ce,

     metrics=[
         'sparse_categorical_accuracy',

         SparseClassIoU(
             class_id=0,
             name='iou_background'
             ),

         SparseClassIoU(
             class_id=1,
             name='iou_aguada'
             ),

         SparseClassIoU(
             class_id=2,
             name='iou_building'
             )
         ]
)
'''


print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("Model output:", model.output_shape)
print("Unique mask values:", np.unique(y_train))
model.summary()

model.fit(X_train, y_train, epochs = 100,batch_size = 2, validation_data= (X_test, y_test), 
          callbacks = [ReduceLROnPlateau(monitor = 'val_iou_building', factor = 0.3, mode='max', verbose = 1, patience = 25)])#,EarlyStopping(monitor = 'val_mean_iou', mode = 'max',patience=20, restore_best_weights=True)])

model.save('D:/Segmentation of Lidar/UNET_Gray.keras')
#for unet with 200 epocks, batch size 3 and adam optimizer IoU == 71%

#model_pred = load_model('UNET.keras')


'''
cv2.imshow('blah', predicted_images)
cv2.waitKey(0)
cv2.destroyAllWindows()
'''