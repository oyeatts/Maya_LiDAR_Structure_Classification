import cv2
import os
from PIL import Image
import numpy as np
from keras.models import load_model
os.makedirs('tiled_Britton_G1_pred', exist_ok=True)
'''
image_ds = []

for path, subdirs, files in os.walk("D:/Segmentation of Lidar/tiled_Britton_G1/images"):
    #print(path)
 
    images = os.listdir(path)
    for i, image_name in enumerate(images):
        if image_name.endswith('.png'):
            image = cv2.imread(path+"/"+image_name,1)
            image = Image.fromarray(image)
            image = np.array(image)
            image_ds.append(image)


images_pred =np.asarray(image_ds)
np.save('tiled_Britton_G1.npy', images_pred)
'''
model_pred = load_model("UNET_Gray.keras")

predicted_images = model_pred.predict(images_pred, batch_size= 2)
predicted_images = np.asarray(predicted_images,dtype = 'uint8')


for i in range(predicted_images.shape[0]):
    image = predicted_images[i,:,:,:]
    cv2.imwrite('tiled_Britton_G1_pred', image)