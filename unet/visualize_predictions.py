from matplotlib import pyplot as plt
import numpy as np
import tensorflow as tf
import cv2
from sklearn.metrics import ConfusionMatrixDisplay

y = np.load('predictions.npy')
x = np.load('predict.npy')
labels = np.load('predict_labels.npy')

for i in range(200):
    y_true = labels[i,:,:, 1]
    y_pred = y[i,:,:,1]
  

    # Create an RGB visualization map (Height x Width x 3)
    vis_map = np.zeros((*y_true.shape, 3), dtype=np.uint8)
    
    # Green: Matching foreground pixels (True Positives for non-zero classes)
    tp = (y_true == y_pred) & (y_true > 0)
    vis_map[tp] = [0, 255, 0]
    
    # Red: False Positives (Predicted class, actually background or wrong class)
    fp = (y_true != y_pred) & (y_pred > 0)
    vis_map[fp] = [255, 0, 0]
    
    # Blue: False Negatives (Missed ground truth pixels)
    fn = (y_true != y_pred) & (y_true > 0) & (y_pred == 0)
    vis_map[fn] = [0, 0, 255]
    
    plt.imshow(vis_map)
    plt.title("Green: Match | Red: False Positive | Blue: Missed")
    plt.axis("off")
    plt.show()


y[:,:,:,0] = y[:,:,:,0] * 255
y[:,:,:,1] = y[:,:,:,1] * 255
y[:,:,:,2] = y[:,:,:,2] * 255
'''
plt.figure(figsize =(20,20))
title = ['Img', 'Building', 'Platform', 'Aguada']
for i in range(200):
    plt.subplot(1, 200, i+1)
    plt.imshow(tf.keras.utils.array_to_img(x[i,:,:,:]))
    plt.axis('off')
    
    for j in range(2):
        plt.subplot(1, 2, j+1)
        plt.imshow(tf.keras.utils.array_to_img(y[i,:,:,:]))
        plt.axis('off')
'''


for i in range(200):
    cv2.imshow('original', x[i, :, :, :])
    cv2.waitKey(0)
    cv2.imshow('building', y[i, :, :, 0])
    cv2.waitKey(0)
    cv2.imshow('platform', y[i,:,:,1])
    cv2.waitKey(0)
    cv2.imshow('aguada', y[i,:,:,2])
    cv2.waitKey(0)
    cv2.destroyAllWindows()
