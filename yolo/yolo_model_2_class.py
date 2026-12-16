from ultralytics import YOLO
from multiprocessing import Process, set_start_method

def train_yolo():
    # Load a pretrained YOLO26 semantic segmentation model
    model = YOLO("yolo26n-sem.pt")
    
    # Train on your custom dataset
    results = model.train(
        data="D:/Segmentation of Lidar/yolo_2/data.yaml",
        epochs= 100,
        time = 7,
        imgsz=480,
        batch = 32,
        cache = False,
        workers = 2,
        degrees = 0.5,
        #translate = 0.5,
        scale = 0.5,
        
    )


if __name__ == '__main__':
    train_yolo()
    
    
    
