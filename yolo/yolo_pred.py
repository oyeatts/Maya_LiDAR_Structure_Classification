from ultralytics import YOLO
from multiprocessing import Process, set_start_method

def pred_yolo():
    model = YOLO("D:/Segmentation of Lidar/runs/semantic/train-14/weights/best.pt")
    
    
    results = model.predict(
        source="D:/Segmentation of Lidar/tiled_Britton_G1/images",
        imgsz=480,
        device=0,
        save=True,
        verbose=True
    )
    
if __name__ == '__main__':
    pred_yolo()
