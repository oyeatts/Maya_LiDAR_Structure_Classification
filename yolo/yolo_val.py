from ultralytics import YOLO
from multiprocessing import Process, set_start_method

def val_yolo():
    model = YOLO("D:/Segmentation of Lidar/runs/semantic/train-31/weights/best.pt")

    metrics = model.val(
        data="D:/Segmentation of Lidar/yolo_2/data.yaml",
        imgsz = 480,
        batch=32,
        device=0,
        cache = False,
        degrees = 0.5,
        scale = 0.5
    )

if __name__ == '__main__':
    val_yolo()
    
