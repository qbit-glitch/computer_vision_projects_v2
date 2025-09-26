from ultralytics import YOLO
import cv2

# Load models
coco_model = YOLO('yolov8n.pt')
license_plate_detector = YOLO('./automatic_number_plate_recognition/models/license_plate_detector.pt')

# Load video
cap = cv2.VideoCapture('./automatic_number_plate_recognition/sample.mp4')

# read frames
frame_nmr = -1
ret = True
while ret:
        frame_nmr += 1
        ret, frame = cap.read()

        if ret and frame_nmr < 10:
                # detect vehicles
                detections = coco_model(frame)[0]
                print(detections)

