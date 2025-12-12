import cv2
import numpy as np

def save_with_bboxes(img, bboxes, save_path):
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    for (x1, y1, x2, y2) in bboxes:
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(img_bgr, "Anomaly Detected", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imwrite(save_path, img_bgr)
