'''

evaluation script for testing model performance
pcb architecture(unique): 10
defect classes:30

'''


import os
import cv2
import torch
import yaml
import numpy as np
from pycocotools.coco import COCO

from src.models.model import load_dictas_model
from src.engine.engine import DictASInferenceEngine


#IoU between two boxes
def bbox_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])

    union = areaA + areaB - inter
    if union == 0:
        return 0.0
    return inter / union


#Compute TP / FP / FN for one image
def evaluate_bboxes(pred_boxes, gt_boxes, iou_threshold=0.1):
    matched_gt = set()
    TP = 0

    for p in pred_boxes:
        best_iou = 0
        best_idx = -1

        for i, g in enumerate(gt_boxes):
            iou = bbox_iou(p, g)
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_iou >= iou_threshold:
            TP += 1
            matched_gt.add(best_idx)

    FP = len(pred_boxes) - TP
    FN = len(gt_boxes) - TP

    precision = TP / (TP + FP + 1e-6)
    recall = TP / (TP + FN + 1e-6)

    return precision, recall, TP, FP, FN


#Get predicted bounding boxes using DictASInferenceEngine
def get_predicted_bboxes(model, img_path, img_size, device, threshold):
    engine = DictASInferenceEngine(model=model, img_size=img_size, device=device, threshold=threshold)
    img_np, diff_map = engine.forward(img_path)

    h, w = img_np.shape[:2]
    diff_map = cv2.resize(diff_map, (w, h), interpolation=cv2.INTER_LINEAR)

    pred_boxes = engine.extract_bboxes(diff_map, img_np.shape[:2])
    return pred_boxes


#Load GT bounding boxes from COCO JSON
def load_gt_bboxes_from_coco(coco, filename_to_id, img_name):
    if img_name not in filename_to_id:
        print(f"[ WARNING ] Image {img_name} not found in annotations.json!")
        return []

    img_id = filename_to_id[img_name]
    ann_ids = coco.getAnnIds(imgIds=[img_id])
    anns = coco.loadAnns(ann_ids)

    gt_boxes = []
    for ann in anns:
        x, y, w, h = ann["bbox"]
        gt_boxes.append([x, y, x + w, y + h])

    return gt_boxes


#Evaluate full dataset using COCO JSON (no masks)
def evaluate_dataset(model, img_dir, ann_json_path, device, threshold):
    coco = COCO(ann_json_path)
    filename_to_id = {img["file_name"]: img["id"] for img in coco.dataset["images"]}

    all_precision = []
    all_recall = []
    total_TP = total_FP = total_FN = 0

    img_files = sorted([f for f in os.listdir(img_dir)
                        if f.lower().endswith((".jpg", ".png", ".jpeg"))])

    print(f"\n=== Starting Evaluation on {len(img_files)} images ===\n")

    for img_name in img_files:
        img_path = os.path.join(img_dir, img_name)

        # predicted bboxes
        pred_boxes = get_predicted_bboxes(model, img_path, 518, device, threshold)

        # COCO ground truth bboxes
        gt_boxes = load_gt_bboxes_from_coco(coco, filename_to_id, img_name)

        if len(gt_boxes) == 0:
            print(f"[ WARNING ] No GT boxes for {img_name}")
            continue

        # compute metrics for this image
        precision, recall, TP, FP, FN = evaluate_bboxes(pred_boxes, gt_boxes)

        print(f"\n----- {img_name} -----")
        print("GT boxes:", len(gt_boxes))
        print("Pred boxes:", len(pred_boxes))
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}")
        print(f"TP={TP}  FP={FP}  FN={FN}")

        all_precision.append(precision)
        all_recall.append(recall)
        total_TP += TP
        total_FP += FP
        total_FN += FN

    # Final metrics
    mean_precision = np.mean(all_precision)
    mean_recall = np.mean(all_recall)

    print("\n==============================")
    print("      FINAL DATASET METRICS   ")
    print("==============================")
    print(f"Avg Precision: {mean_precision:.4f}")
    print(f"Avg Recall:    {mean_recall:.4f}")
    print(f"Total TP={total_TP},  Total FP={total_FP},  Total FN={total_FN}")
    print("==============================\n")

    return mean_precision, mean_recall


#MAIN
if __name__ == "__main__":
    cfg = yaml.safe_load(open("config/inference_config.yaml"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = cfg["model"]["checkpoint_path"]
    threshold = cfg["model"]["thresold"]

    # Load model
    model = load_dictas_model(cfg, model_path, device)

    # User paths
    IMG_DIR = "/SOLUTION/pcb_v0.1/test"
    ANN_JSON = "/SOLUTION/pcb_v0.1/test/_annotations.coco.json"

    evaluate_dataset(model, IMG_DIR, ANN_JSON, device, threshold)
