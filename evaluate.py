import os
import cv2
import torch
import yaml
import numpy as np

from src.models.model import load_dictas_model
from src.engine.engine import DictASInferenceEngine


# ------------------------
# Convert mask → bounding boxes
# ------------------------
def mask_to_bboxes(mask):
    thresh = (mask > 0).astype("uint8") * 255
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        bboxes.append([x, y, x + w, y + h])
    return bboxes


# ------------------------
# IoU between two boxes
# ------------------------
def bbox_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)
    areaA = (a[2]-a[0]) * (a[3]-a[1])
    areaB = (b[2]-b[0]) * (b[3]-b[1])

    union = areaA + areaB - inter
    if union == 0:
        return 0.0
    return inter / union


# ------------------------
# Compare predicted vs ground truth
# ------------------------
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
    recall    = TP / (TP + FN + 1e-6)

    return precision, recall, TP, FP, FN


# ------------------------
# Run inference and return predicted boxes
# ------------------------
def get_predicted_bboxes(model, img_path, img_size, device, threshold):
    engine = DictASInferenceEngine(model=model, img_size=img_size, device=device, threshold=threshold)
    img_np, diff_map = engine.forward(img_path)

    h, w = img_np.shape[:2]
    diff_map = cv2.resize(diff_map, (w, h), interpolation=cv2.INTER_LINEAR)

    pred_boxes = engine.extract_bboxes(diff_map, img_np.shape[:2])
    return pred_boxes


# ------------------------
# Evaluate full dataset
# ------------------------
def evaluate_dataset(model, img_dir, ann_dir, device, threshold):
    all_precision = []
    all_recall = []
    total_TP = total_FP = total_FN = 0

    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(".jpg")])

    for img_name in img_files:
        img_path = os.path.join(img_dir, img_name)

        # matching mask name
        mask_name = os.path.splitext(img_name)[0] + ".png"
        mask_path = os.path.join(ann_dir, mask_name)

        if not os.path.exists(mask_path):
            print(f"[ WARNING ] No mask found for {img_name}")
            continue

        # predicted bboxes
        pred_boxes = get_predicted_bboxes(model, img_path, 518, device, threshold)

        # ground truth bboxes
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt_boxes = mask_to_bboxes(mask)

        # compute metrics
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

    # compute final dataset averages
    mean_precision = np.mean(all_precision)
    mean_recall = np.mean(all_recall)

    print("\n==============================")
    print("      FINAL DATASET METRICS   ")
    print("==============================")
    print(f"Avg Precision: {mean_precision:.4f}")
    print(f"Avg Recall:    {mean_recall:.4f}")
    print(f"Total TP={total_TP}  Total FP={total_FP}  Total FN={total_FN}")
    print("==============================\n")

    return mean_precision, mean_recall


# ------------------------
# MAIN EXECUTION
# ------------------------
if __name__ == "__main__":
    cfg = yaml.safe_load(open("config/inference_config.yaml"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = cfg["model"]["checkpoint_path"]
    threshold = cfg["model"]["thresold"]

    # Load model
    model = load_dictas_model(cfg, model_path, device)

    # USER PROVIDES THESE TWO FOLDERS:
    img_dir = "/SOLUTION/Defect_detection_pcb/test_data/anomaly/images"
    ann_dir = "/SOLUTION/Defect_detection_pcb/test_data/anomaly/masks"

    evaluate_dataset(model, img_dir, ann_dir, device, threshold)
