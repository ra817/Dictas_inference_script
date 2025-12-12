import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

class AnomalyEvaluator:
    def __init__(self):
        self.results = []

    def evaluate_image(self, pred_mask, gt_mask, diff_map):
        gt_flat = gt_mask.flatten()
        pred_flat = pred_mask.flatten()

        prec = precision_score(gt_flat, pred_flat, zero_division=0)
        rec = recall_score(gt_flat, pred_flat, zero_division=0)
        f1 = f1_score(gt_flat, pred_flat, zero_division=0)
        ap = average_precision_score(gt_flat, diff_map.flatten())

        self.results.append((prec, rec, f1, ap))
        return prec, rec, f1, ap

    def summarize(self):
        arr = np.array(self.results)
        return {
            "precision": arr.mean(),
            "recall": arr.mean(),
            "f1": arr.mean(),
            "ap": arr.mean()
        }
