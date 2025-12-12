import cv2
import os
import numpy as np
from ..engine.engine import DictASInferenceEngine


def run_inference_on_image(model, image_path, img_size, device, thresold=0.5, save_dir="results"):

    #Initialize inference engine
    engine = DictASInferenceEngine(model=model, img_size=img_size, device=device, threshold=thresold)

    #Run inference
    img_np, diff_map, overall_mean = engine.forward(image_path)
    print(diff_map.shape)
    print(f"overall mean:{overall_mean}")

    # Extract bounding boxes from diff_map
    bboxes, abnormal, normal = engine.extract_bboxes(diff_map, img_np.shape[:2])

    # Draw Bounding Boxes on original image
    vis_img = img_np.copy()
    for (x1, y1, x2, y2) in bboxes:
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 2)

    os.makedirs(save_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    #Save anomaly bbox visualization
    anomaly_path = os.path.join(save_dir, f"{base_name}_anomaly.png")
    cv2.imwrite(anomaly_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
    print(f"[OK] Saved anomaly result: {anomaly_path}")


    #Heatmap
    # Normalize diff_map → 0–255
    diff_norm = (diff_map - diff_map.min()) / (diff_map.max() - diff_map.min() + 1e-8)
    diff_norm = (diff_norm * 255).astype(np.uint8)

    #Resize diff map to original image size (smooth)
    diff_resized = cv2.resize(diff_norm,(img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Apply colormap jet → this looks like your "later heatmap"
    heatmap_color = cv2.applyColorMap(diff_resized, cv2.COLORMAP_JET)

    # Save heatmap
    heatmap_path = os.path.join(save_dir, f"{base_name}_heatmap.png")
    cv2.imwrite(heatmap_path, heatmap_color)
    print(f"[OK] Saved smooth heatmap: {heatmap_path}")

    return abnormal, normal

