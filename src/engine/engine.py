import torch
import numpy as np
import cv2
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F
from skimage import measure


class DictASInferenceEngine:
    def __init__(self, model, img_size, device, threshold=0.1):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.threshold = threshold
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225)),
        ])



    @torch.no_grad()
    def forward(self, img_path):
        img_pil = Image.open(img_path).convert("RGB")
        img_tensor = self.transform(img_pil).unsqueeze(0).to(self.device)

        diff, overall_mean = self.model(img_tensor)
        num_patches = diff.shape[1]                #getting total patch count in diff 
        h = int(np.floor(np.sqrt(num_patches)))    #calculatng the height & width of incoming patch 
        w = int(np.ceil(num_patches / h))
        diff_map = diff[:, :h * w].view(h, w).cpu().numpy()   #converting 1D to 2D tensor to get the heatmap 
        diff_map = (diff_map - diff_map.min()) / (diff_map.max() - diff_map.min() + 1e-8)
        print(diff_map.mean())
        
        return np.array(img_pil), diff_map, overall_mean



    def extract_bboxes(self, diff_map, img_size, min_area=50):
        mask = (diff_map > self.threshold).astype(np.uint8)
        mask_resized = cv2.resize(mask, img_size[::-1])
        labels = measure.label(mask_resized)
        props = measure.regionprops(labels)
        bboxes = [(p.bbox[1], p.bbox[0], p.bbox[3], p.bbox[2]) for p in props if p.area >= min_area]
        num_abnormal_patches = int((diff_map > self.threshold).sum())
        num_normal_patches = int((diff_map <= self.threshold).sum())

        return bboxes, num_abnormal_patches, num_normal_patches