import os
import yaml
import cv2
import random 
import torch 
import numpy as np 
from PIL import Image
import collections.abc
from easydict import EasyDict as edict
from itertools import repeat
from torch import Tensor, nn 
from torch.nn import functional as F 
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC


#load yaml 
def load_yaml_config(yaml_config):
    with open(yaml_config,"r") as f:
        config = yaml.safe_load(f)
    return edict(config)


#Load images
def load_images_from_dir(dir_path):
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    return sorted([
        os.path.join(dir_path, f)
        for f in os.listdir(dir_path)
        if f.lower().endswith(valid_exts)
    ])


#Image Preprocessing: resize->tensor conversion
def _convert_image_to_rgb(image):
    return image.convert("RGB")

def _transform_test(n_px):
    return Compose([
        Resize((n_px,n_px), interpolation=BICUBIC),
        CenterCrop((n_px,n_px)),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


#removal(feature map CLS token)
def norm_patch(patches, is_forget = False):
    if is_forget:
        patches = patches[:,1:,:]
    return patches


#random seed
def setup_seed(seed):  
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False 


#From PyTorch internals
def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable):
            return x
        return tuple(repeat(x, n))
    return parse


to_1tuple = _ntuple(1)
to_2tuple = _ntuple(2)
to_3tuple = _ntuple(3)
to_4tuple = _ntuple(4)
to_ntuple = lambda n, x: _ntuple(n)(x)


#binary mask visualization
def binary_mask(img_path, anomaly_map, save_path):

    raw_img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    orig_h, orig_w = raw_img.shape[:2]

    # Ensure anomaly map is 2D
    if anomaly_map.ndim == 3:
        anomaly_map = anomaly_map.squeeze()

    #Resize anomaly map (use NEAREST for masks if you want sharper edges)
    anomaly_resized = cv2.resize(anomaly_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    #Binary mask
    binary_mask_vis = np.zeros((orig_h, orig_w), dtype=np.uint8)
    binary_mask_vis[anomaly_resized > 0.08] = 255
    

    #Convert to 3 channels for concatenation
    binary_mask_vis = cv2.cvtColor(binary_mask_vis, cv2.COLOR_GRAY2BGR)

    #Concatenate
    gap = np.ones((orig_h, 10, 3), dtype=np.uint8) * 255
    vis_concat = np.concatenate([raw_img, gap, binary_mask_vis], axis=1)

    #Save
    save_name = f"{os.path.splitext(os.path.basename(img_path))[0]}.png"
    cv2.imwrite(os.path.join(save_path, save_name), vis_concat)

