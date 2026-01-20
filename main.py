import os
import cv2
import json
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

from models.dictionary.DictAS import MyDictionary
from models.backbone.model_CLIP import Load_CLIP
from utils import _transform_test, load_images_from_dir, load_yaml_config, norm_patch, setup_seed, binary_mask


#MAIN TEST
def test(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(config.output.save_dir, exist_ok=True)

    #BACKBONE LAYERS
    model_CLIP, _, _ = Load_CLIP(config.preprocessing.image_size, config.backbone.checkpoint, device=device)
    model_CLIP.eval().to(device)

    #DICTIONARY LAYERS
    with open(config.backbone.config, "r") as f:
        model_configs = json.load(f)

    Mymodel = MyDictionary(model_configs, config).to(device)
    Mymodel.eval()

    checkpoint = torch.load(config.dictionary.checkpoint, map_location=device)
    Mymodel.load_state_dict(checkpoint["Mymodel"])


    #TEST DATA
    transform_image = _transform_test(config.preprocessing.image_size)
    image_paths = load_images_from_dir(config.data.path)
    assert len(image_paths) >= 2, "Need at least 2 images"

    #DICTIONARY MEMORY
    patch_good_tokens_memory = None


    for idx, img_path in enumerate(image_paths):
        print(f"[{idx+1}/{len(image_paths)}] {os.path.basename(img_path)}")

        #Image loading
        img_pil = Image.open(img_path)
        img_tensor = transform_image(img_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            _, _, patch_tokens = model_CLIP.encode_image(img_tensor, config.backbone.layers)
            patch_tokens = [norm_patch(p, True) for p in patch_tokens]
            patch_tokens = [Mymodel.Value_Generator(p) for p in patch_tokens]

        #Init memory
        if idx == 0:
            patch_good_tokens_memory = patch_tokens
            print("Dictionary initialized")
            continue

        #Test
        with torch.no_grad():
            anomaly_map_list, _ = Mymodel(patch_tokens, patch_good_tokens_memory)

            anomaly_maps = []
            for amap in anomaly_map_list:
                amap = F.interpolate(amap.unsqueeze(1), size=config.preprocessing.image_size, mode="bilinear", align_corners=True).squeeze()
                anomaly_maps.append(amap)

            anomaly_map = torch.mean(torch.stack(anomaly_maps, dim=0), dim=0).cpu().numpy()
            anomaly_map = gaussian_filter(anomaly_map, sigma=config.postprocessing.sigm)


        #VISUALIZATION
        binary_mask(img_path, anomaly_map, save_path=config.output.save_dir)

        #Update memory
        updated_memory = []
        for old, new in zip(patch_good_tokens_memory, patch_tokens):
            updated_memory.append(torch.cat([old, new], dim=0))
        patch_good_tokens_memory = updated_memory




if __name__ == "__main__":

    config = load_yaml_config("config/default.yaml")
    torch.cuda.set_device(config.system.device)
    setup_seed(config.system.seed)
    test(config)
