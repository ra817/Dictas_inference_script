# '''
# We have backbone named DinoV2-base variant(86 million) parameters.
# one model dictas-dinov2 is used this as a frozen backbone and tried to distill knowledge to the dictionary layers of it.

# Another model we have used which is multi-class defect detection model.
# there we tried to fine tune whole layers including the frozen backbone as well.

# problem statement:- can these finetuned backbone of later model will increase or decrease if we will replace with former 
# backbone.

# '''


# import torch
# import argparse

# ckpt_path = "/home/AD/rsahoo/GenAI_projects/PCB_DEFECT_DETECTION/dictas_dinov2/infernce-engine/models/rf-deter-v0/checkpoint_best_ema.pth"   # <-- change filename

# # Allow argparse.Namespace if needed
# torch.serialization.add_safe_globals([argparse.Namespace])

# # Load the full checkpoint
# ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

# print("Checkpoint keys:", ckpt.keys())

# # The actual neural network weights are here
# model_sd = ckpt["model"]

# print("\nTotal model state_dict keys:", len(model_sd))

# print("\n========== FIRST 200 KEYS ==========\n")
# for i, k in enumerate(model_sd.keys()):
#     print(k)

from PIL import Image
import os

image_path = "/home/AD/rsahoo/GenAI_projects/PCB_DEFECT_DETECTION/dictas_dinov2/inference/testing_data/img_1.png"
save_dir = "equal_patches"
os.makedirs(save_dir, exist_ok=True)

img = Image.open(image_path)
W, H = img.size

patch_w = W // 3
patch_h = H // 3

patch_id = 1

for row in range(3):
    for col in range(3):
        left   = col * patch_w
        top    = row * patch_h
        right  = left + patch_w
        bottom = top + patch_h

        patch = img.crop((left, top, right, bottom))
        patch.save(f"{save_dir}/patch_{patch_id}.jpg")
        patch_id += 1

print("Done! 9 equal patches saved.")
