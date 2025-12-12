import torch
import time
import yaml
import argparse
import os
from src.inference.runner import run_inference_on_image
from src.models.model import load_dictas_model


def load_config(config_path: str):
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="PCB Defect Detection Inference")

    parser.add_argument(
        "--config",
        type=str,
        default="config/inference_config.yaml",
        help="Path to the inference configuration file",
    )

    # Option 1: Single image
    parser.add_argument(
        "--img",
        type=str,
        help="Path to a single input image",
    )

    # Option 2: Folder of images
    parser.add_argument(
        "--img_dir",
        type=str,
        help="Path to a directory containing multiple images",
    )

    return parser.parse_args()


def get_all_images(folder_path):
    """Return a list of full image paths in folder (recursively)."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    img_list = []

    for root, dirs, files in os.walk(folder_path):
        for name in files:
            if name.lower().endswith(exts):
                img_list.append(os.path.join(root, name))

    return img_list


def main():

    global_normal=0
    global_abnormal=0

    args = parse_args()

    # Validate input mode
    if (args.img is None) and (args.img_dir is None):
        raise ValueError("Please provide --img OR --img_dir")

    if (args.img is not None) and (args.img_dir is not None):
        raise ValueError("Use only one input mode: --img OR --img_dir, not both.")

    # Load configuration
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



    # Model loading timing
    model_load_start = time.perf_counter()

    model_path = config["model"]["checkpoint_path"]
    model = load_dictas_model(config, model_path, device)

    model_load_time = time.perf_counter() - model_load_start
    print(f"Model loaded in {model_load_time:.2f} seconds")

    threshold = config["model"]["thresold"]
    save_root = config["output"]["save_root"]
    img_size = config["Data"]["image_size"]



    #Inference mode: SINGLE IMAGE
    if args.img is not None:
        print(f"\nRunning inference on single image: {args.img}")

        inference_start = time.perf_counter()

        abnormal, normal = run_inference_on_image(
            model=model,
            image_path=args.img,
            img_size=img_size,
            device=device,
            thresold=threshold,
            save_dir=save_root
        )
        global_abnormal+=abnormal
        global_normal+=normal

        total_inference_time = time.perf_counter() - inference_start

    #Inference mode: FOLDER
    if args.img_dir is not None:
        print(f"\nRunning inference on folder: {args.img_dir}")

        image_list = get_all_images(args.img_dir)
        if len(image_list) == 0:
            raise ValueError("No images found in the provided folder.")

        print(f"Found {len(image_list)} images.")

        inference_start = time.perf_counter()

        for idx, img_path in enumerate(image_list):
            print(f"[{idx+1}/{len(image_list)}] Processing: {img_path}")

            abnormal, normal = run_inference_on_image(
                model=model,
                image_path=img_path,
                img_size=img_size,
                device=device,
                thresold=threshold,
                save_dir=save_root
            )
            global_abnormal+=abnormal
            global_normal+=normal

        total_inference_time = time.perf_counter() - inference_start

    print(f"TOTAL NORMAL PATCHES   = {global_normal}")
    print(f"TOTAL ABNORMAL PATCHES = {global_abnormal}")
    print(f"\nFolder inference completed in {total_inference_time:.2f} seconds")
    print(f"Total script runtime: {model_load_time + total_inference_time:.2f} seconds")


if __name__ == "__main__":
    main()
