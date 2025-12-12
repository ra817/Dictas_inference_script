import os
from PIL import Image

def crop_into_patches(image_path, output_dir, patch_size=518, overlap=True):
    img = Image.open(image_path)
    img_name = os.path.splitext(os.path.basename(image_path))[0]

    W, H = img.size
    pw = ph = patch_size

    # Use 50% overlap if enabled
    stride = patch_size // 2 if overlap else patch_size

    print(f"Image: {img_name}, Size: {W}x{H}, Stride={stride}")

    os.makedirs(output_dir, exist_ok=True)

    patch_idx = 1

    for y in range(0, H, stride):
        for x in range(0, W, stride):

            box = (x, y, x + pw, y + ph)
            patch = img.crop(box)

            if patch.size != (pw, ph):
                padded = Image.new("RGB", (pw, ph), (0, 0, 0))
                padded.paste(patch, (0, 0))
                patch = padded

            patch_filename = f"{img_name}_patch_{patch_idx}.png"
            patch.save(os.path.join(output_dir, patch_filename))

            print(f"Saved: {patch_filename}")
            patch_idx += 1



# Example usage
image_path = "/SOLUTION/Defect_detection_pcb/dataset/golden_board_metafloor/set_2/PXL_20251120_231451519.jpg"
output_dir = "output_patches"
crop_into_patches(image_path, output_dir, overlap=True)
