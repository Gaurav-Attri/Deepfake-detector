import os
import glob
import cv2
from tqdm import tqdm
import albumentations as A

DATA_ROOT = "C:/Users/Guest User/Vision-Transformer/frames"

ORIG_DIR = os.path.join(DATA_ROOT, "original")
FAKE_DIR = os.path.join(DATA_ROOT, "Deepfakes")
MASK_DIR = os.path.join(DATA_ROOT, "Deepfakes_masks")

OUT_ROOT = os.path.join(DATA_ROOT, "augmented")
OUT_ORIG_DIR = os.path.join(OUT_ROOT, "original")
OUT_FAKE_DIR = os.path.join(OUT_ROOT, "Deepfakes")
OUT_MASK_DIR = os.path.join(OUT_ROOT, "Deepfakes_masks")

os.makedirs(OUT_ORIG_DIR, exist_ok=True)
os.makedirs(OUT_FAKE_DIR, exist_ok=True)
os.makedirs(OUT_MASK_DIR, exist_ok=True)

N_AUGS = 2


transform_img = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(
        shift_limit=0.05, scale_limit=0.1, rotate_limit=10,
        border_mode=cv2.BORDER_REFLECT_101, p=0.7
    ),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
    A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.5),
    A.MotionBlur(blur_limit=3, p=0.3),
    A.GaussNoise(p=0.3),
])

transform_img_mask = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.1, rotate_limit=10,
            border_mode=cv2.BORDER_REFLECT_101, p=0.7
        ),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.5),
        A.MotionBlur(blur_limit=3, p=0.3),
        A.GaussNoise(p=0.3),
    ],
    additional_targets={"mask": "mask"}
)

def ensure_dir(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def load_image(path, grayscale=False):
    if grayscale:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img

print("ORIG_DIR: ", ORIG_DIR)
print("FAKE_DIR: ", FAKE_DIR)
print("MASK_DIR: ", MASK_DIR)
print("OUT_ROOT:", OUT_ROOT)


print("\nAugmenting ORIGINAL frames...")

orig_paths = sorted(glob.glob(os.path.join(ORIG_DIR, "**", "*.*"), recursive=True))
print(f"Found {len(orig_paths)} original images.")

for img_path in tqdm(orig_paths):
    img_name = os.path.basename(img_path)
    img = load_image(img_path, grayscale=False)

    cv2.imwrite(os.path.join(OUT_ORIG_DIR, img_name), img)

    name_without_ext, ext = os.path.splitext(img_name)
    for i in range(1, N_AUGS + 1):
        augmented = transform_img(image=img)
        aug_img = augmented["image"]
        out_name = f"{name_without_ext}_aug{i}{ext}"
        cv2.imwrite(os.path.join(OUT_ORIG_DIR, out_name), aug_img)


print("\nAugmenting DEEPFAKE frames + MASKS...")

fake_paths = sorted(glob.glob(os.path.join(FAKE_DIR, "**", "*.*"), recursive=True))
print(f"Found {len(fake_paths)} deepfake images.")

for fake_path in tqdm(fake_paths):
    img_name = os.path.relpath(fake_path, FAKE_DIR)
    fake_img = load_image(fake_path, grayscale=False)

    mask_path = os.path.join(MASK_DIR , img_name)
    if not os.path.exists(mask_path):
        print(f"[WARN] No mask found for {img_name}, skipping.")
        continue

    mask_img = load_image(mask_path, grayscale=True)
    
    out_fake_path = os.path.join(OUT_FAKE_DIR, img_name)
    out_mask_path = os.path.join(OUT_MASK_DIR, img_name)
    ensure_dir(out_fake_path)
    ensure_dir(out_mask_path)

    cv2.imwrite(out_fake_path, fake_img)
    cv2.imwrite(out_mask_path, mask_img)

    fake_base, fake_ext = os.path.splitext(out_fake_path)
    mask_base, mask_ext = os.path.splitext(out_mask_path)

    for i in range(1, N_AUGS + 1):
        augmented = transform_img_mask(image=fake_img, mask=mask_img)
        aug_img = augmented["image"]
        aug_mask = augmented["mask"]

        out_img_name = f"{fake_base}_aug{i}{fake_ext}"
        out_mask_name = f"{mask_base}_aug{i}{mask_ext}"

        ensure_dir(out_img_name)
        ensure_dir(out_mask_name)
        cv2.imwrite(out_img_name, aug_img)
        cv2.imwrite(out_mask_name, aug_mask)

print("\nDone! Augmented data stored in:", OUT_ROOT)
