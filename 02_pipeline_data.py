
import os
import random
import shutil
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from calorie_data import get_short_name
from pipeline import read_image, read_label_classes, preprocess_image, build_augmenter, augment_image

# ---------- Pengaturan ----------
SOURCE_DIR = "data_asli"
TARGET_DIR = "data_siap"
OUTPUT_DIR = "outputs"
SPLITS = ["train", "valid", "test"]
VALID_RATIO = 0.10
TEST_RATIO = 0.10
AUG_COPIES = 2         
REAL_CLASSES = range(12)  

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(SOURCE_DIR, "data.yaml"), "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)
class_names = config["names"]


all_items = []  
for split in SPLITS:
    image_dir = os.path.join(SOURCE_DIR, split, "images")
    label_dir = os.path.join(SOURCE_DIR, split, "labels")
    for image_file in sorted(os.listdir(image_dir)):
        label_file = os.path.splitext(image_file)[0] + ".txt"
        classes_here = read_label_classes(os.path.join(label_dir, label_file))
        all_items.append((split, image_file, label_file, classes_here))
print("Langkah 1: total gambar yang di-load =", len(all_items))


total = len(all_items)
n_valid = round(total * VALID_RATIO)
n_test = round(total * TEST_RATIO)


images_per_class = Counter()
for item in all_items:
    for class_id in item[3]:
        images_per_class[class_id] += 1


def minimum_needed(class_id):
    """Syarat minimal jumlah gambar kelas itu di valid dan di test."""
    if images_per_class[class_id] >= 60:
        return 3
    if images_per_class[class_id] >= 20:
        return 2
    return 1


def split_is_good(valid_items, test_items):
    for class_id in REAL_CLASSES:
        in_valid = sum(1 for item in valid_items if class_id in item[3])
        in_test = sum(1 for item in test_items if class_id in item[3])
        if in_valid < minimum_needed(class_id) or in_test < minimum_needed(class_id):
            return False
    return True


junk_items = [item for item in all_items if 12 in item[3]]
normal_items = [item for item in all_items if 12 not in item[3]]

chosen_seed = None
for seed in range(0, 1000):
    indexes = list(range(len(normal_items)))
    random.Random(seed).shuffle(indexes)
    valid_items = [normal_items[i] for i in indexes[:n_valid]]
    test_items = [normal_items[i] for i in indexes[n_valid:n_valid + n_test]]
    train_items = [normal_items[i] for i in indexes[n_valid + n_test:]] + junk_items
    if split_is_good(valid_items, test_items):
        chosen_seed = seed
        break

if chosen_seed is None:
    raise SystemExit("Tidak ada seed yang cocok. Longgarkan syarat minimal di minimum_needed().")

print("Langkah 2: seed yang dipakai =", chosen_seed)
print("  train =", len(train_items), "| valid =", len(valid_items), "| test =", len(test_items))

new_splits = {"train": train_items, "valid": valid_items, "test": test_items}


if os.path.exists(TARGET_DIR):
    shutil.rmtree(TARGET_DIR) 

for split, items in new_splits.items():
    os.makedirs(os.path.join(TARGET_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(TARGET_DIR, split, "labels"), exist_ok=True)

    for old_split, image_file, label_file, _ in items:
        old_image_path = os.path.join(SOURCE_DIR, old_split, "images", image_file)
        old_label_path = os.path.join(SOURCE_DIR, old_split, "labels", label_file)
        new_image_path = os.path.join(TARGET_DIR, split, "images", image_file)
        new_label_path = os.path.join(TARGET_DIR, split, "labels", label_file)

        image = read_image(old_image_path)
        fixed_image = preprocess_image(image) 
        if fixed_image.shape == image.shape:
            shutil.copy(old_image_path, new_image_path)   
        else:
            cv2.imwrite(new_image_path, fixed_image)     
        shutil.copy(old_label_path, new_label_path)
print("Langkah 3: gambar dan label sudah disalin ke", TARGET_DIR)


augmenter = build_augmenter(seed=42)
train_image_dir = os.path.join(TARGET_DIR, "train", "images")
train_label_dir = os.path.join(TARGET_DIR, "train", "labels")

original_train_files = sorted(os.listdir(train_image_dir))
for image_file in original_train_files:
    name, extension = os.path.splitext(image_file)
    image = read_image(os.path.join(train_image_dir, image_file))

    for copy_number in range(1, AUG_COPIES + 1):
        new_image = augment_image(augmenter, image)
        new_name = f"{name}_aug{copy_number}"
        cv2.imwrite(os.path.join(train_image_dir, new_name + extension), new_image)
        shutil.copy(os.path.join(train_label_dir, name + ".txt"),
                    os.path.join(train_label_dir, new_name + ".txt"))
print("Langkah 4: augmentasi selesai. Gambar train sekarang =", len(os.listdir(train_image_dir)))


new_config = {
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": config["nc"],
    "names": class_names,
}
yaml_path = os.path.join(TARGET_DIR, "data_siap.yaml")
with open(yaml_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(new_config, f, allow_unicode=True, sort_keys=False)
print("Langkah 5: file yaml ditulis di", yaml_path)


summary_rows = []
split_counts = {}
for split in SPLITS:
    image_dir = os.path.join(TARGET_DIR, split, "images")
    label_dir = os.path.join(TARGET_DIR, split, "labels")
    n_images = len(os.listdir(image_dir))
    n_labels = len(os.listdir(label_dir))
    box_counter = Counter()
    for label_file in os.listdir(label_dir):
        with open(os.path.join(label_dir, label_file), "r") as f:
            for line in f.readlines():
                if line.strip() != "":
                    box_counter[int(line.split()[0])] += 1
    split_counts[split] = box_counter
    print(f"  {split}: gambar={n_images} label={n_labels} box={sum(box_counter.values())}")
    if n_images != n_labels:
        print("  PERINGATAN: jumlah gambar dan label tidak sama!")

for class_id, name in enumerate(class_names):
    summary_rows.append({
        "class_id": class_id,
        "class_name": get_short_name(name),
        "train_boxes_incl_aug": split_counts["train"][class_id],
        "valid_boxes": split_counts["valid"][class_id],
        "test_boxes": split_counts["test"][class_id],
    })
summary = pd.DataFrame(summary_rows)
print("\nRingkasan box per kelas setelah pipeline:")
print(summary.to_string(index=False))
summary.to_csv(os.path.join(OUTPUT_DIR, "ringkasan_pipeline.csv"), index=False)


example_files = original_train_files[:2]
fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
for row, image_file in enumerate(example_files):
    name, extension = os.path.splitext(image_file)
    versions = [image_file, name + "_aug1" + extension, name + "_aug2" + extension]
    titles = ["asli", "augmentasi 1", "augmentasi 2"]
    for col in range(3):
        image = read_image(os.path.join(train_image_dir, versions[col]))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        axes[row][col].imshow(image)
        axes[row][col].set_title(titles[col])
        axes[row][col].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "contoh_augmentasi.png"), dpi=100)
plt.close()

print("\nSelesai. Folder", TARGET_DIR, "siap dipakai untuk training.")
