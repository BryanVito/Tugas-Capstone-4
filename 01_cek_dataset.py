
import os
import random
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from calorie_data import get_short_name

DATA_DIR = "data_asli"      
OUTPUT_DIR = "outputs"    
SPLITS = ["train", "valid", "test"]

os.makedirs(OUTPUT_DIR, exist_ok=True)


with open(os.path.join(DATA_DIR, "data.yaml"), "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

class_names = config["names"]
print("Jumlah kelas (nc):", config["nc"])
for i, name in enumerate(class_names):
    print(" ", i, "=", name)

all_counts = {}
problems = []  

for split in SPLITS:
    image_dir = os.path.join(DATA_DIR, split, "images")
    label_dir = os.path.join(DATA_DIR, split, "labels")

    image_files = sorted(os.listdir(image_dir))
    label_files = sorted(os.listdir(label_dir))
    print("\n=== Split:", split, "===")
    print("Jumlah gambar:", len(image_files), "| jumlah file label:", len(label_files))

    counter = Counter()
    empty_labels = 0

    for label_file in label_files:
        label_path = os.path.join(label_dir, label_file)
        with open(label_path, "r") as f:
            lines = [line.strip() for line in f.readlines() if line.strip() != ""]

        if len(lines) == 0:
            empty_labels = empty_labels + 1 

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                problems.append(f"{split}/{label_file}: isi baris bukan 5 angka -> {line}")
                continue
            class_id = int(parts[0])
            coords = [float(p) for p in parts[1:]]
            if class_id >= len(class_names):
                problems.append(f"{split}/{label_file}: class id {class_id} di luar daftar kelas")
            if any(c < 0 or c > 1 for c in coords):
                problems.append(f"{split}/{label_file}: ada koordinat di luar 0-1")
            counter[class_id] = counter[class_id] + 1

    image_names = set(os.path.splitext(x)[0] for x in image_files)
    label_names = set(os.path.splitext(x)[0] for x in label_files)
    if image_names != label_names:
        problems.append(f"{split}: nama file gambar dan label tidak cocok semua")

    print("Label kosong (tanpa box):", empty_labels)
    print("Total box:", sum(counter.values()))
    all_counts[split] = counter

table_rows = []
for class_id, name in enumerate(class_names):
    table_rows.append({
        "class_id": class_id,
        "class_name": get_short_name(name),
        "train": all_counts["train"][class_id],
        "valid": all_counts["valid"][class_id],
        "test": all_counts["test"][class_id],
    })

table = pd.DataFrame(table_rows)
table["total"] = table["train"] + table["valid"] + table["test"]
print("\nJumlah box per kelas:")
print(table.to_string(index=False))
table.to_csv(os.path.join(OUTPUT_DIR, "jumlah_box_per_kelas.csv"), index=False)

for _, row in table.iterrows():
    if row["total"] > 0 and (row["valid"] == 0 or row["test"] == 0):
        problems.append(
            f"Kelas '{row['class_name']}' tidak ada di valid/test "
            f"(valid={row['valid']}, test={row['test']}), padahal di train ada {row['train']}"
        )


size_counter = Counter()
for split in SPLITS:
    image_dir = os.path.join(DATA_DIR, split, "images")
    for image_file in os.listdir(image_dir):
        image = cv2.imread(os.path.join(image_dir, image_file))
        if image is None:
            problems.append(f"{split}/{image_file}: gambar tidak bisa dibuka")
            continue
        height, width = image.shape[:2]
        size_counter[(width, height)] = size_counter[(width, height)] + 1
print("\nUkuran gambar (lebar, tinggi) -> jumlah:", dict(size_counter))


plt.figure(figsize=(11, 5))
x_positions = range(len(table))
bar_width = 0.27
plt.bar([x - bar_width for x in x_positions], table["train"], width=bar_width, label="train")
plt.bar([x for x in x_positions], table["valid"], width=bar_width, label="valid")
plt.bar([x + bar_width for x in x_positions], table["test"], width=bar_width, label="test")
plt.xticks(list(x_positions), table["class_name"], rotation=60, ha="right")
plt.ylabel("jumlah box")
plt.title("Jumlah box per kelas (dataset asli)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "jumlah_box_per_kelas.png"), dpi=120)
plt.close()


random.seed(42)  
train_images = sorted(os.listdir(os.path.join(DATA_DIR, "train", "images")))
samples = random.sample(train_images, 6)

fig, axes = plt.subplots(2, 3, figsize=(14, 9))
for ax, image_file in zip(axes.flatten(), samples):
    image_path = os.path.join(DATA_DIR, "train", "images", image_file)
    label_path = os.path.join(DATA_DIR, "train", "labels", os.path.splitext(image_file)[0] + ".txt")

    image = cv2.imread(image_path)                      
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)      
    height, width = image.shape[:2]

    with open(label_path, "r") as f:
        lines = [line.split() for line in f.readlines() if line.strip() != ""]

    for parts in lines:
        class_id = int(parts[0])
        x_center, y_center, box_w, box_h = [float(p) for p in parts[1:]]
        x1 = int((x_center - box_w / 2) * width)
        y1 = int((y_center - box_h / 2) * height)
        x2 = int((x_center + box_w / 2) * width)
        y2 = int((y_center + box_h / 2) * height)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(image, get_short_name(class_names[class_id]), (x1 + 4, y1 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    ax.imshow(image)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "contoh_box.png"), dpi=100)
plt.close()


print("\n=== Masalah yang ditemukan ===")
if len(problems) == 0:
    print("Tidak ada masalah.")
for p in problems:
    print("-", p)

print("\nSelesai. Cek folder", OUTPUT_DIR)
