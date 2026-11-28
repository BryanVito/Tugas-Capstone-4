
import os
import sys
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")   
import matplotlib.pyplot as plt
import pandas as pd

from calorie_data import calculate_calories, get_short_name
from detector import load_model, analyze_image, MODEL_PATH, CONF_THRESHOLD

TEST_IMAGES = "data_siap/test/images"
TEST_LABELS = "data_siap/test/labels"
OUTPUT_DIR = "outputs"
IMAGE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "hasil_tes")

conf = CONF_THRESHOLD
if len(sys.argv) > 1:
    conf = float(sys.argv[1])


print("Langkah 1: membuka model", MODEL_PATH, "| conf =", conf)
model = load_model(MODEL_PATH)
class_names = model.names   
os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)

image_files = sorted(os.listdir(TEST_IMAGES))
print("Jumlah gambar test:", len(image_files))


def read_true_counts(label_path):
    """Baca file label YOLO dan hitung jumlah tiap makanan (jawaban benar)."""
    counts = Counter()
    with open(label_path, "r") as f:
        for line in f.readlines():
            if line.strip() != "":
                class_id = int(line.split()[0])
                counts[class_names[class_id]] += 1
    return dict(counts)


def counts_to_text(counts):
    """Ubah {"Nasi ...": 2} jadi teks pendek "Nasi x2" untuk ditampilkan."""
    if len(counts) == 0:
        return "-"
    parts = []
    for class_name in sorted(counts):
        parts.append(f"{get_short_name(class_name)} x{counts[class_name]}")
    return "; ".join(parts)



print("Langkah 2: menebak semua gambar test ...")
result_rows = []
total_true_counts = Counter()
total_pred_counts = Counter()

for file_name in image_files:
    image_path = os.path.join(TEST_IMAGES, file_name)
    label_path = os.path.join(TEST_LABELS, os.path.splitext(file_name)[0] + ".txt")

    image_bgr = cv2.imread(image_path)
    output = analyze_image(model, image_bgr, conf)

    true_counts = read_true_counts(label_path)
    _, true_calories, _ = calculate_calories(true_counts)
    pred_counts = output["counts"]
    pred_calories = output["total_calories"]

    total_true_counts.update(true_counts)
    total_pred_counts.update(pred_counts)

    result_rows.append({
        "file": file_name,
        "true_foods": counts_to_text(true_counts),
        "pred_foods": counts_to_text(pred_counts),
        "true_calories": true_calories,
        "pred_calories": pred_calories,
        "calorie_error": pred_calories - true_calories,
        "counts_match": true_counts == pred_counts,
    })

   
    annotated_bgr = cv2.cvtColor(output["annotated_rgb"], cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(IMAGE_OUTPUT_DIR, file_name), annotated_bgr)

result_table = pd.DataFrame(result_rows)
result_table.to_csv(os.path.join(OUTPUT_DIR, "hasil_tes.csv"), index=False)


print("Langkah 3: ringkasan hasil kalori")
n_images = len(result_table)
n_match = int(result_table["counts_match"].sum())
mean_abs_error = result_table["calorie_error"].abs().mean()
mean_true = result_table["true_calories"].mean()
n_nothing = int((result_table["pred_foods"] == "-").sum())

print("  Gambar test                         :", n_images)
print("  Jumlah makanan tepat sama dengan asli:", n_match, f"({n_match / n_images * 100:.1f}%)")
print("  Rata-rata kalori asli per gambar     :", round(mean_true, 1), "kal")
print("  Rata-rata selisih kalori (mutlak)    :", round(mean_abs_error, 1), "kal")
print("  Gambar tanpa deteksi sama sekali     :", n_nothing)


print("Langkah 4: jumlah asli vs tebakan per kelas")
class_rows = []
for class_id in sorted(class_names):
    name = class_names[class_id]
    true_total = total_true_counts.get(name, 0)
    pred_total = total_pred_counts.get(name, 0)
    class_rows.append({
        "food": get_short_name(name),
        "true_total": true_total,
        "pred_total": pred_total,
        "difference": pred_total - true_total,
    })
class_table = pd.DataFrame(class_rows)
class_table.to_csv(os.path.join(OUTPUT_DIR, "hasil_tes_per_kelas.csv"), index=False)
print(class_table.to_string(index=False))
print("  difference positif = model kebanyakan menebak, negatif = ada yang terlewat")


fig, ax = plt.subplots(figsize=(11, 5))
x_positions = range(len(class_table))
ax.bar([x - 0.2 for x in x_positions], class_table["true_total"], width=0.4, label="Asli (label)")
ax.bar([x + 0.2 for x in x_positions], class_table["pred_total"], width=0.4, label="Tebakan model")
ax.set_xticks(list(x_positions))
ax.set_xticklabels(class_table["food"], rotation=45, ha="right")
ax.set_ylabel("Jumlah objek di semua gambar test")
ax.set_title(f"Jumlah asli vs tebakan per kelas (conf = {conf})")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "hasil_tes_per_kelas.png"), dpi=120)
plt.close()


print("Langkah 5: 5 gambar dengan selisih kalori terbesar (bahan analisis kesalahan)")
worst = result_table.reindex(result_table["calorie_error"].abs().sort_values(ascending=False).index).head(5)
for _, row in worst.iterrows():
    print(f"  {row['file'][:40]:40s} asli: {row['true_foods']} ({row['true_calories']} kal) | tebakan: {row['pred_foods']} ({row['pred_calories']} kal)")

print()
print("Selesai:")
print("  hasil_tes.csv, hasil_tes_per_kelas.csv, hasil_tes_per_kelas.png, dan gambar di outputs/hasil_tes/")
