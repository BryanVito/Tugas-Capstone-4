
import glob
import os
import random
from collections import Counter

import cv2
import numpy as np
import yaml

from calorie_data import calculate_calories


TEST_IMAGE_DIR = "data_siap/test/images"
TEST_LABEL_DIR = "data_siap/test/labels"
YAML_PATH = "data_siap/data_siap.yaml"
OUTPUT_DIR = "uji_app"
SEED = 7


HARD_CASE_MANY_FOODS = "IMG-mi8lite-23-"   
HARD_CASE_TEMPE = "tempe-goreng4"         


def load_class_names(yaml_path):
    """Baca daftar nama kelas dari data_siap.yaml, hasilnya list (urutan = nomor kelas)."""
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names)]
    return names


def find_image(name_part):
    """Cari satu gambar test yang namanya mengandung potongan teks tertentu."""
    for path in sorted(glob.glob(os.path.join(TEST_IMAGE_DIR, "*"))):
        if name_part in os.path.basename(path):
            return path
    return None


def true_answer(image_path, class_names):
    """Baca file label gambar ini, hitung jumlah tiap makanan, lalu ubah jadi kalori."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    label_path = os.path.join(TEST_LABEL_DIR, stem + ".txt")
    class_list = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f.readlines():
                if line.strip() != "":
                    class_list.append(class_names[int(line.split()[0])])
    counts = dict(Counter(class_list))
    rows, total, ignored = calculate_calories(counts)
    if len(rows) == 0:
        return "tidak ada makanan", 0
    text = "; ".join(row["food"] + " x" + str(row["amount"]) for row in rows)
    return text, total


def make_dark(image, factor=0.3):
    """Gelapkan gambar: semua piksel dikali 0.3."""
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def make_blur(image, kernel=31):
    """Buramkan gambar dengan Gaussian blur (kernel harus ganjil)."""
    return cv2.GaussianBlur(image, (kernel, kernel), 0)


def make_not_food(size=640):
    """Gambar buatan yang jelas bukan makanan: gradasi warna dan kotak-kotak."""
    x = np.linspace(0, 255, size, dtype=np.uint8)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:, :, 0] = x[None, :]         
    image[:, :, 1] = x[:, None]         
    image[:, :, 2] = 255 - x[None, :]    
    for i in range(0, size, 80):        
        cv2.line(image, (i, 0), (i, size), (255, 255, 255), 3)
        cv2.line(image, (0, i), (size, i), (255, 255, 255), 3)
    return image


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    class_names = load_class_names(YAML_PATH)

    all_images = sorted(glob.glob(os.path.join(TEST_IMAGE_DIR, "*")))
    many_foods = find_image(HARD_CASE_MANY_FOODS)
    tempe_case = find_image(HARD_CASE_TEMPE)

    other_images = [p for p in all_images if p not in (many_foods, tempe_case)]
    rng = random.Random(SEED)
    normal_a, normal_b = rng.sample(other_images, 2)

    plan = [
        ("1_normal_a.jpg", normal_a, None, "Normal"),
        ("2_normal_b.jpg", normal_b, None, "Normal"),
        ("3_banyak_makanan.jpg", many_foods, None, "Banyak makanan (kasus sulit)"),
        ("4_kasus_tempe.jpg", tempe_case, None, "Tempe (kasus sulit: dulu tidak terdeteksi)"),
        ("5_gelap.jpg", normal_a, make_dark, "Gelap (dari gambar normal A)"),
        ("6_buram.jpg", normal_b, make_blur, "Buram (dari gambar normal B)"),
    ]

    print("Gambar uji dibuat di folder:", OUTPUT_DIR)
    print()
    for file_name, source_path, effect, label in plan:
        if source_path is None:
            print("LEWATI", file_name, "(gambar sumber tidak ketemu di", TEST_IMAGE_DIR + ")")
            continue
        image = cv2.imread(source_path)
        if effect is not None:
            image = effect(image)
        cv2.imwrite(os.path.join(OUTPUT_DIR, file_name), image)
        answer, total = true_answer(source_path, class_names)
        print(file_name, "|", label)
        print("    jawaban asli:", answer, "| total", total, "kal")

    cv2.imwrite(os.path.join(OUTPUT_DIR, "7_bukan_makanan.png"), make_not_food())
    print("7_bukan_makanan.png | Gambar buatan, bukan makanan")
    print("    jawaban asli: tidak ada makanan | total 0 kal")
    print()
    print("Gambar ke-8: foto sendiri. Taruh juga di folder", OUTPUT_DIR + ".")
    print("Selesai")


if __name__ == "__main__":
    main()
