
import cv2

IMAGE_SIZE = 640


def read_image(path):
    """Baca gambar dari file. OpenCV membaca dengan urutan warna BGR (bukan RGB)."""
    image = cv2.imread(path)
    return image


def read_label_classes(label_path):
    """Baca file label YOLO, hasilnya set berisi class id yang muncul di gambar itu."""
    classes = set()
    with open(label_path, "r") as f:
        for line in f.readlines():
            if line.strip() != "":
                classes.add(int(line.split()[0]))
    return classes


def preprocess_image(image_bgr, size=IMAGE_SIZE):
    """
    Preprocessing: pastikan ukuran gambar 640 x 640.
    Kalau sudah 640 x 640, tidak diubah. Kalau beda, di-resize (stretch) seperti di Roboflow.
    """
    height, width = image_bgr.shape[:2]
    if height != size or width != size:
        image_bgr = cv2.resize(image_bgr, (size, size))
    return image_bgr


def prepare_for_model(image_bgr, size=IMAGE_SIZE):
    """Dipakai nanti di aplikasi: resize lalu ubah BGR -> RGB."""
    image_bgr = preprocess_image(image_bgr, size)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb


def build_augmenter(seed=42):
    """
    Augmentasi yang TIDAK mengubah geometri (sesuai arahan soal capstone):
      - kecerahan dan kontras berubah  (foto terlalu terang / gelap)
      - gamma berubah                  (variasi pencahayaan)
      - noise                          (foto kurang bagus / kamera jelek)
      - blur ringan                    (foto sedikit buram)
    Yang SENGAJA tidak dipakai: flip, rotate, crop, scale (karena itu mengubah geometri).
    Warna (hue) juga tidak diubah, karena warna itu penting untuk membedakan makanan.
    Karena posisi objek tidak berubah, file label (kotak) boleh disalin apa adanya.
    """
    import albumentations as A   # di-import di sini (bukan di atas file), lihat catatan di atas

    augmenter = A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.9),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
    ], seed=seed)
    return augmenter


def augment_image(augmenter, image_bgr):
    """Terapkan augmentasi. Albumentations bekerja di RGB, jadi diubah dulu lalu dikembalikan ke BGR."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = augmenter(image=image_rgb)["image"]
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    return result_bgr
