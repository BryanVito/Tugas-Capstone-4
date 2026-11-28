
import os
from collections import Counter

import cv2
import numpy as np

from calorie_data import calculate_calories, get_short_name
from pipeline import preprocess_image

MODEL_PATH = "models/best.pt"
CONF_THRESHOLD = 0.25   


def load_model(model_path=MODEL_PATH):
    """Buka model YOLO dari file best.pt."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"File model tidak ketemu: {model_path}. "
            "Taruh best.pt hasil training Colab di folder models/."
        )
    from ultralytics import YOLO
    return YOLO(model_path)


def pil_to_bgr(pil_image):
    """
    Streamlit memberi gambar dalam bentuk PIL (urutan warna RGB).
    Fungsi di file ini memakai OpenCV (urutan warna BGR), jadi diubah dulu.
    PENTING: model YOLO menganggap gambar array numpy itu BGR. Kalau RGB masuk tanpa diubah,
    merah dan biru tertukar dan hasil tebakan jadi lebih jelek.
    """
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def detect_foods(model, image_bgr, conf=CONF_THRESHOLD):
    """
    Deteksi makanan di satu gambar.
    Masukan : image_bgr = gambar dari cv2.imread (BGR)
    Keluaran: dictionary berisi
        counts        = jumlah tiap kelas, contoh {"Nasi -129 kal per 100gr-": 1}
        detections    = daftar tebakan (nama, keyakinan, kotak)
        annotated_rgb = gambar yang sudah digambari kotak (RGB, siap ditampilkan)
    """
    
    image_bgr = preprocess_image(image_bgr)

    result = model.predict(image_bgr, conf=conf, imgsz=640, verbose=False)[0]

    detections = []
    class_list = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        detections.append({
            "class_name": class_name,
            "short_name": get_short_name(class_name),
            "confidence": round(confidence, 3),
            "box": [round(x1), round(y1), round(x2), round(y2)],
        })
        class_list.append(class_name)

    counts = dict(Counter(class_list))  

    annotated_bgr = result.plot()       
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    return {"counts": counts, "detections": detections, "annotated_rgb": annotated_rgb}


def analyze_image(model, image_bgr, conf=CONF_THRESHOLD):
    """Deteksi + hitung kalori sekaligus. Ini yang nanti dipanggil oleh app Streamlit."""
    output = detect_foods(model, image_bgr, conf)
    rows, total_calories, ignored = calculate_calories(output["counts"])

    output["rows"] = rows                      
    output["total_calories"] = total_calories
    output["ignored"] = ignored               

    if len(rows) == 0:
        output["message"] = "Tidak ada makanan yang terdeteksi di gambar ini."
    else:
        output["message"] = ""
    return output
