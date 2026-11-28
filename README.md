# Kalkulator Kalori Makanan (YOLO + Streamlit)

Capstone Project Modul 4 (Computer Vision) - Purwadhika.

Aplikasi web yang menerima foto makanan, mendeteksi makanannya dengan model YOLO, lalu
menghitung total kalori dari tabel kalori yang diberikan di soal.

- **Aplikasi (Streamlit Cloud):** _(isi link setelah deploy)_
- **Video penjelasan:** _(isi link YouTube / Google Drive)_

## Cara kerja singkat

1. Pengguna meng-upload foto (jpg / jpeg / png) lalu menekan **Deteksi Makanan**.
2. Gambar diubah ke ukuran 640 x 640 (sama seperti saat training).
3. Model YOLO12n (`models/best.pt`) menggambar kotak di setiap makanan yang ditemukan.
4. Jumlah tiap makanan dikalikan kalori per porsinya (`calorie_data.py`), lalu dijumlahkan.
5. Aplikasi menampilkan gambar berkotak, tabel kalori, dan total kalori.

Contoh dari soal: 2 Ayam Goreng + 1 Capcay = 2 x 260 + 67 = 587 kal.

## Data dan model

- Dataset: Roboflow **Calory** (13 kelas; kelas `food-z7P4` tidak punya data kalori di soal, jadi diabaikan saat menghitung).
- Pembagian data ulang sendiri: train 2340 / valid 97 / test 97 gambar.
- Augmentasi buatan sendiri yang **tidak mengubah geometri** (tanpa flip dan rotate): kecerahan, kontras, gamma, noise, blur ringan.
- Model: YOLO12n pretrained (transfer learning), ultralytics 8.4.216, `imgsz` 640, early stopping (patience 15), dilatih di Google Colab (GPU T4).
- Metrik evaluasi: **mAP50** dan mAP50-95 (cocok untuk deteksi objek), plus precision dan recall.

Hasil pada data uji (97 gambar):

| Metrik | Nilai |
|---|---|
| mAP50 | 0.680 |
| mAP50-95 | 0.412 |
| Precision | 0.730 |
| Recall | 0.616 |

Tes kalori (ambang keyakinan 0.25): jumlah makanan tepat pada 67 dari 97 gambar,
rata-rata selisih kalori 54.4 kal.

## Keterbatasan

- Model hanya mengenali 13 kelas dari dataset ini, bukan semua makanan.
- Kelas lemah: Sayur Sop, Tahu, Tempe, dan Ayam Goreng. Tempe sering tidak terdeteksi (terutama di foto bergaya profesional atau sudut yang tidak biasa).
- Telur Rebus kadang terdeteksi berlebihan (kotak hantu), jadi kalori bisa meleset.
- Data uji kecil, jadi angka di atas masih punya ketidakpastian.
- Kalori dihitung per butir / per 100 gr sesuai tabel soal, bukan berat asli di foto.

## Struktur folder

| File / folder | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `detector.py` | Fungsi deteksi + hitung kalori |
| `calorie_data.py` | Tabel kalori dari soal |
| `pipeline.py` | Pengolahan gambar dan augmentasi |
| `models/best.pt` | Model hasil training |
| `01_cek_dataset.py`, `02_pipeline_data.py` | Cek dataset dan pipeline data |
| `03_training_colab.ipynb` | Notebook training di Colab |
| `04_tes_deteksi.py` | Evaluasi di data uji + tes kalori |
| `05_buat_gambar_uji.py`, `uji_app/` | Gambar untuk uji aplikasi |
| `requirements.txt` | Library untuk deploy (ramping) |
| `requirements-dev.txt` | Library lengkap untuk komputer sendiri |
| `packages.txt` | Paket sistem untuk Streamlit Cloud |

## Menjalankan di komputer sendiri

```bash
conda create -n capstone4 python=3.12
conda activate capstone4
pip install -r requirements-dev.txt
streamlit run app.py
```

Lalu buka `http://localhost:8501`.
