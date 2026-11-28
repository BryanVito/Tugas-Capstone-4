
import os
import shutil

FOLDER = "data_siap"
ZIP_NAME = "data_siap"   

if not os.path.isdir(FOLDER):
    print("Folder data_siap tidak ketemu. Jalankan 02_pipeline_data.py dulu.")
    raise SystemExit(1)


shutil.make_archive(ZIP_NAME, "zip", root_dir=FOLDER)

size_mb = os.path.getsize(ZIP_NAME + ".zip") / (1024 * 1024)
print(f"Selesai: {ZIP_NAME}.zip ({size_mb:.1f} MB)")
print("Langkah berikutnya: upload file ini ke Google Drive, di folder MyDrive/capstone4/")
