
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from calorie_data import CALORIE_TABLE
from detector import CONF_THRESHOLD, MODEL_PATH, analyze_image, load_model, pil_to_bgr


MODEL_NAME = "YOLO12n (transfer learning)"
TEST_MAP50 = 0.68  

st.set_page_config(page_title="Kalkulator Kalori Makanan", page_icon="🍽️", layout="centered")


@st.cache_resource
def get_model():
    """Buka model satu kali saja. cache_resource = hasilnya diingat, jadi tidak dibuka ulang tiap rerun."""
    return load_model(MODEL_PATH)


def read_uploaded_image(uploaded_file):
    """Ubah file upload menjadi gambar PIL berwarna RGB."""
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image)   
    return image.convert("RGB")             


def show_calorie_table(rows):
    """Tampilkan tabel kalori. rows = daftar dictionary dari calculate_calories()."""
    table = pd.DataFrame(rows)
    table = table.rename(columns={
        "food": "Makanan",
        "amount": "Jumlah",
        "calories_each": "Kalori per porsi",
        "unit": "Satuan (sesuai tabel soal)",
        "calories_sum": "Subtotal kalori",
    })
    st.dataframe(table, hide_index=True)


def show_detection_details(detections):
    """Tampilkan tiap tebakan model beserta tingkat keyakinannya."""
    table = pd.DataFrame(detections)[["short_name", "confidence"]]
    table["confidence"] = (table["confidence"] * 100).round(1)
    table.columns = ["Makanan", "Keyakinan model (%)"]
    st.dataframe(table, hide_index=True)


def show_result(result):
    """Tampilkan semua hasil: gambar berkotak, tabel kalori, dan total kalori."""
    st.subheader("Hasil deteksi")

    # Kasus: tidak ada makanan yang dikenali
    if result["message"] != "":
        st.info(result["message"])
        st.caption("Coba foto yang lebih terang dan jelas, atau turunkan ambang keyakinan di panel kiri.")
        if len(result["ignored"]) > 0:
            st.caption("Objek tanpa data kalori (tidak dihitung): " + ", ".join(result["ignored"]))
        return

    st.image(result["annotated_rgb"], caption="Hasil deteksi (kotak = makanan yang dikenali)", width="stretch")

    show_calorie_table(result["rows"])
    st.metric("Total kalori", str(result["total_calories"]) + " kal")

    if len(result["ignored"]) > 0:
        st.caption("Objek tanpa data kalori (tidak dihitung): " + ", ".join(result["ignored"]))

    with st.expander("Lihat detail tiap tebakan model"):
        show_detection_details(result["detections"])



st.title("🍽️ Kalkulator Kalori Makanan")
st.write(
    "Upload foto makanan, lalu model deteksi objek (YOLO) akan mencari makanan di foto "
    "dan menghitung perkiraan total kalorinya."
)


with st.sidebar:
    st.header("Pengaturan")
    conf = st.slider(
        "Ambang keyakinan (confidence)",
        min_value=0.05,
        max_value=0.95,
        value=CONF_THRESHOLD,
        step=0.05,
        help="Tebakan dengan keyakinan di bawah angka ini dibuang. "
             "Terlalu rendah = banyak kotak salah; terlalu tinggi = makanan banyak terlewat.",
    )
    st.caption("Setelah mengubah ambang, tekan tombol Deteksi Makanan lagi.")

    with st.expander("Makanan yang dikenali model"):
        for info in CALORIE_TABLE.values():
            st.write("- " + info["name"] + ": " + str(info["calories"]) + " kal (" + info["unit"] + ")")


uploaded_file = st.file_uploader("Pilih foto makanan (jpg, jpeg, atau png)", type=["jpg", "jpeg", "png"])

image = None
if uploaded_file is not None:
    try:
        image = read_uploaded_image(uploaded_file)
    except Exception:
        st.error("File ini tidak bisa dibaca sebagai gambar. Coba upload file jpg, jpeg, atau png yang lain.")
    if image is not None:
        st.image(image, caption="Foto yang kamu upload", width="stretch")


detect_clicked = st.button("Deteksi Makanan", type="primary")

if detect_clicked:
    if uploaded_file is None:
        st.warning("Kamu belum meng-upload foto. Upload foto makanan dulu, lalu tekan tombol Deteksi Makanan.")
    elif image is not None:
        try:
            model = get_model()
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()

        with st.spinner("Model sedang mencari makanan di fotomu..."):
            result = analyze_image(model, pil_to_bgr(image), conf)
        show_result(result)


with st.expander("Tentang model dan keterbatasannya"):
    st.write("- Model: " + MODEL_NAME + ", dilatih di dataset Calory dari Roboflow (13 kelas).")
    st.write("- Skor mAP50 di data test: " + str(TEST_MAP50) + ". Artinya model cukup baik tapi belum sempurna.")
    st.write("- Angka kalori diambil dari tabel di soal capstone. Setiap makanan yang terdeteksi dihitung 1 porsi.")
    st.write("- Dari hasil tes, Tempe sering terlewat dan Telur Rebus kadang terdeteksi berlebihan, "
             "jadi total kalori hanyalah perkiraan.")
    st.write("- Hasil terbaik: foto terang, makanan terlihat jelas, tidak tertutup.")
