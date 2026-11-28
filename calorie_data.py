
CALORIE_TABLE = {
    "Ayam Goreng -260 kal per 100 gr-": {"name": "Ayam Goreng", "calories": 260, "unit": "per 100 gr"},
    "Capcay -67 kal per 100gr-": {"name": "Capcay", "calories": 67, "unit": "per 100 gr"},
    "Nasi -129 kal per 100gr-": {"name": "Nasi", "calories": 129, "unit": "per 100 gr"},
    "Sayur bayam -36 kal per 100gr-": {"name": "Sayur Bayam", "calories": 36, "unit": "per 100 gr"},
    "Sayur kangkung -98 kal per 100gr-": {"name": "Sayur Kangkung", "calories": 98, "unit": "per 100 gr"},
    "Sayur sop -22 kal per 100gr-": {"name": "Sayur Sop", "calories": 22, "unit": "per 100 gr"},
    "Tahu -80 kal per 100 gr-": {"name": "Tahu", "calories": 80, "unit": "per 100 gr"},
    "Telur Dadar -93 kal per 100gr-": {"name": "Telur Dadar", "calories": 93, "unit": "per 100 gr"},
    "Telur Mata Sapi -110kal1butir-": {"name": "Telur Mata Sapi", "calories": 110, "unit": "per 1 butir"},
    "Telur Rebus -78kal 1butir-": {"name": "Telur Rebus", "calories": 78, "unit": "per 1 butir"},
    "Tempe -225 kal per 100 gr-": {"name": "Tempe", "calories": 225, "unit": "per 100 gr"},
    "Tumis buncis -65 kal per 100gr-": {"name": "Tumis Buncis", "calories": 65, "unit": "per 100 gr"},
}



def get_short_name(class_name):
    """Ambil nama pendek untuk ditampilkan. Kalau tidak ada di tabel, pakai nama aslinya."""
    if class_name in CALORIE_TABLE:
        return CALORIE_TABLE[class_name]["name"]
    return class_name


def calculate_calories(counts):
    """
    counts = dictionary jumlah makanan yang terdeteksi, contoh:
        {"Ayam Goreng -260 kal per 100 gr-": 2, "Capcay -67 kal per 100gr-": 1}
    Hasil: (rows, total_calories, ignored)
        rows = daftar baris untuk ditampilkan di tabel
        total_calories = jumlah semua kalori
        ignored = kelas yang tidak punya data kalori (tidak dihitung)
    """
    rows = []
    ignored = []
    total_calories = 0

    for class_name, amount in counts.items():
        if class_name not in CALORIE_TABLE:
            ignored.append(class_name)
            continue

        calories_each = CALORIE_TABLE[class_name]["calories"]
        calories_sum = calories_each * amount 

        rows.append({
            "food": CALORIE_TABLE[class_name]["name"],
            "amount": amount,
            "calories_each": calories_each,
            "unit": CALORIE_TABLE[class_name]["unit"],
            "calories_sum": calories_sum,
        })
        total_calories = total_calories + calories_sum

    return rows, total_calories, ignored


if __name__ == "__main__":
    example = {
        "Ayam Goreng -260 kal per 100 gr-": 2,
        "Capcay -67 kal per 100gr-": 1,
    }
    rows, total, ignored = calculate_calories(example)
    for row in rows:
        print(row)
    print("Total kalori:", total)
    print("Harusnya 587 ->", "BENAR" if total == 587 else "SALAH")

    # Tes kelas yang tidak punya kalori
    rows, total, ignored = calculate_calories({"food-z7P4": 1, "Nasi -129 kal per 100gr-": 1})
    print("Total (Nasi saja, food-z7P4 dilewati):", total, "| dilewati:", ignored)
