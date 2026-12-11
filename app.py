"""Prototype prediksi risiko dropout mahasiswa Jaya Jaya Institut.

Cara menjalankan:
    streamlit run app.py
"""
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"
DATA_PATH = BASE_DIR / "data" / "data.csv"

# batas tingkat risiko (sama dengan di notebook)
LOW_RISK = 0.3
HIGH_RISK = 0.5

# hasil evaluasi model di data test (dari notebook.ipynb)
MODEL_RESULTS = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest", "Decision Tree"],
    "Accuracy": [0.879, 0.884, 0.858],
    "Precision": [0.802, 0.829, 0.763],
    "Recall": [0.827, 0.803, 0.806],
    "F1-Score": [0.815, 0.816, 0.784],
}).set_index("Model")

COLOR_HIGH = "#b23a3a"
COLOR_MEDIUM = "#d08c2b"
COLOR_LOW = "#3f7d5a"
COLOR_GOOD = "#4a7aa8"
RISK_COLORS = {"Tinggi": COLOR_HIGH, "Sedang": COLOR_MEDIUM,
               "Rendah": COLOR_LOW}
RISK_NOTES = {
    "Tinggi": "Perlu segera dihubungi dan diberi bimbingan.",
    "Sedang": "Perlu dipantau di semester berikutnya.",
    "Rendah": "Belum ada tanda-tanda akan dropout.",
}

COURSE_LABELS = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}
APP_MODE_LABELS = {
    1: "1st phase - general contingent",
    2: "Ordinance No. 612/93",
    5: "1st phase - special contingent (Azores)",
    7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99",
    15: "International student (bachelor)",
    16: "1st phase - special contingent (Madeira)",
    17: "2nd phase - general contingent",
    18: "3rd phase - general contingent",
    26: "Ordinance No. 533-A/99 (b2)",
    27: "Ordinance No. 533-A/99 (b3)",
    39: "Over 23 years old",
    42: "Transfer",
    43: "Change of course",
    44: "Technological specialization diploma holders",
    51: "Change of institution/course",
    53: "Short cycle diploma holders",
    57: "Change of institution/course (International)",
}
MARITAL_LABELS = {1: "Lajang", 2: "Menikah", 3: "Duda/janda",
                  4: "Cerai", 5: "Tinggal bersama", 6: "Pisah"}

FEATURE_LABELS = {
    "Course": "Program studi",
    "Application_mode": "Jalur pendaftaran",
    "Marital_status": "Status pernikahan",
    "Daytime_evening_attendance": "Waktu kuliah",
    "Gender": "Gender",
    "Age_at_enrollment": "Usia saat mendaftar",
    "Admission_grade": "Nilai masuk",
    "Displaced": "Tinggal jauh dari rumah",
    "Scholarship_holder": "Penerima beasiswa",
    "Debtor": "Punya utang",
    "Tuition_fees_up_to_date": "Pembayaran UKT",
    "Curricular_units_1st_sem_enrolled": "Mata kuliah diambil smt 1",
    "Curricular_units_1st_sem_approved": "Mata kuliah lulus smt 1",
    "Curricular_units_1st_sem_grade": "Rata-rata nilai smt 1",
    "Curricular_units_2nd_sem_enrolled": "Mata kuliah diambil smt 2",
    "Curricular_units_2nd_sem_approved": "Mata kuliah lulus smt 2",
    "Curricular_units_2nd_sem_grade": "Rata-rata nilai smt 2",
}
FEATURES = list(FEATURE_LABELS)
CATEGORICAL_FEATURES = ["Course", "Application_mode", "Marital_status"]
YES_NO_COLUMNS = ["Tuition_fees_up_to_date", "Debtor", "Scholarship_holder"]
RESULT_COLUMNS = {
    "No": "No",
    "Dropout_probability": "Kemungkinan dropout",
    "Risk_level": "Tingkat risiko",
    "Course_name": "Program studi",
    "Age_at_enrollment": "Usia",
    "Tuition_fees_up_to_date": "UKT lancar",
    "Debtor": "Punya utang",
    "Scholarship_holder": "Beasiswa",
    "Curricular_units_1st_sem_approved": "Lulus smt 1",
    "Curricular_units_2nd_sem_approved": "Lulus smt 2",
}
CUSTOM_CSS = """
<style>
.block-container {padding-top: 2.5rem; max-width: 1150px;}
h1 {font-size: 1.8rem !important; font-weight: 600 !important;}
.section-label {font-size: 0.78rem; font-weight: 600; letter-spacing: .06em;
                text-transform: uppercase; color: #52606d;
                margin: 0 0 .4rem 0;}
.result-panel {border-left: 6px solid; background: #f3f5f8;
               padding: 1rem 1.25rem; border-radius: 4px;}
.result-panel .label {font-size: .85rem; color: #52606d; margin: 0;}
.result-panel .level {font-size: 1.9rem; font-weight: 600; margin: 0;}
.result-panel .note {margin: .2rem 0 0 0; color: #323f4b;}
.scale {position: relative; height: 12px; border-radius: 6px;
        margin: 1.6rem 0 .3rem 0;
        background: linear-gradient(to right, #cfe3d6 0 30%,
                    #f1dfc0 30% 50%, #efcfcf 50% 100%);}
.scale .marker {position: absolute; top: -6px; width: 3px; height: 24px;
                background: #1f2933; border-radius: 2px;}
.scale-ticks {position: relative; height: 1rem; font-size: .75rem;
              color: #7b8794;}
.scale-ticks span {position: absolute; transform: translateX(-50%);}
.scale-ticks span:first-child {transform: none;}
.scale-ticks span:last-child {transform: translateX(-100%);}
.legend-row {display: flex; align-items: center; gap: .5rem;
             font-size: .9rem; margin: .25rem 0;}
.legend-box {width: 12px; height: 12px; border-radius: 2px;}
.muted {color: #7b8794; font-size: .85rem;}
</style>
"""


@st.cache_resource
def load_model():
    """Memuat model yang sudah disimpan dari notebook."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    """Membaca dataset mahasiswa."""
    return pd.read_csv(DATA_PATH, sep=";")


@st.cache_data
def get_average_student(_model):
    """Menghitung rata-rata data mahasiswa setelah preprocessing."""
    preprocessor = _model.named_steps["preprocessor"]
    transformed = preprocessor.transform(load_data()[FEATURES])
    return np.asarray(transformed.mean(axis=0)).ravel()


def format_percent(value):
    """Menulis angka sebagai persen dengan koma desimal, misal 13,4%."""
    return f"{value:.1%}".replace(".", ",")


def get_risk_level(probability):
    """Mengubah kemungkinan dropout menjadi tingkat risiko."""
    if probability >= HIGH_RISK:
        return "Tinggi"
    if probability >= LOW_RISK:
        return "Sedang"
    return "Rendah"


def get_factor_effects(model, row):
    """Menghitung seberapa besar tiap faktor menaikkan/menurunkan risiko.

    Caranya: koefisien model x (data mahasiswa - rata-rata mahasiswa).
    """
    preprocessor = model.named_steps["preprocessor"]
    coefficients = model.named_steps["model"].coef_[0]
    transformed = np.asarray(preprocessor.transform(row[FEATURES])).ravel()
    effects = coefficients * (transformed - get_average_student(model))

    grouped = {}
    for name, value in zip(preprocessor.get_feature_names_out(), effects):
        raw_name = name.split("__", 1)[1]
        feature = next((f for f in CATEGORICAL_FEATURES
                        if raw_name.startswith(f + "_")), raw_name)
        grouped[feature] = grouped.get(feature, 0.0) + value
    return pd.Series(grouped).sort_values()


def section_label(text):
    """Menampilkan judul kecil untuk tiap bagian."""
    st.markdown(f'<p class="section-label">{text}</p>',
                unsafe_allow_html=True)


def show_result_panel(probability, level):
    """Menampilkan tingkat risiko dan posisi kemungkinan dropout."""
    st.markdown(
        f'<div class="result-panel" '
        f'style="border-color:{RISK_COLORS[level]}">'
        '<p class="label">Tingkat risiko dropout</p>'
        f'<p class="level" style="color:{RISK_COLORS[level]}">{level}</p>'
        f'<p class="note">Kemungkinan dropout {format_percent(probability)}. '
        f"{RISK_NOTES[level]}</p></div>"
        f'<div class="scale"><div class="marker" '
        f'style="left:calc({probability * 100:.1f}% - 1px)"></div></div>'
        '<div class="scale-ticks"><span style="left:0">0%</span>'
        f'<span style="left:{LOW_RISK:.0%}">{LOW_RISK:.0%}</span>'
        f'<span style="left:{HIGH_RISK:.0%}">{HIGH_RISK:.0%}</span>'
        '<span style="left:100%">100%</span></div>',
        unsafe_allow_html=True)


def build_factor_chart(effects):
    """Membuat grafik faktor yang menaikkan dan menurunkan risiko."""
    top = pd.concat([effects.head(4), effects.tail(4)])
    top = top[~top.index.duplicated()]
    top = top[top.abs() > 0.05]
    figure = go.Figure(go.Bar(
        x=top.values,
        y=[FEATURE_LABELS.get(name, name) for name in top.index],
        orientation="h",
        marker_color=[COLOR_HIGH if value > 0 else COLOR_GOOD
                      for value in top.values],
        hovertemplate="%{y}: %{x:.2f}<extra></extra>",
    ))
    figure.add_vline(x=0, line_color="#9aa5b1", line_width=1)
    figure.update_layout(
        height=300, plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 10, "t": 10, "b": 30},
        xaxis={"title": "menurunkan risiko  ←  →  menaikkan risiko",
               "showgrid": False, "zeroline": False},
        yaxis={"showgrid": False},
        font={"size": 13})
    return figure


def get_suggestions(student):
    """Membuat saran tindak lanjut berdasarkan data mahasiswa."""
    suggestions = []
    if student["Tuition_fees_up_to_date"] == 0 or student["Debtor"] == 1:
        suggestions.append(
            "**Biaya kuliah.** Ajak mahasiswa diskusi soal cicilan atau "
            "keringanan UKT, dan kasih info beasiswa.")
    for semester, label in [("1st", "1"), ("2nd", "2")]:
        enrolled = student[f"Curricular_units_{semester}_sem_enrolled"]
        approved = student[f"Curricular_units_{semester}_sem_approved"]
        if enrolled > 0 and approved / enrolled < 0.5:
            suggestions.append(
                f"**Nilai semester {label}.** Cuma {int(approved)} dari "
                f"{int(enrolled)} mata kuliah yang lulus. Sebaiknya dapat "
                "bimbingan dari dosen wali atau tutor.")
    if student["Daytime_evening_attendance"] == 0:
        suggestions.append(
            "**Kuliah malam.** Mahasiswa ini mungkin kuliah sambil kerja. "
            "Bisa ditawarkan jadwal yang lebih fleksibel atau materi online.")
    if student["Age_at_enrollment"] >= 25:
        suggestions.append(
            "**Usia 25 tahun ke atas.** Mahasiswa di usia ini lebih banyak "
            "yang dropout. Ajak ngobrol soal cara membagi waktu antara "
            "kuliah, kerja, dan keluarga.")
    if not suggestions:
        suggestions.append(
            "Tidak ada masalah yang menonjol. Tetap pantau nilai dan "
            "pembayaran setiap akhir semester.")
    return suggestions


def render_sidebar():
    """Menampilkan menu di sidebar."""
    with st.sidebar:
        st.markdown("### Jaya Jaya Institut")
        st.caption("Deteksi dini mahasiswa yang berisiko dropout")
        page = st.radio(
            "Menu",
            ["Prediksi satu mahasiswa", "Prediksi banyak mahasiswa",
             "Tentang model"],
            label_visibility="collapsed")
        st.divider()
        section_label("Tingkat risiko")
        legend = [("Tinggi", f"≥ {HIGH_RISK:.0%}"),
                  ("Sedang", f"{LOW_RISK:.0%} – {HIGH_RISK:.0%}"),
                  ("Rendah", f"< {LOW_RISK:.0%}")]
        st.markdown("".join(
            f'<div class="legend-row"><span class="legend-box" '
            f'style="background:{RISK_COLORS[name]}"></span>'
            f"{name} <span class='muted'>({rule})</span></div>"
            for name, rule in legend), unsafe_allow_html=True)
    return page


def input_student_form():
    """Menampilkan form isian data mahasiswa."""
    courses = sorted(COURSE_LABELS, key=COURSE_LABELS.get)

    with st.form("student_form", border=False):
        col1, col2, col3 = st.columns(3, gap="large")
        with col1:
            section_label("Pendaftaran")
            course = st.selectbox("Program studi", courses,
                                  index=courses.index(9500),
                                  format_func=COURSE_LABELS.get)
            app_mode = st.selectbox("Jalur pendaftaran",
                                    list(APP_MODE_LABELS),
                                    format_func=APP_MODE_LABELS.get)
            attendance = st.radio("Waktu kuliah", [1, 0], horizontal=True,
                                  format_func={1: "Siang",
                                               0: "Malam"}.get)
            admission = st.number_input("Nilai masuk (0–200)", 95.0, 190.0,
                                        126.0, 0.5)
        with col2:
            section_label("Data diri dan biaya")
            gender = st.radio("Gender", [0, 1], horizontal=True,
                              format_func={0: "Perempuan",
                                           1: "Laki-laki"}.get)
            age = st.number_input("Usia saat mendaftar", 17, 70, 20)
            marital = st.selectbox("Status pernikahan",
                                   list(MARITAL_LABELS),
                                   format_func=MARITAL_LABELS.get)
            displaced = st.checkbox("Tinggal jauh dari rumah", value=True)
            scholarship = st.checkbox("Penerima beasiswa")
            debtor = st.checkbox("Punya utang ke kampus")
            tuition = st.checkbox("Pembayaran UKT lancar", value=True)
        with col3:
            section_label("Nilai semester 1")
            left, right = st.columns(2)
            enrolled_1 = left.number_input("MK diambil", 0, 26, 6,
                                           key="enrolled_1")
            approved_1 = right.number_input("MK lulus", 0, 26, 5,
                                            key="approved_1")
            grade_1 = st.number_input("Rata-rata nilai (0–20)", 0.0, 20.0,
                                      12.5, 0.1, key="grade_1")
            section_label("Nilai semester 2")
            left, right = st.columns(2)
            enrolled_2 = left.number_input("MK diambil", 0, 23, 6,
                                           key="enrolled_2")
            approved_2 = right.number_input("MK lulus", 0, 20, 5,
                                            key="approved_2")
            grade_2 = st.number_input("Rata-rata nilai (0–20)", 0.0, 20.0,
                                      12.5, 0.1, key="grade_2")
        submitted = st.form_submit_button("Prediksi", type="primary")

    if not submitted:
        return None
    if approved_1 > enrolled_1 or approved_2 > enrolled_2:
        st.error("Mata kuliah yang lulus tidak boleh lebih banyak dari "
                 "mata kuliah yang diambil.")
        return None
    return pd.DataFrame([{
        "Course": course,
        "Application_mode": app_mode,
        "Marital_status": marital,
        "Daytime_evening_attendance": attendance,
        "Gender": gender,
        "Age_at_enrollment": age,
        "Admission_grade": admission,
        "Displaced": int(displaced),
        "Scholarship_holder": int(scholarship),
        "Debtor": int(debtor),
        "Tuition_fees_up_to_date": int(tuition),
        "Curricular_units_1st_sem_enrolled": enrolled_1,
        "Curricular_units_1st_sem_approved": approved_1,
        "Curricular_units_1st_sem_grade": grade_1 if approved_1 else 0.0,
        "Curricular_units_2nd_sem_enrolled": enrolled_2,
        "Curricular_units_2nd_sem_approved": approved_2,
        "Curricular_units_2nd_sem_grade": grade_2 if approved_2 else 0.0,
    }])


def show_single_prediction(model):
    """Halaman prediksi untuk satu mahasiswa."""
    st.title("Prediksi risiko dropout")
    st.write("Isi data mahasiswa, lalu klik **Prediksi**. MK = mata "
             "kuliah.")
    row = input_student_form()
    if row is None:
        return

    probability = float(model.predict_proba(row[FEATURES])[0, 1])
    level = get_risk_level(probability)
    effects = get_factor_effects(model, row)

    st.divider()
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        section_label("Hasil")
        show_result_panel(probability, level)
        st.write("")
        section_label("Saran tindak lanjut")
        st.markdown("\n".join(f"- {s}" for s in get_suggestions(
            row.iloc[0])))
    with right:
        section_label("Faktor yang paling berpengaruh")
        st.plotly_chart(build_factor_chart(effects), width="stretch",
                        config={"displayModeBar": False})
        st.markdown(
            '<p class="muted">Dibandingkan dengan rata-rata mahasiswa. '
            "Merah menaikkan risiko, biru menurunkan risiko.</p>",
            unsafe_allow_html=True)


def read_uploaded_csv(uploaded_file):
    """Membaca file CSV yang dipisah ';' atau ','."""
    text = uploaded_file.getvalue().decode("utf-8-sig")
    header = text.splitlines()[0]
    separator = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=separator)


def show_batch_prediction(model):
    """Halaman prediksi untuk banyak mahasiswa sekaligus."""
    st.title("Prediksi banyak mahasiswa")
    st.write("Upload file CSV dengan kolom yang sama seperti dataset "
             "*students' performance*. Kolom `Status` tidak perlu ada.")
    example = load_data().drop(columns="Status").sample(20, random_state=7)
    st.download_button("Download contoh file CSV",
                       example.to_csv(index=False, sep=";"),
                       "contoh_mahasiswa.csv", "text/csv")

    uploaded_file = st.file_uploader("Upload file CSV", type="csv")
    if uploaded_file is None:
        return
    data = read_uploaded_csv(uploaded_file)
    missing = [name for name in FEATURES if name not in data.columns]
    if missing:
        st.error("Kolom ini tidak ada di file: " + ", ".join(missing))
        return

    probabilities = model.predict_proba(data[FEATURES])[:, 1]
    result = data.copy()
    result.insert(0, "No", np.arange(1, len(result) + 1))
    result.insert(1, "Dropout_probability", probabilities.round(4))
    result.insert(2, "Risk_level", [get_risk_level(p)
                                    for p in probabilities])
    result.insert(3, "Course_name", result["Course"].map(COURSE_LABELS))

    counts = result["Risk_level"].value_counts()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah mahasiswa", len(result))
    col2.metric("Risiko tinggi", int(counts.get("Tinggi", 0)))
    col3.metric("Risiko sedang", int(counts.get("Sedang", 0)))
    col4.metric("Risiko rendah", int(counts.get("Rendah", 0)))

    table = result.sort_values("Dropout_probability", ascending=False)
    table = table[list(RESULT_COLUMNS)]
    for name in YES_NO_COLUMNS:
        table[name] = table[name].map({0: "Tidak", 1: "Ya"})
    column_config = dict(RESULT_COLUMNS)
    column_config["Dropout_probability"] = st.column_config.ProgressColumn(
        "Kemungkinan dropout", format="%.2f", min_value=0, max_value=1)
    st.dataframe(table, width="stretch", hide_index=True,
                 column_config=column_config)
    st.download_button("Download hasil prediksi",
                       result.to_csv(index=False),
                       "hasil_prediksi_dropout.csv", "text/csv",
                       type="primary")


def show_model_info():
    """Halaman penjelasan singkat tentang model."""
    best = MODEL_RESULTS.loc["Logistic Regression"]
    st.title("Tentang model")
    st.write("Model yang dipakai adalah **Logistic Regression**. Model ini "
             "dilatih dengan 4.424 data mahasiswa dan memakai 17 kolom: "
             "data pendaftaran, data diri, biaya kuliah, dan nilai "
             "semester 1–2.")
    columns = st.columns(4)
    for column, name in zip(columns, MODEL_RESULTS.columns):
        column.metric(name, format_percent(best[name]))
    st.caption("Hasil di data test (20% data yang tidak dipakai saat "
               "melatih model).")

    section_label("Perbandingan model")
    comparison = MODEL_RESULTS.map(lambda v: f"{v:.3f}".replace(".", ","))
    st.dataframe(comparison, width="stretch")
    st.markdown(
        "- **Recall**: dari semua mahasiswa yang benar-benar dropout, "
        "berapa persen yang berhasil ditebak model.\n"
        "- **Precision**: dari mahasiswa yang ditebak dropout, berapa "
        "persen yang memang dropout.\n"
        "- F1-Score Logistic Regression hampir sama dengan Random Forest, "
        "tapi recall-nya lebih tinggi. Karena tujuannya menemukan "
        "sebanyak mungkin mahasiswa berisiko, saya pilih Logistic "
        "Regression.")


def main():
    """Menjalankan aplikasi Streamlit."""
    st.set_page_config(page_title="Prediksi Dropout - Jaya Jaya Institut",
                       layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    model = load_model()
    page = render_sidebar()
    if page == "Prediksi satu mahasiswa":
        show_single_prediction(model)
    elif page == "Prediksi banyak mahasiswa":
        show_batch_prediction(model)
    else:
        show_model_info()


main()
