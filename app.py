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

COLOR_HIGH = "#c0392b"
COLOR_MEDIUM = "#e69f00"
COLOR_LOW = "#2e8b57"
COLOR_GOOD = "#2e86ab"
RISK_COLORS = {"Tinggi": COLOR_HIGH, "Sedang": COLOR_MEDIUM,
               "Rendah": COLOR_LOW}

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
.block-container {padding-top: 2rem;}
.risk-card {border-radius: 12px; padding: 18px 22px; color: white;
            margin-bottom: 8px;}
.risk-card h2 {margin: 0; color: white; font-size: 1.9rem;}
.risk-card p {margin: 4px 0 0 0; font-size: 0.95rem;}
.small-note {color: #6b7280; font-size: 0.85rem;}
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


def build_gauge(probability):
    """Membuat grafik meteran kemungkinan dropout."""
    figure = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 40}},
        gauge={
            "axis": {"range": [0, 100], "ticksuffix": "%"},
            "bar": {"color": "#1f2937", "thickness": 0.25},
            "steps": [
                {"range": [0, LOW_RISK * 100], "color": "#d1fae5"},
                {"range": [LOW_RISK * 100, HIGH_RISK * 100],
                 "color": "#fde68a"},
                {"range": [HIGH_RISK * 100, 100], "color": "#fecaca"},
            ],
        },
    ))
    figure.update_layout(height=240, margin={"l": 45, "r": 45, "t": 20,
                                             "b": 10})
    return figure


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
    ))
    figure.add_vline(x=0, line_color="#888888", line_width=1)
    figure.update_layout(
        height=320, plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 10, "t": 10, "b": 30},
        xaxis_title="← menurunkan risiko | menaikkan risiko →")
    return figure


def get_suggestions(student):
    """Membuat saran tindak lanjut berdasarkan data mahasiswa."""
    suggestions = []
    if student["Tuition_fees_up_to_date"] == 0 or student["Debtor"] == 1:
        suggestions.append(
            "💰 **Biaya kuliah**: ajak mahasiswa diskusi soal cicilan atau "
            "keringanan UKT, dan kasih info beasiswa.")
    for semester, label in [("1st", "1"), ("2nd", "2")]:
        enrolled = student[f"Curricular_units_{semester}_sem_enrolled"]
        approved = student[f"Curricular_units_{semester}_sem_approved"]
        if enrolled > 0 and approved / enrolled < 0.5:
            suggestions.append(
                f"📚 **Nilai semester {label}**: cuma {int(approved)} dari "
                f"{int(enrolled)} mata kuliah yang lulus. Sebaiknya dapat "
                "bimbingan dari dosen wali atau tutor.")
    if student["Daytime_evening_attendance"] == 0:
        suggestions.append(
            "🌙 **Kuliah malam**: mahasiswa ini mungkin kuliah sambil kerja. "
            "Bisa ditawarkan jadwal yang lebih fleksibel atau materi online.")
    if student["Age_at_enrollment"] >= 25:
        suggestions.append(
            "🕒 **Usia 25 tahun ke atas**: mahasiswa di usia ini lebih "
            "banyak yang dropout. Ajak ngobrol soal cara membagi waktu "
            "antara kuliah, kerja, dan keluarga.")
    if not suggestions:
        suggestions.append(
            "✅ Tidak ada masalah yang menonjol. Tetap pantau nilai dan "
            "pembayaran setiap akhir semester.")
    return suggestions


def render_sidebar():
    """Menampilkan menu di sidebar."""
    with st.sidebar:
        st.markdown("## 🎓 Jaya Jaya Institut")
        st.caption("Prediksi mahasiswa yang berisiko dropout")
        page = st.radio(
            "Menu",
            ["Prediksi Satu Mahasiswa", "Prediksi Banyak Mahasiswa (CSV)",
             "Tentang Model"],
            label_visibility="collapsed")
        st.divider()
        st.markdown("**Tingkat risiko**")
        st.markdown(f"🔴 Tinggi: ≥ {HIGH_RISK:.0%}  \n"
                    f"🟠 Sedang: {LOW_RISK:.0%} – {HIGH_RISK:.0%}  \n"
                    f"🟢 Rendah: < {LOW_RISK:.0%}")
    return page


def input_student_form():
    """Menampilkan form isian data mahasiswa."""
    courses = sorted(COURSE_LABELS, key=COURSE_LABELS.get)

    with st.form("student_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("📝 Pendaftaran")
            course = st.selectbox("Program studi", courses,
                                  index=courses.index(9500),
                                  format_func=COURSE_LABELS.get)
            app_mode = st.selectbox("Jalur pendaftaran",
                                    list(APP_MODE_LABELS),
                                    format_func=APP_MODE_LABELS.get)
            attendance = st.radio("Waktu kuliah", [1, 0], horizontal=True,
                                  format_func={1: "Siang",
                                               0: "Malam"}.get)
            admission = st.slider("Nilai masuk (0–200)", 95.0, 190.0,
                                  126.0, 0.5)
        with col2:
            st.subheader("👤 Data diri & biaya")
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
            st.subheader("📚 Nilai")
            st.markdown("**Semester 1**")
            left, right = st.columns(2)
            enrolled_1 = left.number_input("Mata kuliah diambil", 0, 26, 6,
                                           key="enrolled_1")
            approved_1 = right.number_input("Mata kuliah lulus", 0, 26, 5,
                                            key="approved_1")
            grade_1 = st.slider("Rata-rata nilai smt 1 (0–20)", 0.0, 20.0,
                                12.5, 0.1)
            st.markdown("**Semester 2**")
            left, right = st.columns(2)
            enrolled_2 = left.number_input("Mata kuliah diambil", 0, 23, 6,
                                           key="enrolled_2")
            approved_2 = right.number_input("Mata kuliah lulus", 0, 20, 5,
                                            key="approved_2")
            grade_2 = st.slider("Rata-rata nilai smt 2 (0–20)", 0.0, 20.0,
                                12.5, 0.1)
        submitted = st.form_submit_button("🔍 Prediksi", type="primary",
                                          width="stretch")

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
    st.title("Prediksi Risiko Dropout Mahasiswa")
    st.write("Isi data mahasiswa di bawah ini, lalu klik **Prediksi**.")
    row = input_student_form()
    if row is None:
        return

    probability = float(model.predict_proba(row[FEATURES])[0, 1])
    level = get_risk_level(probability)
    effects = get_factor_effects(model, row)

    st.divider()
    left, right = st.columns([1, 1.3])
    with left:
        st.markdown(
            f'<div class="risk-card" style="background:{RISK_COLORS[level]}">'
            f"<p>Tingkat risiko</p><h2>{level}</h2>"
            f"<p>Kemungkinan mahasiswa ini dropout: {probability:.1%}</p>"
            "</div>",
            unsafe_allow_html=True)
        st.plotly_chart(build_gauge(probability), width="stretch")
    with right:
        st.markdown("**Faktor yang paling berpengaruh**")
        st.plotly_chart(build_factor_chart(effects), width="stretch")
        st.markdown(
            '<span class="small-note">Dibandingkan dengan rata-rata '
            "mahasiswa. Merah = menaikkan risiko, biru = menurunkan "
            "risiko.</span>", unsafe_allow_html=True)

    st.subheader("Saran tindak lanjut")
    for suggestion in get_suggestions(row.iloc[0]):
        st.markdown(f"- {suggestion}")


def read_uploaded_csv(uploaded_file):
    """Membaca file CSV yang dipisah ';' atau ','."""
    text = uploaded_file.getvalue().decode("utf-8-sig")
    header = text.splitlines()[0]
    separator = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=separator)


def show_batch_prediction(model):
    """Halaman prediksi untuk banyak mahasiswa sekaligus."""
    st.title("Prediksi Banyak Mahasiswa Sekaligus")
    st.write("Upload file CSV dengan format kolom yang sama seperti "
             "dataset *students' performance*. Kolom `Status` tidak perlu "
             "ada. Kalau bingung formatnya, download contoh file di bawah.")
    example = load_data().drop(columns="Status").sample(20, random_state=7)
    st.download_button("⬇️ Download contoh file (20 mahasiswa)",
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
    col2.metric("🔴 Risiko tinggi", int(counts.get("Tinggi", 0)))
    col3.metric("🟠 Risiko sedang", int(counts.get("Sedang", 0)))
    col4.metric("🟢 Risiko rendah", int(counts.get("Rendah", 0)))

    table = result.sort_values("Dropout_probability", ascending=False)
    table = table[list(RESULT_COLUMNS)]
    for name in YES_NO_COLUMNS:
        table[name] = table[name].map({0: "Tidak", 1: "Ya"})
    column_config = dict(RESULT_COLUMNS)
    column_config["Dropout_probability"] = st.column_config.ProgressColumn(
        "Kemungkinan dropout", format="%.2f", min_value=0, max_value=1)
    st.dataframe(table, width="stretch", hide_index=True,
                 column_config=column_config)
    st.download_button("⬇️ Download hasil prediksi",
                       result.to_csv(index=False),
                       "hasil_prediksi_dropout.csv", "text/csv",
                       type="primary")


def show_model_info():
    """Halaman penjelasan singkat tentang model."""
    best = MODEL_RESULTS.loc["Logistic Regression"]
    st.title("Tentang Model")
    st.write("Model yang dipakai adalah **Logistic Regression**. Model ini "
             "dilatih dengan 4.424 data mahasiswa dan memakai 17 kolom: "
             "data pendaftaran, data diri, biaya kuliah, dan nilai "
             "semester 1–2.")
    columns = st.columns(4)
    for column, name in zip(columns, MODEL_RESULTS.columns):
        column.metric(name, f"{best[name]:.1%}")
    st.caption("Hasil di data test (20% data yang tidak dipakai saat "
               "melatih model).")

    st.subheader("Perbandingan model")
    st.dataframe(MODEL_RESULTS, width="stretch")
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
                       page_icon="🎓", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    model = load_model()
    page = render_sidebar()
    if page == "Prediksi Satu Mahasiswa":
        show_single_prediction(model)
    elif page == "Prediksi Banyak Mahasiswa (CSV)":
        show_batch_prediction(model)
    else:
        show_model_info()


main()
