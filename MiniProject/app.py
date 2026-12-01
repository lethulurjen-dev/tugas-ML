import json
import os

import joblib
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Prediksi Risiko Progresi HIV", page_icon="🩺", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE, "model_hiv.pkl"))
    fitur = joblib.load(os.path.join(BASE, "fitur_hiv.pkl"))
    metrik = {}
    path_metrik = os.path.join(BASE, "metrik_hiv.json")
    if os.path.exists(path_metrik):
        with open(path_metrik) as f:
            metrik = json.load(f)
    return model, fitur, metrik


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Harus IDENTIK dengan fungsi di notebook (hindari train-serve skew)."""
    d = d.copy()
    d["age_group"] = pd.cut(d["age"], bins=[0, 30, 45, 200], labels=[0, 1, 2]).astype(int)
    d["cd4_cd8_ratio"] = d["cd40"] / d["cd80"].clip(lower=1)
    return d


model, fitur, metrik = load_artifacts()

YA_TIDAK = {"Tidak": 0, "Ya": 1}

# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("Tentang Model")
    if metrik:
        st.write(f"**Algoritma:** {metrik.get('model', '-')}")
        for k, label in [("recall", "Recall"), ("precision", "Precision"),
                         ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("akurasi", "Akurasi")]:
            if k in metrik:
                st.write(f"{label}: **{metrik[k]:.3f}**")
        st.caption("Metrik dihitung pada data uji (20% data).")
    st.markdown("---")
    ambang = st.slider(
        "Ambang 'Risiko Tinggi'", 0.10, 0.90, 0.50, 0.05,
        help="Turunkan ambang untuk menangkap lebih banyak kasus berisiko "
             "(recall naik, tetapi alarm palsu juga naik).")
    st.markdown("---")
    st.caption("Dataset: AIDS Clinical Trials Group Study 175 (UCI ML Repository, id 890).")

# ---------------------------------------------------------------- Header
st.title("🩺 Prediksi Risiko Progresi HIV")
st.write(
    "Aplikasi ini memperkirakan **risiko progresi penyakit pada pasien yang sudah terdiagnosis HIV** "
    "(penurunan CD4 ≥ 50%, diagnosis AIDS, atau kematian) berdasarkan data klinis awal. "
    "Aplikasi ini **bukan alat untuk mendiagnosis apakah seseorang terinfeksi HIV**."
)
st.warning(
    "Proyek edukasi/praktikum machine learning. Hasil BUKAN diagnosis dan tidak boleh dipakai "
    "untuk keputusan medis. Konsultasikan dengan tenaga kesehatan."
)

# ---------------------------------------------------------------- Form
st.subheader("Data Pasien")
with st.form("form_pasien"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Umur (tahun)", 12, 90, 35)
        wtkg = st.number_input("Berat badan (kg)", 30.0, 170.0, 75.0, step=0.5)
        karnof = st.selectbox("Skor Karnofsky (kondisi fungsional)", [100, 90, 80, 70],
                              help="100 = normal tanpa keluhan; semakin rendah semakin terbatas aktivitasnya.")
        cd40 = st.number_input("CD4 awal (sel/mm³)", 0, 1500, 350)
        cd80 = st.number_input("CD8 awal (sel/mm³)", 1, 6000, 900)
        preanti = st.number_input("Lama terapi antiretroviral sebelumnya (hari)", 0, 3000, 0)
        trt = st.selectbox(
            "Terapi dalam studi",
            options=[0, 1, 2, 3],
            format_func=lambda v: {0: "ZDV saja", 1: "ZDV + ddI", 2: "ZDV + zalcitabine", 3: "ddI saja"}[v],
        )
    with c2:
        gender = st.selectbox("Jenis kelamin", [1, 0], format_func=lambda v: {1: "Laki-laki", 0: "Perempuan"}[v])
        race = st.selectbox("Ras", [0, 1], format_func=lambda v: {0: "Kulit putih", 1: "Non-kulit putih"}[v])
        hemo = st.radio("Hemofilia", list(YA_TIDAK), horizontal=True)
        homo = st.radio("Aktivitas homoseksual", list(YA_TIDAK), horizontal=True)
        drugs = st.radio("Riwayat penggunaan narkoba suntik", list(YA_TIDAK), horizontal=True)
        oprior = st.radio("Terapi non-ZDV sebelumnya (30 hari)", list(YA_TIDAK), horizontal=True)
        z30 = st.radio("ZDV dalam 30 hari terakhir", list(YA_TIDAK), horizontal=True)
        symptom = st.radio("Ada gejala (simtomatik)", list(YA_TIDAK), horizontal=True)
        str2 = st.radio("Pernah terapi antiretroviral", list(YA_TIDAK), horizontal=True)
    kirim = st.form_submit_button("Prediksi Sekarang", use_container_width=True)

# ---------------------------------------------------------------- Prediksi
if kirim:
    baris = pd.DataFrame([{
        "trt": trt, "age": age, "wtkg": wtkg,
        "hemo": YA_TIDAK[hemo], "homo": YA_TIDAK[homo], "drugs": YA_TIDAK[drugs],
        "karnof": karnof, "oprior": YA_TIDAK[oprior], "z30": YA_TIDAK[z30],
        "preanti": preanti, "race": race, "gender": gender,
        "str2": YA_TIDAK[str2], "symptom": YA_TIDAK[symptom],
        "cd40": cd40, "cd80": cd80,
    }])
    X_input = add_features(baris)[fitur]  # urutan kolom sama persis dengan saat training
    prob = float(model.predict_proba(X_input)[0, 1])

    st.subheader("Hasil")
    if prob >= ambang:
        st.error(f"**Risiko TINGGI** progresi penyakit (probabilitas {prob:.1%})")
    else:
        st.success(f"**Risiko RENDAH** progresi penyakit (probabilitas {prob:.1%})")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(f"Ambang risiko tinggi saat ini: {ambang:.0%}. "
               "Probabilitas adalah estimasi model, bukan kepastian.")
    with st.expander("Lihat fitur yang dimasukkan ke model"):
        st.dataframe(X_input.T.rename(columns={0: "nilai"}))
