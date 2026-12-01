"""
Praktikum 14 - Mini Project End-to-End (CRISP-DM)
Deployment: Prediksi Tumor Payudara (Breast Cancer Wisconsin) dengan Streamlit

Jalankan:  streamlit run app.py
Catatan : letakkan model_terbaik.pkl (hasil notebook) di folder yang sama.
          Jika file tidak ada, aplikasi akan melatih model otomatis
          dengan konfigurasi yang sama seperti di notebook.
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ------------------------------------------------------------------ #
# Konfigurasi halaman
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="Deteksi Tumor Payudara",
    page_icon="🎀",
    layout="wide",
)

FITUR = [
    "worst radius",
    "worst concave points",
    "mean texture",
    "mean smoothness",
    "area error",
]
MODEL_PATH = "model_terbaik.pkl"

# Palet warna
PINK = "#D6336C"
TEAL = "#0B7285"
SOFT_PINK = "#FFF0F6"
SOFT_TEAL = "#E3FAFC"
INK = "#212529"

# ------------------------------------------------------------------ #
# Styling (CSS)
# ------------------------------------------------------------------ #
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{ font-family: 'Poppins', sans-serif; }}

    .block-container {{ padding-top: 2rem; max-width: 1150px; }}

    /* Hero */
    .hero {{
        background: linear-gradient(135deg, {PINK} 0%, #9C36B5 55%, {TEAL} 100%);
        padding: 2.2rem 2.4rem;
        border-radius: 22px;
        color: white;
        box-shadow: 0 12px 30px rgba(214, 51, 108, 0.25);
        margin-bottom: 1.5rem;
    }}
    .hero h1 {{ color: white; font-size: 2.1rem; margin: 0 0 .3rem 0; font-weight: 700; }}
    .hero p  {{ color: rgba(255,255,255,.92); margin: 0; font-size: 1rem; }}
    .badge {{
        display: inline-block; background: rgba(255,255,255,.2);
        padding: .25rem .8rem; border-radius: 999px;
        font-size: .78rem; margin-bottom: .8rem; letter-spacing: .04em;
    }}

    /* Kartu metrik */
    div[data-testid="stMetric"] {{
        background: white;
        border: 1px solid #F1F3F5;
        border-left: 6px solid {PINK};
        padding: 1rem 1.2rem;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(0,0,0,.05);
    }}
    div[data-testid="stMetricLabel"] p {{ font-weight: 500; color: #6c757d; }}
    div[data-testid="stMetricValue"] {{ color: {INK}; font-weight: 700; }}

    /* Tabs */
    button[data-baseweb="tab"] {{ font-weight: 600; font-size: .98rem; }}
    button[data-baseweb="tab"][aria-selected="true"] {{ color: {PINK}; }}

    /* Tombol */
    .stButton > button {{
        background: linear-gradient(135deg, {PINK}, #E64980);
        color: white; border: 0; border-radius: 12px;
        padding: .7rem 1.4rem; font-weight: 600; width: 100%;
        box-shadow: 0 6px 16px rgba(214, 51, 108, .3);
        transition: transform .15s ease, box-shadow .15s ease;
    }}
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(214, 51, 108, .4);
        color: white;
    }}

    /* Kartu hasil */
    .result {{
        border-radius: 18px; padding: 1.6rem 1.8rem; margin-top: .5rem;
        border: 2px solid; animation: pop .35s ease;
    }}
    .result.ganas {{ background: {SOFT_PINK}; border-color: {PINK}; }}
    .result.jinak {{ background: {SOFT_TEAL}; border-color: {TEAL}; }}
    .result h2 {{ margin: 0 0 .2rem 0; font-size: 1.6rem; }}
    .result.ganas h2 {{ color: {PINK}; }}
    .result.jinak h2 {{ color: {TEAL}; }}
    .result p {{ margin: 0; color: #495057; }}
    @keyframes pop {{ from {{ opacity: 0; transform: scale(.97); }} to {{ opacity: 1; transform: scale(1); }} }}

    /* Bar probabilitas */
    .probwrap {{ background: #E9ECEF; border-radius: 999px; height: 16px; overflow: hidden; margin: .8rem 0 .3rem; }}
    .probbar  {{ height: 100%; border-radius: 999px; }}

    .disclaimer {{
        background: #FFF9DB; border-left: 5px solid #FAB005;
        padding: .8rem 1rem; border-radius: 10px; font-size: .88rem; color: #664d03;
    }}

    section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {SOFT_PINK}, white); }}
    footer {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ #
# Data & model
# ------------------------------------------------------------------ #
@st.cache_data
def load_data() -> pd.DataFrame:
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    df["target"] = 1 - df["target"]  # 1 = ganas, 0 = jinak (sama seperti notebook)
    return df


@st.cache_data
def split_data(df: pd.DataFrame):
    X, y = df[FITUR], df["target"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def latih_model(X_train, y_train, X_test, y_test):
    """Fallback: ulangi training seperti notebook bila file .pkl tidak ada."""
    configs = {
        "Random Forest": (
            RandomForestClassifier(random_state=42),
            {"n_estimators": [100, 300], "max_depth": [5, 10, None]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=42),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
        ),
        "SVM": (
            Pipeline([("scaler", StandardScaler()), ("svm", SVC(probability=True))]),
            {"svm__C": [1, 10], "svm__gamma": [0.01, 0.1]},
        ),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    terbaik, skor = None, -1
    for _, (model, params) in configs.items():
        s = RandomizedSearchCV(model, params, n_iter=4, cv=skf, scoring="f1", random_state=42)
        s.fit(X_train, y_train)
        f1 = f1_score(y_test, s.best_estimator_.predict(X_test))
        if f1 > skor:
            terbaik, skor = s.best_estimator_, f1
    return terbaik


@st.cache_resource(show_spinner="Menyiapkan model...")
def load_model():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH), True
    model = latih_model(X_train, y_train, X_test, y_test)
    joblib.dump(model, MODEL_PATH)
    return model, False


def nama_model(model) -> str:
    if isinstance(model, Pipeline):
        return "SVM (dengan StandardScaler)"
    return type(model).__name__.replace("Classifier", "")


df = load_data()
X_train, X_test, y_train, y_test = split_data(df)
model, dari_file = load_model()

# ------------------------------------------------------------------ #
# Sidebar
# ------------------------------------------------------------------ #
with st.sidebar:
    st.markdown("### 🎀 Tentang Aplikasi")
    st.write(
        "Prediksi apakah tumor payudara **jinak** atau **ganas** berdasarkan "
        "5 fitur hasil pemeriksaan sel (Breast Cancer Wisconsin Diagnostic)."
    )
    st.markdown("---")
    st.markdown("**Model terpilih**")
    st.info(nama_model(model))
    st.caption(
        "Model dimuat dari model_terbaik.pkl"
        if dari_file
        else "Model dilatih ulang otomatis (file .pkl tidak ditemukan)."
    )
    st.markdown("---")
    st.markdown("**Metodologi:** CRISP-DM")
    st.caption("Praktikum 14 · Mini Project End-to-End")

# ------------------------------------------------------------------ #
# Hero
# ------------------------------------------------------------------ #
st.markdown(
    """
    <div class="hero">
        <div class="badge">MACHINE LEARNING · STREAMLIT</div>
        <h1>🎀 Deteksi Dini Tumor Payudara</h1>
        <p>Masukkan hasil pengukuran sel, lalu model akan memperkirakan apakah
        tumor tergolong jinak atau ganas.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_prediksi, tab_eda, tab_eval, tab_info = st.tabs(
    ["🔮 Prediksi", "📊 Eksplorasi Data", "🏆 Performa Model", "ℹ️ Tentang Proyek"]
)

# ------------------------------------------------------------------ #
# TAB 1 - Prediksi
# ------------------------------------------------------------------ #
with tab_prediksi:
    kiri, kanan = st.columns([1.1, 1], gap="large")

    with kiri:
        st.subheader("Input Fitur")
        st.caption("Geser slider sesuai hasil pengukuran. Nilai awal = median data.")

        deskripsi = {
            "worst radius": "Radius terbesar sel (nilai terburuk)",
            "worst concave points": "Jumlah titik cekung pada kontur sel (terburuk)",
            "mean texture": "Rata-rata variasi tekstur (skala abu-abu)",
            "mean smoothness": "Rata-rata kehalusan kontur sel",
            "area error": "Galat (standard error) luas sel",
        }
        nilai = {}
        for f in FITUR:
            lo, hi = float(df[f].min()), float(df[f].max())
            med = float(df[f].median())
            step = 0.001 if hi < 1 else 0.1
            nilai[f] = st.slider(
                f.title(), lo, hi, med, step=step, help=deskripsi[f], key=f
            )
        prediksi = st.button("🔍 Prediksi Sekarang")

    with kanan:
        st.subheader("Hasil Prediksi")
        if prediksi:
            data = pd.DataFrame([nilai], columns=FITUR)
            kelas = int(model.predict(data)[0])
            p_ganas = float(model.predict_proba(data)[0][1])

            if kelas == 1:
                st.markdown(
                    f"""
                    <div class="result ganas">
                        <h2>⚠️ Terindikasi GANAS</h2>
                        <p>Model memprediksi tumor <b>ganas (malignant)</b>.</p>
                        <div class="probwrap"><div class="probbar"
                             style="width:{p_ganas*100:.0f}%; background:{PINK};"></div></div>
                        <p>Probabilitas ganas: <b>{p_ganas*100:.1f}%</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result jinak">
                        <h2>✅ Terindikasi JINAK</h2>
                        <p>Model memprediksi tumor <b>jinak (benign)</b>.</p>
                        <div class="probwrap"><div class="probbar"
                             style="width:{(1-p_ganas)*100:.0f}%; background:{TEAL};"></div></div>
                        <p>Probabilitas jinak: <b>{(1-p_ganas)*100:.1f}%</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            c1, c2 = st.columns(2)
            c1.metric("P(Ganas)", f"{p_ganas*100:.1f}%")
            c2.metric("P(Jinak)", f"{(1-p_ganas)*100:.1f}%")

            st.markdown("**Perbandingan input dengan rata-rata tiap kelas**")
            rata = df.groupby("target")[FITUR].mean().T
            rata.columns = ["Rata-rata Jinak", "Rata-rata Ganas"]
            rata["Input Anda"] = pd.Series(nilai)
            st.dataframe(rata.round(3), width="stretch")
        else:
            st.info("Atur nilai fitur di sebelah kiri, lalu tekan **Prediksi Sekarang**.")

    st.markdown(
        '<div class="disclaimer">⚠️ <b>Disclaimer:</b> Aplikasi ini hanya untuk '
        "keperluan pembelajaran dan <b>bukan pengganti diagnosis medis</b>. "
        "Konsultasikan hasil pemeriksaan dengan dokter.</div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------ #
# TAB 2 - EDA
# ------------------------------------------------------------------ #
with tab_eda:
    st.subheader("Gambaran Dataset")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Sampel", f"{len(df)}")
    m2.metric("Jumlah Fitur Asli", f"{df.shape[1] - 1}")
    m3.metric("Kasus Ganas", f"{int(df['target'].sum())}")
    m4.metric("Kasus Jinak", f"{int((df['target'] == 0).sum())}")

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown("**Distribusi Target**")
        fig, ax = plt.subplots(figsize=(5, 3.4))
        hitung = df["target"].value_counts().sort_index()
        ax.bar(["Jinak", "Ganas"], hitung.values, color=[TEAL, PINK])
        for i, v in enumerate(hitung.values):
            ax.text(i, v + 4, str(v), ha="center", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("Jumlah")
        st.pyplot(fig)

    with col_b:
        st.markdown("**Korelasi Fitur Terpilih dengan Target**")
        kor = df[FITUR].corrwith(df["target"]).sort_values()
        fig, ax = plt.subplots(figsize=(5, 3.4))
        warna = [PINK if v > 0 else TEAL for v in kor.values]
        ax.barh(kor.index, kor.values, color=warna)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Korelasi (Pearson)")
        st.pyplot(fig)

    st.markdown("**Distribusi Fitur per Kelas**")
    pilih = st.selectbox("Pilih fitur", FITUR)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.hist(df[df["target"] == 0][pilih], bins=25, alpha=.75, color=TEAL, label="Jinak")
    ax.hist(df[df["target"] == 1][pilih], bins=25, alpha=.75, color=PINK, label="Ganas")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel(pilih)
    st.pyplot(fig)

    with st.expander("Lihat statistik deskriptif & cuplikan data"):
        st.dataframe(df[FITUR + ["target"]].describe().T.round(3), width="stretch")
        st.dataframe(df[FITUR + ["target"]].head(10), width="stretch")

# ------------------------------------------------------------------ #
# TAB 3 - Evaluasi
# ------------------------------------------------------------------ #
with tab_eval:
    st.subheader("Evaluasi pada Data Uji (20%)")
    pred = model.predict(X_test)

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("F1-Score", f"{f1_score(y_test, pred):.3f}")
    e2.metric("Recall", f"{recall_score(y_test, pred):.3f}")
    e3.metric("Precision", f"{precision_score(y_test, pred):.3f}")
    e4.metric("Akurasi", f"{(pred == y_test).mean():.3f}")

    c_kiri, c_kanan = st.columns(2, gap="large")
    with c_kiri:
        st.markdown("**Confusion Matrix**")
        cm = confusion_matrix(y_test, pred)
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        ax.imshow(cm, cmap="RdPu")
        ax.set_xticks([0, 1], ["Jinak", "Ganas"])
        ax.set_yticks([0, 1], ["Jinak", "Ganas"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                        fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else INK)
        st.pyplot(fig)

    with c_kanan:
        st.markdown("**Pentingnya Fitur**")
        akhir = model.steps[-1][1] if isinstance(model, Pipeline) else model
        if hasattr(akhir, "feature_importances_"):
            imp = pd.Series(akhir.feature_importances_, index=FITUR).sort_values()
            fig, ax = plt.subplots(figsize=(4.8, 3.8))
            ax.barh(imp.index, imp.values, color=PINK)
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig)
        else:
            st.info(
                "Model terpilih adalah SVM (kernel RBF) sehingga tidak punya "
                "feature importance bawaan."
            )

    st.success(
        "Metrik **Recall** diprioritaskan pada kasus medis: kita ingin sesedikit "
        "mungkin kasus ganas yang terlewat (false negative)."
    )

# ------------------------------------------------------------------ #
# TAB 4 - Info
# ------------------------------------------------------------------ #
with tab_info:
    st.subheader("Alur CRISP-DM")
    langkah = [
        ("1 · Business Understanding", "Membantu deteksi dini tumor ganas dari hasil pemeriksaan sel."),
        ("2 · Data Understanding", "EDA dataset Breast Cancer Wisconsin (569 sampel, 30 fitur)."),
        ("3 · Data Preparation", "Cek missing value, outlier (IQR), seleksi 5 fitur, split 80/20 stratified."),
        ("4 · Modeling", "Tuning Random Forest, Gradient Boosting, dan SVM dengan RandomizedSearchCV."),
        ("5 · Evaluation", "Pilih model dengan F1-Score terbaik pada data uji."),
        ("6 · Deployment", "Model disimpan dengan joblib dan disajikan lewat Streamlit."),
    ]
    for judul, isi in langkah:
        st.markdown(f"**{judul}**  \n{isi}")

    st.markdown("**Fitur yang dipakai**")
    st.table(pd.DataFrame({"Fitur": FITUR, "Keterangan": [deskripsi[f] for f in FITUR]}))
