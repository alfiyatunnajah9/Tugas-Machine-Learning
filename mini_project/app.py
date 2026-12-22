"""Deteksi Asam Lambung. Jalankan: streamlit run app.py"""
import json
from pathlib import Path
import joblib, pandas as pd, streamlit as st

DIR = Path(__file__).parent
st.set_page_config(page_title="Deteksi Asam Lambung", page_icon="🔥")
model = joblib.load(DIR / "model_asam_lambung.pkl")
info = json.loads((DIR / "metrik.json").read_text())

st.title("🔥 Deteksi Asam Lambung")
st.write("Isi keluhan dan kebiasaanmu untuk melihat perkiraan risikonya.")
st.warning("Proyek latihan: model dilatih dengan data simulasi, jadi hasilnya tidak boleh dipakai "
           "untuk menilai kesehatanmu. Kalau ada keluhan, periksa ke dokter.")
t1, t2, t3 = st.tabs(["Cek risiko", "Tentang asam lambung", "Tentang model"])

with t1:
    bahaya = st.multiselect("Apakah kamu mengalami ini?", [
        "Nyeri dada berat atau menjalar, atau sesak", "Muntah darah atau seperti bubuk kopi",
        "BAB hitam", "Sulit atau sakit menelan", "Berat badan turun tanpa sebab"])
    if bahaya:
        st.error("Ini tanda bahaya. Segera ke dokter. Untuk nyeri dada atau sesak, muntah darah, "
                 "atau BAB hitam, langsung ke IGD.")
    with st.form("cek"):
        a, b = st.columns(2)
        umur = a.slider("Umur (tahun)", 17, 70, 22)
        bb = b.number_input("Berat badan (kg)", 30.0, 200.0, 60.0)
        tb = a.number_input("Tinggi badan (cm)", 120.0, 220.0, 165.0)
        heartburn = b.slider("Rasa panas di dada (kali/minggu)", 0, 14, 1)
        regurgitasi = a.slider("Asam naik ke mulut (kali/minggu)", 0, 14, 1)
        pedas = b.slider("Makan pedas atau asam (kali/minggu)", 0, 14, 4)
        kopi = a.slider("Kopi (gelas/hari)", 0, 8, 1)
        jeda = b.slider("Jeda makan malam ke tidur (jam)", 0.0, 5.0, 2.0, 0.5)
        stres = a.slider("Tingkat stres", 1, 10, 5)
        rokok = b.radio("Merokok?", ["Tidak", "Ya"], horizontal=True)
        klik = st.form_submit_button("Cek risiko", type="primary")
    if klik:
        data = pd.DataFrame([{"umur": umur, "imt": bb / (tb / 100) ** 2, "heartburn": heartburn,
            "regurgitasi": regurgitasi, "pedas_asam": pedas, "kopi": kopi, "jeda_tidur": jeda,
            "merokok": int(rokok == "Ya"), "stres": stres}])
        p = float(model.predict_proba(data)[0, 1])
        st.metric("Probabilitas menurut model", f"{p:.0%}")
        st.progress(p)
        if p >= .5:
            st.error("Risiko tinggi menurut model")
        else:
            st.success("Risiko rendah menurut model")
        if jeda < 3:
            st.info("Coba beri jeda sekitar 3 jam antara makan dan tidur.")

with t2:
    st.markdown("""**GERD** terjadi saat isi lambung naik ke kerongkongan secara berulang dan mengganggu.

**Gejala umum:** rasa panas di dada, asam atau pahit naik ke mulut.

**Yang bisa membantu:** jaga berat badan, jangan langsung berbaring setelah makan,
berhenti merokok, tinggikan kepala saat tidur, dan kenali makanan pemicumu.""")

with t3:
    st.write(f"Model terpilih: **{info['terbaik']}** (dari recall lalu F1 pada cross-validation). "
             f"Data latih {info['n_latih']}, data uji {info['n_uji']}, semuanya simulasi.")
    tabel = pd.DataFrame(info["metrik"]).T
    st.dataframe(tabel.style.format("{:.3f}"))
    st.bar_chart(tabel.T, stack=False)
