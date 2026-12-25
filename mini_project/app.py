"""Deteksi Asam Lambung. Jalankan: streamlit run app.py"""
import base64
import json
import random
from datetime import time, timedelta
from urllib.parse import quote_plus
from datetime import datetime
from pathlib import Path
import altair as alt, joblib, pandas as pd, streamlit as st

DIR = Path(__file__).parent
st.set_page_config(page_title="Lambi - Skrining Gejala Lambung", page_icon="💗", layout="centered")

@st.cache_resource
def muat_model():
    return joblib.load(DIR / "model_asam_lambung.pkl")

model = muat_model()
info = json.loads((DIR / "metrik.json").read_text())
st.session_state.setdefault("riwayat", [])

NAMA = {"umur": "Umur", "imt": "Indeks massa tubuh", "heartburn": "Rasa panas di dada",
        "regurgitasi": "Asam naik ke mulut", "pedas_asam": "Makanan pedas/asam", "kopi": "Kopi",
        "jeda_tidur": "Jeda makan ke tidur", "merokok": "Merokok", "stres": "Stres"}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;600&display=swap');
h1,h2,h3,button p{font-family:'Fredoka',sans-serif!important}
.stButton button,.stFormSubmitButton button,.stDownloadButton button{border-radius:999px}
[data-testid="stForm"]{background:white;border:2px solid #fbcfe8;border-radius:28px}
.hero{display:flex;align-items:center;gap:1rem;background:#ffe4ef;border-radius:32px;padding:1.2rem 1.6rem}
.hero h1{color:#9d174d;padding:0}.hero p{color:#831843;margin:0}
.hero img{animation:goyang 3s ease-in-out infinite}
@keyframes goyang{0%,100%{transform:translateY(0) rotate(-4deg)}50%{transform:translateY(-8px) rotate(4deg)}}
@media (prefers-reduced-motion:reduce){.hero img{animation:none}}
</style>""", unsafe_allow_html=True)

def maskot(suasana="senang", lebar=130):
    mulut = {"senang": "M62 88 Q75 102 88 88", "cemas": "M62 96 Q75 84 88 96",
             "siaga": "M64 92 L86 92", "pedas": "M66 94 a9 9 0 1 0 18 0 a9 9 0 1 0 -18 0",
             "ngantuk": "M68 94 Q75 99 82 94", "melek": "M62 88 Q75 108 88 88 Z"}[suasana]
    mata = ('<path d="M54 72 h14 M86 72 h14" stroke="#4a1030" stroke-width="4" stroke-linecap="round"/>'
            if suasana == "ngantuk" else
            "".join(f'<circle cx="{x}" cy="72" r="{9 if suasana == "melek" else 6}" fill="#4a1030"/>'
                    f'<circle cx="{x+2}" cy="69" r="2" fill="white"/>' for x in (61, 93)))
    ekstra = {"pedas": '<path d="M118 20 q14 18 0 24 q-14 -6 0 -24" fill="#7dd3fc"/>',
              "ngantuk": '<text x="112" y="30" font-size="22" fill="#9d174d">z z</text>'}.get(suasana, "")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 150 150">
<path d="M62 8 C62 32 66 38 82 36 C122 30 142 62 132 96 C120 138 66 148 30 128 C14 118 8 104 10 92
C24 90 30 108 46 104 C58 100 40 74 46 50 C49 38 46 24 44 8 Z" fill="#f9a8c4" stroke="#9d174d" stroke-width="4" stroke-linejoin="round"/>
{mata}{ekstra}
<circle cx="52" cy="86" r="7" fill="#fb7185" opacity=".6"/><circle cx="103" cy="86" r="7" fill="#fb7185" opacity=".6"/>
<path d="{mulut}" fill="none" stroke="#4a1030" stroke-width="4" stroke-linecap="round"/></svg>"""
    return f'<img width="{lebar}" alt="Maskot lambung" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'

st.markdown(f"""<div class="hero">{maskot()}<div><h1>Halo, aku Lambi!</h1>
<p>Teman kecilmu buat mengenali gejala lambung.</p></div></div>""", unsafe_allow_html=True)
def ngobrol(kalimat, suasana="senang"):
    st.markdown(f'''<div style="display:flex;align-items:center;gap:.6rem;margin:.4rem 0 1rem">{maskot(suasana, 80)}
<div style="background:#ffe4ef;color:#831843;border-radius:22px 22px 22px 4px;padding:.7rem 1.1rem">{kalimat}</div></div>''',
                unsafe_allow_html=True)

st.info("Ini skrining gejala, **bukan diagnosis**. Website tidak bisa mengukur kadar asam lambung.", icon="💡")

with st.expander("🚨 Cek tanda bahaya dulu, ya", expanded=True):
    darurat = st.checkbox("Nyeri dada, apalagi disertai sesak atau keringat dingin")
    tanda = st.multiselect("Apakah ada salah satu dari ini?", [
        "Sulit atau sakit menelan", "Muntah darah atau seperti bubuk kopi", "BAB hitam",
        "Berat badan turun tanpa sebab"], placeholder="Kosongkan jika tidak ada")
if darurat:
    st.error("Langsung ke IGD atau hubungi 119 sekarang. Jangan menunggu hasil skrining.", icon="🚑")
if tanda:
    st.error("Segera periksa ke dokter. Untuk muntah darah atau BAB hitam, langsung ke IGD.", icon="🚨")
bahaya = tanda + (["Nyeri dada"] if darurat else [])

t_ml, t_q, t_kuis, t_diary, t_ingat, t_faskes, t_edu = st.tabs(
    ["🤖 Model ML", "🩺 Skrining", "🎮 Kuis", "📔 Diari", "⏰ Pengingat", "🏥 Faskes", "📚 Edukasi"])

with t_kuis:
    ngobrol("Main tebak-tebakan, yuk! Mitos atau fakta?")
    kuis = [("🛌 Langsung rebahan setelah makan bisa memperburuk asam naik.", "Fakta", "Beri jeda 2-3 jam."),
            ("👯 GERD dan maag itu sama persis.", "Mitos", "Gejala khasnya berbeda, meski bisa muncul bersamaan."),
            ("🚭 Merokok bisa memperburuk GERD.", "Fakta", "Berhenti merokok membantu."),
            ("📱 Website ini bisa mengukur kadar asam lambung.", "Mitos", "Ini hanya skrining gejala.")]
    benar = 0
    for i, (soal_k, kunci, alasan) in enumerate(kuis):
        with st.container(border=True):
            pilih = st.radio(soal_k, ["Mitos", "Fakta"], index=None, horizontal=True, key=f"kuis{i}")
            if pilih == kunci:
                benar += 1
                st.success(f"Betul! {alasan}", icon="🎉")
            elif pilih:
                st.warning(f"Belum tepat. {alasan}", icon="🤔")
    st.progress(benar / len(kuis), text=f"Skor kuis: {benar}/{len(kuis)}")
    if benar == len(kuis):
        ngobrol("Hebat, semuanya betul! Kamu sahabat lambung. 🏆")

with t_q:
    st.subheader("Skrining GERD-Q")
    ngobrol("Santai saja, jawab sesuai yang kamu rasakan.")
    st.caption("Untuk usia 18 tahun ke atas. Ingat-ingat 7 hari terakhir. Butir diringkas untuk tugas; "
               "untuk penelitian, pakai versi resmi berbahasa Indonesia.")
    soal = [("🔥 Rasa panas di belakang tulang dada", False), ("🌊 Isi lambung naik ke tenggorokan atau mulut", False),
            ("😣 Nyeri di ulu hati", True), ("🤢 Mual", True),
            ("🌙 Sulit tidur karena panas di dada atau asam naik", False),
            ("💊 Minum obat tambahan untuk keluhan itu, di luar resep dokter", False)]
    pilihan = ["0 hari", "1 hari", "2-3 hari", "4-7 hari"]
    with st.form("gerdq"):
        jawab = [st.radio(q, pilihan, index=None, horizontal=True) for q, _ in soal]
        kirim = st.form_submit_button("Lihat hasilku ✨", type="primary", width="stretch")
    if kirim:
        if None in jawab:
            st.warning("Masih ada pertanyaan yang belum dijawab.")
        else:
            # Butir ulu hati dan mual dinilai terbalik (3, 2, 1, 0)
            skor = sum(3 - pilihan.index(j) if balik else pilihan.index(j)
                       for j, (_, balik) in zip(jawab, soal))
            tinggi = skor >= 8
            suasana = "siaga" if bahaya else "cemas" if tinggi else "senang"
            teks = "Cenderung mengarah ke GERD" if tinggi else "Kemungkinan GERD lebih kecil"
            st.markdown(f'<div style="text-align:center">{maskot(suasana)}</div>', unsafe_allow_html=True)
            st.metric("Skor GERD-Q (0-18)", skor)
            st.progress(skor / 18)
            if bahaya:
                st.error(f"{teks}. Tapi karena ada tanda bahaya, periksakan diri apa pun skornya.")
            elif tinggi:
                st.warning(f"{teks}. Buat janji dengan dokter, dan bawa catatan gejalamu.")
            else:
                st.success(f"{teks}. Skor rendah tidak menyingkirkan masalah lain. Jika keluhan berlanjut, ke dokter.")
            st.download_button("⬇️ Unduh hasil", f"Skrining GERD-Q (bukan diagnosis)\nTanggal: {datetime.now():%d-%m-%Y}\n"
                f"Skor: {skor}/18\n{teks}\nTanda bahaya: {', '.join(bahaya) or 'tidak ada yang dipilih'}\n", "gerdq.txt")

with t_diary:
    st.subheader("Diari Lambi")
    ngobrol("Hari ini makan apa, nih? Ceritain, dong.")
    st.caption("Privasi: catatan hanya disimpan selama sesi ini, di memori server aplikasi. "
               "Tidak ditulis ke database. Unduh kalau mau disimpan. Jangan isi nama atau identitas.")
    if st.checkbox("Aku setuju data gejalaku diproses untuk fitur diari ini"):
        lama = st.file_uploader("Lanjutkan dari diari yang pernah diunduh (CSV)", type="csv")
        if lama and st.button("Muat diari"):
            df_lama = pd.read_csv(lama)
            if {"Tanggal", "Gejala (0-10)", "Makanan", "Jam tidur", "Stres (1-10)"} <= set(df_lama.columns):
                st.session_state.riwayat = df_lama.to_dict("records")
            else:
                st.error("Kolom file tidak cocok. Pakai CSV hasil unduhan dari diari ini.")
        with st.form("diari", clear_on_submit=True):
            tgl = st.date_input("Tanggal", format="DD/MM/YYYY")
            gejala = st.slider("Seberapa mengganggu gejalanya? (0-10)", 0, 10, 0)
            makanan = st.text_input("Makan atau minum apa?")
            tidur = st.time_input("Jam tidur", time(22, 0))
            stres_d = st.slider("Stres hari ini (1-10)", 1, 10, 3)
            if st.form_submit_button("Simpan catatan 📝", type="primary"):
                st.session_state.riwayat.append({"Tanggal": str(tgl), "Gejala (0-10)": gejala,
                    "Makanan": makanan, "Jam tidur": f"{tidur:%H:%M}", "Stres (1-10)": stres_d})
                m = makanan.lower()
                if any(k in m for k in ("pedas", "geprek", "sambal")):
                    ngobrol("Huh, hah! Pedas, ya? Aku catat dulu.", "pedas")
                elif "kopi" in m:
                    ngobrol("Wah, aku jadi melek! Sudah dicatat.", "melek")
                elif tidur.hour < 5 or tidur.hour >= 23:
                    ngobrol("Hoaam, tidurnya larut, ya. Sudah dicatat.", "ngantuk")
                else:
                    ngobrol("Sip, sudah aku catat!")
        if st.session_state.riwayat:
            df = pd.DataFrame(st.session_state.riwayat).sort_values("Tanggal")
            n = df["Tanggal"].nunique()
            kolom = st.columns(3)
            for k, (hari, emoji, gelar) in zip(kolom, [(3, "🌱", "Pemula"), (5, "🌸", "Rajin"), (7, "👑", "Juara Catat")]):
                k.metric(gelar if n >= hari else "Terkunci", emoji if n >= hari else "🔒", f"{min(n, hari)}/{hari} hari",
                         delta_color="off", delta_arrow="off", border=True)
            st.line_chart(df.groupby("Tanggal")[["Gejala (0-10)", "Stres (1-10)"]].mean())
            st.dataframe(df, hide_index=True)
            st.download_button("⬇️ Unduh untuk dokter (CSV)", df.to_csv(index=False), "diari_lambung.csv")
            if st.button("Hapus semua catatan"):
                st.session_state.riwayat = []
                st.rerun()

with t_ingat:
    st.subheader("Pengingat harian")
    ngobrol("Biar nggak lupa, aku bantu ingatkan lewat kalendermu.")
    st.caption("Unduh, lalu buka filenya untuk menambahkannya ke kalender HP. Obat hanya sesuai resep dokter.")
    nama = st.selectbox("Ingatkan aku untuk", ["Makan", "Minum obat sesuai resep", "Berhenti makan sebelum tidur"])
    jam = st.time_input("Jam", time(7, 0))
    mulai = datetime.combine(datetime.now().date(), jam)
    ics = "\r\n".join(["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Lambi//ID", "BEGIN:VEVENT",
        f"UID:{nama.replace(' ', '')}{mulai:%Y%m%d%H%M}@lambi", f"DTSTAMP:{datetime.now():%Y%m%dT%H%M%S}",
        f"DTSTART:{mulai:%Y%m%dT%H%M%S}", "DURATION:PT10M", "RRULE:FREQ=DAILY", f"SUMMARY:{nama}",
        "BEGIN:VALARM", "TRIGGER:PT0M", "ACTION:DISPLAY", f"DESCRIPTION:{nama}", "END:VALARM",
        "END:VEVENT", "END:VCALENDAR"])
    st.download_button("🔔 Unduh pengingat", ics, "pengingat.ics", "text/calendar")

with t_faskes:
    st.subheader("Cari fasilitas kesehatan")
    ngobrol("Aku bantu carikan yang dekat denganmu.")
    daerah = st.text_input("Kota atau kecamatanmu", placeholder="Contoh: Bogor")
    jenis = st.radio("Jenis", ["Puskesmas", "Klinik", "Rumah sakit dengan IGD"], horizontal=True)
    cari = quote_plus(f"{jenis} {daerah or 'terdekat'}")
    st.link_button("📍 Buka di Google Maps", f"https://www.google.com/maps/search/?api=1&query={cari}")

with t_edu:
    niddk = "https://www.niddk.nih.gov/health-information/digestive-diseases/acid-reflux-ger-gerd-adults"
    with st.expander("Apa itu GERD dan penyebabnya?"):
        st.write("GERD adalah naiknya isi lambung ke kerongkongan yang berulang atau menimbulkan komplikasi. "
                 "Bisa dipicu lemahnya katup bawah kerongkongan, berat badan berlebih, kehamilan, "
                 "rokok, atau obat tertentu.")
        st.markdown(f"Sumber: [NIDDK]({niddk}/symptoms-causes)")
    with st.expander("Gejala"):
        st.write("Yang khas adalah rasa panas di dada dan asam naik ke mulut. Bisa juga mual, batuk lama, atau suara serak.")
        st.markdown(f"Sumber: [NIDDK]({niddk}/symptoms-causes)")
    with st.expander("Pencegahan"):
        st.write("Turunkan berat badan bila berlebih, beri jeda 2-3 jam sebelum berbaring, "
                 "berhenti merokok, dan hindari makanan yang memperburuk gejalamu.")
        st.markdown(f"Sumber: [NIDDK]({niddk})")
    with st.expander("Beda GERD dan maag"):
        st.write("Maag (dispepsia) lebih terasa di perut bagian atas: nyeri ulu hati, kembung, mual. "
                 "GERD lebih khas dengan panas di dada dan asam naik. Keduanya bisa terjadi bersamaan.")
        st.markdown("Sumber: [Hello Sehat](https://hellosehat.com/pencernaan/maag/perbedaan-maag-dan-gerd/)")
    st.caption("Artikel ringkasan ini belum ditinjau tenaga kesehatan.")
    st.subheader("🎲 Kartu tips Lambi")
    if st.button("Kocok kartu"):
        st.balloons()
        ngobrol(random.choice(["Makan pelan-pelan, perutmu bukan sedang balapan.",
            "Selesai makan, tunggu 2-3 jam sebelum rebahan.", "Catat makanan pemicumu di diari.",
            "Celana terlalu ketat? Longgarkan sedikit.", "Keluhan terus berulang? Saatnya ke dokter."]))

with t_ml:
    st.warning("Proyek latihan: model dilatih dengan data simulasi. Hasilnya bukan penilaian kesehatanmu.")
    with st.form("cek"):
        st.subheader("🙋 Data diri")
        a, b, c = st.columns(3)
        umur = a.number_input("Umur (tahun)", 17, 70, 22)
        bb = b.number_input("Berat (kg)", 30.0, 200.0, 60.0)
        tb = c.number_input("Tinggi (cm)", 120.0, 220.0, 165.0)
        st.subheader("🤒 Keluhan")
        a, b = st.columns(2)
        heartburn = a.slider("Rasa panas di dada (kali/minggu)", 0, 14, 1)
        regurgitasi = b.slider("Asam naik ke mulut (kali/minggu)", 0, 14, 1)
        st.subheader("🍜 Kebiasaan")
        a, b = st.columns(2)
        pedas = a.slider("Makan pedas atau asam (kali/minggu)", 0, 14, 4)
        kopi = b.slider("Kopi (gelas/hari)", 0, 8, 1)
        jeda = a.slider("Jeda makan malam ke tidur (jam)", 0.0, 5.0, 2.0, 0.5)
        stres = b.slider("Tingkat stres", 1, 10, 5)
        rokok = st.radio("Merokok?", ["Tidak", "Ya"], horizontal=True)
        klik = st.form_submit_button("Cek risiko", type="primary", width="stretch")

    if klik:
        imt = bb / (tb / 100) ** 2
        data = pd.DataFrame([{"umur": umur, "imt": imt, "heartburn": heartburn,
            "regurgitasi": regurgitasi, "pedas_asam": pedas, "kopi": kopi, "jeda_tidur": jeda,
            "merokok": int(rokok == "Ya"), "stres": stres}])
        p = float(model.predict_proba(data)[0, 1])
        hasil = "Tinggi" if p >= .5 else "Rendah"

        with st.container(border=True):
            st.subheader("Hasil")
            a, b = st.columns(2)
            a.metric("Probabilitas menurut model", f"{p:.0%}")
            # Kategori IMT Kemenkes RI
            kategori = "Kurus" if imt < 18.5 else "Normal" if imt <= 25 else "Gemuk" if imt <= 27 else "Obesitas"
            b.metric("Indeks massa tubuh", f"{imt:.1f}", kategori, delta_color="off", delta_arrow="off")
            st.progress(p)
            suasana = "siaga" if bahaya else "cemas" if p >= .5 else "senang"
            st.markdown(f'<div style="text-align:center">{maskot(suasana, 110)}</div>', unsafe_allow_html=True)
            if bahaya:
                st.error("Apa pun angka di atas, tanda bahaya yang kamu pilih perlu diperiksa dokter.")
            elif p >= .5:
                st.error("Risiko tinggi menurut model")
            else:
                st.success("Risiko rendah menurut model")

        # Penjelasan hanya tersedia untuk regresi logistik
        if hasattr(model, "named_steps") and "logisticregression" in model.named_steps:
            z = model.named_steps["standardscaler"].transform(data)[0]
            pengaruh = pd.Series(z * model.named_steps["logisticregression"].coef_[0],
                                 index=[NAMA[k] for k in data.columns])
            st.subheader("Kenapa hasilnya begini?")
            st.caption("Dibanding rata-rata data latih: nilai positif menaikkan skor, negatif menurunkan.")
            st.altair_chart(alt.Chart(pengaruh.rename("Pengaruh").rename_axis("Faktor").reset_index())
                .mark_bar(cornerRadius=6, color="#db2777")
                .encode(x="Pengaruh:Q", y=alt.Y("Faktor:N", title=None, axis=alt.Axis(labelLimit=220))),
                width="stretch")

        saran = []
        if jeda < 3: saran.append("Beri jeda sekitar 3 jam antara makan dan tidur.")
        if rokok == "Ya": saran.append("Kurangi lalu berhenti merokok.")
        if imt > 25: saran.append("Turunkan berat badan secara bertahap.")
        if kopi >= 3: saran.append("Coba kurangi kopi dan lihat apakah keluhan berkurang.")
        if pedas >= 7: saran.append("Catat apakah makanan pedas atau asam memicu keluhanmu.")
        if stres >= 7: saran.append("Sisihkan waktu untuk istirahat dan mengelola stres.")
        if saran:
            st.subheader("Saran untukmu")
            st.markdown("\n".join(f"- {s}" for s in saran))

        waktu = datetime.now()
        st.session_state.setdefault("cek_ml", []).append({"Cek ke": len(st.session_state.get("cek_ml", [])) + 1,
            "Probabilitas (%)": round(p * 100), "Risiko": hasil, "IMT": round(imt, 1)})
        laporan = (f"HASIL CEK LAMBUNG (proyek latihan, data simulasi, bukan diagnosis)\n"
                   f"Tanggal: {waktu:%d-%m-%Y}\nProbabilitas: {p:.0%}\nRisiko: {hasil}\n"
                   f"IMT: {imt:.1f} ({kategori})\n"
                   f"Tanda bahaya: {', '.join(bahaya) or 'tidak ada yang dipilih'}\n"
                   + "".join(f"- {s}\n" for s in saran))
        st.download_button("⬇️ Unduh hasil", laporan, "hasil_cek_lambung.txt")

with t_ml:
    st.divider()
    st.write(f"Model terpilih: **{info['terbaik']}** (dari recall lalu F1 pada cross-validation). "
             f"Data latih {info['n_latih']}, data uji {info['n_uji']}, semuanya simulasi.")
    tabel = pd.DataFrame(info["metrik"]).T
    st.dataframe(tabel.style.format("{:.3f}"))
    st.bar_chart(tabel.T, stack=False)
