"""
Aplikasi Streamlit - Prediksi Pelanggan Berisiko Berhenti Membeli (Churn) F&B  (versi 2)
Analisis Keputusan Pelanggan Berhenti Membeli Produk Food and Beverage dengan Logistic Regression
Studi kasus: CV. Prima Indonesia | Adji Komara Sandra - Universitas Pamulang

Jalankan:  streamlit run app.py
Model dibuat oleh notebook (bagian 13) dan disimpan di models/model_churn.joblib.
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import churn_utils as cu

BASE = Path(__file__).parent
BIRU, BIRU_T, ORANYE, ABU = "#14609F", "#7FB8E6", "#E8751A", "#8A98A5"
WARNA_TINGKAT = {"Tinggi": "#D64545", "Sedang": "#E8A317", "Rendah": "#2E9E6B"}

st.set_page_config(page_title="Prediksi Churn Pelanggan F&B",
                   page_icon="", layout="wide")


# ---------------------------------------------------------------- muat model
@st.cache_resource
def muat_model():
    f = BASE / "models" / "model_churn.joblib"
    if not f.exists():
        return None
    try:
        return joblib.load(f)
    except Exception as e:      # biasanya karena versi pustaka berbeda dengan saat model dilatih
        st.error("Model gagal dimuat (kemungkinan versi scikit-learn berbeda). Jalankan ulang notebook sampai bagian 13 "
                 f"untuk membuat ulang model di komputer ini. Detail: {e}")
        return None


@st.cache_data
def muat_demo():
    f = BASE / "data" / "demo_data_sintetis.csv"
    return pd.read_csv(f) if f.exists() else None


ART = muat_model()
if ART is None:
    st.error("Berkas `models/model_churn.joblib` belum ada. Jalankan notebook "
             "`01_Analisis_Churn_Logistic_Regression.ipynb` sampai bagian 13 terlebih dahulu.")
    st.stop()
META = ART["meta"]
DEMO = muat_demo()

KOLOM_FITUR_WAJIB = ["recency_hari", "frek_hari_order", "rata_nilai_order", "tren_frek", "satu_order", "umur_data_hari",
                     "jml_kategori", "pct_premium", "kelompok", "is_group", "tunai", "sales_vacant", "ganti_sales",
                     "ar_pct_telat", "musim_ramadan"]

# Berkas demo versi lama (sebelum revisi) tidak memiliki kolom baru: abaikan dengan peringatan jelas.
if DEMO is not None and any(c not in DEMO.columns for c in KOLOM_FITUR_WAJIB):
    st.warning("`data/demo_data_sintetis.csv` adalah berkas LAMA (kolom tidak cocok dengan model versi 2). "
               "Ganti dengan `demo_data_sintetis.csv` dari zip versi 2 (folder `data`). Data demo dinonaktifkan sementara.")
    DEMO = None


# ----------------------------------------------------------------- prediksi
def tingkat_dari(p):
    return np.where(p >= META["batas_tinggi"], "Tinggi", np.where(p >= META["batas_sedang"], "Sedang", "Rendah"))


def prediksi(Xraw: pd.DataFrame):
    """Peluang berhenti terkalibrasi, tingkat risiko, dan kontribusi tiap faktor."""
    skor = ART["model"].decision_function(Xraw)
    p = ART["kalibrator"].predict_proba(np.asarray(skor).reshape(-1, 1))[:, 1]
    kont = cu.kontribusi(ART["model"], Xraw)
    kont.columns = [cu.FITUR_INFO[c][0] for c in kont.columns]
    return pd.DataFrame({"peluang_berhenti": p, "tingkat": tingkat_dari(p)}, index=Xraw.index), kont


def faktor_utama(kont: pd.DataFrame, n=2) -> pd.Series:
    nilai, nama = kont.values, np.array(kont.columns)
    hasil = []
    for baris in nilai:
        idx = [i for i in np.argsort(-baris)[:n] if baris[i] > 0.1]
        hasil.append(", ".join(nama[idx]) if idx else "-")
    return pd.Series(hasil, index=kont.index)


def grafik_kontribusi(k: pd.Series, judul="Faktor yang memengaruhi skor pelanggan ini"):
    k = k[k.abs() > 0.02].sort_values()
    fig, ax = plt.subplots(figsize=(6.4, max(2.2, .38 * len(k) + 1)))
    ax.barh(k.index, k.values, color=[
            ORANYE if v > 0 else BIRU_T for v in k.values])
    ax.axvline(0, color="black", lw=.8)
    ax.set_xlabel("← menurunkan risiko   |   menaikkan risiko →")
    ax.set_title(judul, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def kartu_hasil(p, tingkat):
    warna = WARNA_TINGKAT[tingkat]
    st.markdown(
        f"<div style='background:{warna}1A;border-left:8px solid {warna};padding:14px 18px;border-radius:8px'>"
        f"<div style='font-size:14px;color:#4F6479'>Perkiraan peluang tidak membeli dalam 90 hari ke depan</div>"
        f"<div style='font-size:42px;font-weight:700;color:{warna};line-height:1.1'>{p*100:.0f}%</div>"
        f"<div style='font-size:16px'>Tingkat risiko: <b style='color:{warna}'>{tingkat}</b></div></div>",
        unsafe_allow_html=True)


# ------------------------------------------------------------------- sidebar
st.sidebar.title("Prediksi Churn F&B")
st.sidebar.caption(
    "CV. Prima Indonesia (SQUEEZE)\nAnalisis keputusan pelanggan berhenti membeli - Logistic Regression")
halaman = st.sidebar.radio("Menu", ["Beranda", "Prediksi banyak pelanggan",
                           "Simulasi satu pelanggan", "Hasil penelitian", "Tentang & keterbatasan"])
st.sidebar.divider()
st.sidebar.caption(f"Model dilatih dari {META['n_observasi']:,} observasi ({META['n_pelanggan']:,} pelanggan, {len(META['acuan'])} tanggal acuan; "
                   f"{META['n_berhenti']} berhenti).")


# ===================================================================== BERANDA
if halaman == "Beranda":
    st.title("Prediksi Pelanggan Berisiko Berhenti Membeli")
    st.write("Aplikasi ini memperkirakan **pelanggan mana yang berisiko berhenti membeli** produk F&B dan **faktor apa** yang "
             "berasosiasi dengan risikonya. Dasarnya model *Logistic Regression* yang dilatih dari data penjualan dan pembayaran "
             "CV. Prima Indonesia (1 November 2025 – 31 Oktober 2026).")
    m = META["metrik_cv"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pelanggan berhenti (90 hari)",
              f"{META['persen_berhenti']:.1f}%")
    c2.metric("ROC-AUC (validasi berkelompok)", f"{m['ROC_AUC']:.2f}")
    c3.metric("PR-AUC (acak = %.2f)" % META["pr_acuan"], f"{m['PR_AUC']:.2f}")
    c4.metric("10% teratas menangkap",
              f"{m['top10_capture']*100:.0f}% pelanggan berhenti")
    st.subheader("Definisi yang dipakai")
    st.markdown(
        f"- **Pelanggan aktif:** punya minimal 1 hari order dalam {META['aktif_hari']} hari terakhir sebelum tanggal acuan.\n"
        f"- **Periode riwayat:** {META['periode_riwayat_hari']} hari sampai tanggal acuan (sumber semua variabel).\n"
        f"- **Berhenti (churn):** **tidak ada order sama sekali dalam {META['ambang_hari']} hari setelah tanggal acuan.**\n"
        f"- **Tingkat risiko:** *Tinggi* = 10% pelanggan dengan peluang tertinggi, *Sedang* = 20% berikutnya, *Rendah* = sisanya.")
    st.subheader("Cara memakai")
    st.markdown(
        "1. **Prediksi banyak pelanggan:** unggah ekspor penjualan (dan pembayaran) dari sistem, atau coba **data demo**.\n"
        "2. **Simulasi satu pelanggan:** isi profil pelanggan, lihat skor dan faktor penyebabnya.\n"
        "3. **Hasil penelitian:** *odds ratio* (model inferensi), kinerja model, kalibrasi, dan uji kestabilan.")
    st.info("Data demo dibangkitkan secara sintetis dari statistik agregat sehingga tidak memuat pelanggan nyata. "
            "Hasil berupa **asosiasi statistik**, bukan sebab-akibat, dan dipakai sebagai alat bantu prioritas, bukan keputusan tunggal.")


# =========================================================== PREDIKSI MASSAL
elif halaman == "Prediksi banyak pelanggan":
    st.title("Prediksi banyak pelanggan")
    sumber = st.radio("Sumber data", [
                      "Data demo (sintetis)", "Unggah ekspor penjualan (+ pembayaran)", "Unggah tabel fitur (CSV)"], horizontal=True)
    Xraw = None

    if sumber.startswith("Data demo"):
        if DEMO is None:
            st.warning("File `data/demo_data_sintetis.csv` tidak ditemukan.")
        else:
            Xraw = DEMO.set_index("id")
            st.caption(
                f"Data demo sintetis: {len(Xraw)} pelanggan. Tidak ada pelanggan nyata.")

    elif sumber.startswith("Unggah ekspor"):
        st.markdown("Unggah ekspor **penjualan detail** (kolom wajib: `Tgl`, `KODE PEL`, `NO INV`, `CTGR`, `TYPE`, `KELOMPOK`, `GROUP2`, `DIVISI`, `SALES`, `PENJUALAN`; "
                    "disarankan juga `PELANGGAN NPWP`, `DISC MST`, `DAERAH`) dan, bila ada, ekspor **pembayaran** (`KODE CUST`, `NOTA`, `TGL INV`, `TGL BAYAR`, `LAMA HARI`).")
        f1 = st.file_uploader(
            "Ekspor penjualan (.xlsx / .csv)", type=["xlsx", "csv"])
        f2 = st.file_uploader(
            "Ekspor pembayaran (opsional)", type=["xlsx", "csv"])
        if f1 is not None:
            try:
                with st.spinner("Membaca data penjualan (file besar bisa memakan 1–2 menit)..."):
                    S = cu.baca_penjualan(f1)
                    Bay = cu.baca_pembayaran(f2) if f2 is not None else None
                tmin, tmax = S["Tgl"].min().date(), S["Tgl"].max().date()
                st.success(
                    f"{len(S):,} baris penjualan, {S['KODE PEL'].nunique():,} pelanggan, periode {tmin} s.d. {tmax}.")
                awal_ok = (pd.Timestamp(tmin) +
                           pd.Timedelta(days=cu.RIWAYAT_HARI - 1)).date()
                if awal_ok > tmax:
                    st.error(
                        f"Data kurang dari {cu.RIWAYAT_HARI} hari; model memerlukan riwayat {cu.RIWAYAT_HARI} hari.")
                else:
                    cutoff = st.date_input(
                        f"Tanggal acuan (riwayat {cu.RIWAYAT_HARI} hari sampai tanggal ini)", value=tmax, min_value=awal_ok, max_value=tmax)
                    with st.spinner("Membangun fitur pelanggan..."):
                        Xraw = cu.bangun_dataset(
                            S, Bay, cutoff=cutoff, awal_data=tmin, akhir_data=tmax, dengan_label=False).set_index("KODE PEL")
                    if Bay is None:
                        st.warning(
                            "Data pembayaran tidak diunggah: variabel penagihan dianggap tidak ada (faktur jatuh tempo = 0).")
            except Exception as e:
                st.error(f"Gagal memproses file: {e}")

    else:
        tmpl = (DEMO if DEMO is not None else pd.DataFrame(
            columns=["id"] + KOLOM_FITUR_WAJIB))[["id"] + KOLOM_FITUR_WAJIB].head(5)
        st.download_button("Unduh contoh format (CSV)", tmpl.to_csv(
            index=False).encode("utf-8"), "contoh_fitur.csv", "text/csv")
        f = st.file_uploader("Tabel fitur (.csv)", type=["csv"])
        if f is not None:
            try:
                dfu = pd.read_csv(f)
                hilang = [c for c in KOLOM_FITUR_WAJIB if c not in dfu.columns]
                if hilang:
                    st.error("Kolom belum lengkap: " + ", ".join(hilang))
                else:
                    Xraw = dfu.set_index(
                        "id" if "id" in dfu.columns else dfu.columns[0])
            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}")

    if Xraw is not None and len(Xraw):
        hasil, kont = prediksi(Xraw)
        hasil["faktor_utama"] = faktor_utama(kont)
        tabel = Xraw[["recency_hari", "frek_hari_order"]].join(hasil).rename(columns={
            "recency_hari": "recency (hari)", "frek_hari_order": "hari order", "peluang_berhenti": "peluang berhenti"})
        tabel = tabel.sort_values("peluang berhenti", ascending=False)

        anon = st.checkbox("Anonimkan ID pelanggan pada tabel dan unduhan",
                           value=not sumber.startswith("Data demo"))
        if anon:
            peta = cu.anonimkan(tabel.index.to_series())
            tabel.index = tabel.index.map(peta)
            kont.index = kont.index.map(peta)
        tabel.index.name = "pelanggan"

        cA, cB, cC = st.columns(3)
        jml = tabel["tingkat"].value_counts()
        for kol, t in zip((cA, cB, cC), ("Tinggi", "Sedang", "Rendah")):
            kol.metric(f"Risiko {t}", int(jml.get(t, 0)))

        pilih = st.multiselect("Tampilkan tingkat risiko", [
                               "Tinggi", "Sedang", "Rendah"], default=["Tinggi", "Sedang"])
        tampil = tabel[tabel["tingkat"].isin(pilih)].copy()
        tampil["peluang berhenti"] = (
            tampil["peluang berhenti"] * 100).round(1)
        st.dataframe(tampil, height=380,
                     column_config={"peluang berhenti": st.column_config.ProgressColumn("peluang berhenti (%)", min_value=0, max_value=100, format="%.1f")})
        out = tabel.copy()
        out["peluang berhenti"] = (out["peluang berhenti"] * 100).round(1)
        st.download_button("Unduh hasil (CSV)", out.to_csv().encode(
            "utf-8"), "hasil_prediksi_churn.csv", "text/csv")

        gain = pd.DataFrame(META["gain"])
        st.caption("Pada data latih, menghubungi **10% pelanggan teratas** menangkap sekitar "
                   f"{float(gain.loc[gain.iloc[:, 0] == 10, gain.columns[3]].iloc[0]):.0f}% pelanggan yang akhirnya berhenti "
                   f"(lift {float(gain.loc[gain.iloc[:, 0] == 10, 'lift'].iloc[0]):.1f}x). Kapasitas tim sales menentukan berapa persen yang layak dihubungi.")

        st.subheader("Penjelasan per pelanggan")
        if len(tampil):
            pil = st.selectbox("Pilih pelanggan", tampil.index.tolist())
            kk = kont.loc[pil]
            c1, c2 = st.columns([1, 1.4])
            with c1:
                kartu_hasil(tabel.loc[pil, "peluang berhenti"],
                            tabel.loc[pil, "tingkat"])
                st.caption("Faktor utama: " + tabel.loc[pil, "faktor_utama"])
            with c2:
                st.pyplot(grafik_kontribusi(kk))
            st.caption(
                "Batang menunjukkan seberapa jauh tiap faktor menggeser skor dibanding pelanggan rata-rata.")
    elif Xraw is not None:
        st.warning("Tidak ada pelanggan aktif pada data ini.")


# ======================================================= SIMULASI SATU PELANGGAN
elif halaman == "Simulasi satu pelanggan":
    st.title("Simulasi satu pelanggan")
    st.caption(
        "Isi profil pelanggan, lalu lihat perkiraan risikonya. Nilai awal diambil dari median data demo.")
    med = (DEMO.median(numeric_only=True)
           if DEMO is not None else pd.Series(dtype=float))

    def g(k, d): return float(med.get(k, d))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Perilaku transaksi (90 hari terakhir)**")
        recency = st.slider("Hari sejak order terakhir", 0,
                            59, int(min(59, g("recency_hari", 5))))
        frek = st.slider("Jumlah hari order", 1, 70, int(
            min(70, g("frek_hari_order", 10))))
        nilai = st.number_input("Rata-rata nilai per order (Rp)", 50_000,
                                100_000_000, int(g("rata_nilai_order", 1_500_000)), step=50_000)
        tren = st.slider("Tren frekuensi (1,0 = sama dengan 45 hari sebelumnya)",
                         0.0, 4.0, float(min(4.0, g("tren_frek", 1.0))), 0.05)
        umur = st.slider("Lama tercatat di data (hari sejak order pertama)", 0, 400, int(
            g("umur_data_hari", 150)))
    with c2:
        st.markdown("**Profil pelanggan**")
        seg = st.selectbox("Segmen", ["RESTO / CAFE", "HOTEL", "LAINNYA"])
        kat = st.slider("Jumlah kategori produk dibeli",
                        1, 15, int(g("jml_kategori", 3)))
        prem = st.slider("Porsi produk premium (%)", 0, 100,
                         int(g("pct_premium", .7) * 100))
        tunai = st.checkbox("Mayoritas bayar tunai")
        grup = st.checkbox("Anggota grup usaha")
        vac = st.checkbox(
            "Tanpa sales penanggung jawab (VACANT / OFFICE SELLING)")
        ganti = st.checkbox("Pernah berganti sales")
    with c3:
        st.markdown("**Penagihan dan musim**")
        tdk_ar = st.checkbox(
            "Tidak ada faktur kredit yang jatuh tempo (mis. pelanggan tunai)")
        p_telat = st.slider(
            "Porsi faktur terlambat / belum lunas saat jatuh tempo (%)", 0, 100, 0, disabled=tdk_ar)
        tgl_acuan = st.date_input(
            "Tanggal acuan (untuk menghitung porsi Ramadan di 90 hari ke depan)", value=pd.Timestamp.today().date())
        ram = cu.porsi_ramadan(tgl_acuan)
        st.caption(
            f"Porsi Ramadan–Lebaran di 90 hari ke depan: {ram*100:.0f}%.")

    baris = pd.DataFrame([{
        "recency_hari": recency, "frek_hari_order": frek, "rata_nilai_order": nilai, "tren_frek": tren,
        "satu_order": int(frek == 1), "umur_data_hari": umur, "jml_kategori": kat, "pct_premium": prem / 100,
        "kelompok": seg, "is_group": int(grup), "tunai": int(tunai), "sales_vacant": int(vac), "ganti_sales": int(ganti),
        "ar_pct_telat": np.nan if tdk_ar else p_telat / 100, "musim_ramadan": ram}])
    hasil, kont = prediksi(baris)
    st.divider()
    a, b = st.columns([1, 1.4])
    with a:
        kartu_hasil(hasil.loc[0, "peluang_berhenti"], hasil.loc[0, "tingkat"])
        st.caption("Faktor utama: " + faktor_utama(kont).iloc[0])
        st.caption(
            f"Acuan: rata-rata pelanggan berhenti {META['persen_berhenti']:.1f}%. Tingkat Tinggi bila peluang ≥ {META['batas_tinggi']*100:.0f}%, Sedang ≥ {META['batas_sedang']*100:.0f}%.")
    with b:
        st.pyplot(grafik_kontribusi(kont.iloc[0]))


# ========================================================== HASIL PENELITIAN
elif halaman == "Hasil penelitian":
    st.title("Hasil penelitian")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Odds ratio (inferensi)", "Feature importance", "Kinerja dan kalibrasi", "Kestabilan"])
    with tab1:
        orr = pd.DataFrame(META["odds_ratio"])
        st.markdown("**Faktor yang berasosiasi dengan berhenti membeli.** Model inferensi: *Logistic Regression* tanpa pembobotan kelas, variabel ditetapkan a priori, "
                    "uji Wald dengan galat baku klaster per NPWP, dan koreksi uji berganda (Holm). *Odds ratio* (OR) per kenaikan 1 simpangan baku: OR > 1 berarti *odds* berhenti naik; < 1 berarti turun.")
        tampil = orr[["kelompok", "variabel", "OR per 1 SD", "CI 95% bawah", "CI 95% atas",
                      "p (klaster)", "p Holm", "dugaan arah", "arah teramati", "sig. (Holm<0,05)"]].sort_values("p (klaster)")
        st.dataframe(tampil.style.format({"OR per 1 SD": "{:.2f}", "CI 95% bawah": "{:.2f}",
                     "CI 95% atas": "{:.2f}", "p (klaster)": "{:.3f}", "p Holm": "{:.3f}"}), hide_index=True)
        p = BASE / "assets" / "forest_or.png"
        if p.exists():
            st.image(str(
                p), caption="OR per 1 simpangan baku, selang kepercayaan 95% (biru = signifikan setelah koreksi Holm)")
        st.caption("Analisis bersifat eksploratif. Asosiasi bukan sebab-akibat. Hubungan tren frekuensi dan lama tercatat dapat tidak linear (lihat notebook bagian 5).")
    with tab2:
        p = BASE / "assets" / "feature_importance.png"
        if p.exists():
            st.image(str(
                p), caption="Kiri: |log OR| model inferensi. Kanan: permutation importance model prediktif (penurunan ROC-AUC).")
        else:
            st.info("Gambar belum tersedia. Jalankan notebook bagian 12.")
    with tab3:
        m, bl = META["metrik_cv"], META["baseline_recency"]
        cols = st.columns(5)
        for kol, (k, lab) in zip(cols, [("ROC_AUC", "ROC-AUC"), ("PR_AUC", "PR-AUC"), ("Brier", "Brier score"), ("top10_capture", "Top-10% capture"), ("recall", "Recall (ambang F2)")]):
            kol.metric(lab, f"{m[k]:.3f}")
        st.caption(f"Model: {META['model_utama']}. Validasi *stratified group k-fold* per NPWP, 5 lipatan diulang 5 kali; ambang dipilih di dalam data latih. "
                   f"Baseline recency saja: ROC-AUC {bl['ROC_AUC']:.3f}, PR-AUC {bl['PR_AUC']:.3f}. Acuan acak PR-AUC = {META['pr_acuan']:.3f}.")
        for nama, judul in [("roc_pr_cm.png", None), ("kalibrasi.png", "Kalibrasi: peluang prediksi vs proporsi berhenti aktual")]:
            p = BASE / "assets" / nama
            if p.exists():
                st.image(str(p), caption=judul)
        st.subheader(
            "Nilai bisnis: bila hanya pelanggan berisiko tertinggi yang dihubungi")
        st.dataframe(pd.DataFrame(META["gain"]).style.format(
            {"% berhenti tertangkap (recall)": "{:.0f}", "precision (%)": "{:.0f}", "lift": "{:.1f}"}), hide_index=True)
    with tab4:
        st.markdown("Model dilatih pada tanggal acuan awal (31 Jan, 28 Feb, 31 Mar 2026) dan diuji pada acuan akhir (30 Jun, 31 Jul 2026) untuk **kelompok NPWP yang tidak ikut pelatihan**, "
                    "dengan celah waktu agar tidak ada kebocoran. Rata-rata 30 pembagian acak.")
        oo = pd.DataFrame(META["oot"]).T.rename(
            columns={"acuan_PR": "proporsi berhenti"})
        st.dataframe(oo.style.format("{:.3f}"))
        st.caption(
            "Kejadian di data uji sedikit (±50 per pembagian), sehingga hasil perlu dibaca sebagai kisaran, bukan angka pasti.")


# ================================================================== TENTANG
else:
    st.title("Tentang dan keterbatasan")
    st.markdown("""
**Judul penelitian:** Analisis Keputusan Pelanggan Berhenti Membeli Produk Food and Beverage Menggunakan Algoritma *Logistic Regression* (studi kasus CV. Prima Indonesia).
**Penulis:** Adji Komara Sandra, Teknik Informatika, Universitas Pamulang.

**Cara kerja singkat**
1. Fitur per pelanggan dihitung dari transaksi dan pembayaran dalam 90 hari sampai tanggal acuan (recency, frekuensi, nilai, tren, lama tercatat, segmen, penagihan, musim).
2. **Dua model terpisah:** model *inferensi* (tanpa pembobotan, galat baku klaster) untuk *odds ratio*, dan model *prediktif* (validasi berkelompok) untuk meranking pelanggan.
3. Skor dikalibrasi (*Platt scaling*) menjadi perkiraan peluang, lalu dibagi menjadi tingkat risiko berdasarkan peringkat.

**Keterbatasan**
- "Berhenti" disimpulkan dari tidak adanya order dalam 90 hari; pelanggan bisa kembali. Pindah kode atau cabang (sekitar seperlima kasus) tidak dibedakan dari berhenti sungguhan; churn sukarela dan tak sukarela tidak dapat dipisahkan.
- Satu perusahaan dan satu tahun data (hanya 7 tanggal acuan). Pengaruh musiman tidak dapat dipisahkan dari efek tanggal acuan lain.
- Hasil adalah **asosiasi statistik**, bukan sebab-akibat.
- Data pembayaran hanya mencatat faktur yang sudah dibayar; jatuh tempo 30 hari adalah asumsi. Variabel logistik (fill rate, retur), faktor eksternal, dan pesaing tidak dimasukkan.
- Lama tercatat adalah proksi (tersensor kiri pada 1 November 2025), bukan masa berlangganan sebenarnya.
- Model unggul dari baseline sederhana, tetapi sebagian besar kinerjanya berasal dari recency dan frekuensi order. Model tetap menghasilkan salah alarm, jadi dipakai untuk memprioritaskan, bukan sebagai keputusan tunggal.
- Aplikasi tidak menyimpan data yang diunggah; semuanya diproses di sesi Anda. Jangan mengunggah data sensitif ke aplikasi yang dihosting publik.
""")
