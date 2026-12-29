"""
churn_utils.py  (versi 2 - sesuai lembar revisi dosen pembimbing)
Fungsi bersama untuk notebook dan aplikasi Streamlit:
analisis keputusan pelanggan berhenti membeli (churn non-kontraktual) produk F&B
dengan Logistic Regression - studi kasus CV. Prima Indonesia.

Desain data (perbaikan butir 19, 20, 22, 23, 26):
- 1 baris = 1 pelanggan (KODE PEL) pada 1 tanggal acuan (cutoff). Beberapa tanggal
  acuan bulanan ditumpuk (pooled); pelanggan yang sama dapat muncul berulang,
  sehingga validasi memakai kelompok NPWP (group k-fold) dan galat baku klaster.
- Periode RIWAYAT tetap RIWAYAT_HARI (90 hari) di semua tanggal acuan.
- Periode TUNGGU tetap N hari setelah tanggal acuan:
  churn = 1 bila TIDAK ADA order pada (cutoff, cutoff + N].
- Pelanggan aktif = minimal 1 hari order dalam AKTIF_HARI (60) hari terakhir.
  (definisi 'aktif' berbeda dari 'ambang churn' N)
- Variabel penagihan dibentuk sebagai potret per tanggal acuan (as-of), memakai
  faktur yang sudah JATUH TEMPO pada tanggal acuan, bukan hanya yang sudah dibayar.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------- konstanta
AWAL_DATA = "2025-11-01"
AKHIR_DATA = "2026-10-31"
RIWAYAT_HARI = 90
AKTIF_HARI = 60
JATUH_TEMPO_HARI = 30          # asumsi: jatuh tempo = tanggal faktur + 30 hari (konfirmasi ke perusahaan)
AMBANG_UTAMA = 90

# Tanggal acuan bulanan. Riwayat 90 hari -> acuan paling awal 31 Jan 2026.
# Tunggu 90 hari -> acuan paling akhir 31 Jul 2026 (31 Jul + 90 hari = 29 Okt <= 31 Okt).
ACUAN_UTAMA = ["2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30", "2026-05-31", "2026-06-30", "2026-07-31"]

# Periode Ramadan + sepekan sesudah Idulfitri (kalender diketahui lebih dulu, bukan kebocoran).
# Tanggal bersifat pendekatan: periksa kembali dengan kalender resmi sebelum dikutip di skripsi.
RAMADAN_LEBARAN = [("2026-02-18", "2026-03-28"), ("2027-02-08", "2027-03-17")]

KOLOM_PENJUALAN = ["Tgl", "KODE PEL", "PELANGGAN NPWP", "NO INV", "CTGR", "TYPE", "KELOMPOK",
                   "GROUP2", "DIVISI", "SALES", "PENJUALAN", "DISC MST", "DAERAH"]
KOLOM_BAYAR = ["KODE CUST", "NOTA", "TGL INV", "TGL BAYAR", "LAMA HARI"]

# Variabel model (a priori, dikelompokkan menurut dasar teori). Format:
# kode: (nama, penjelasan, dugaan arah, kelompok)
FITUR_INFO = {
    "recency_hari": ("Recency (hari)", "Hari sejak order terakhir sampai tanggal acuan", "+", "A. Perilaku pembelian"),
    "log_frek_order": ("Frekuensi order (log)", "log(1 + jumlah hari order dalam 90 hari riwayat)", "-", "A. Perilaku pembelian"),
    "log_nilai_per_order": ("Nilai per order (log)", "log(1 + rata-rata nilai penjualan per hari order)", "-", "A. Perilaku pembelian"),
    "tren_frek": ("Tren frekuensi", "Order 45 hari terakhir dibanding 45 hari sebelumnya", "-", "A. Perilaku pembelian"),
    "satu_order": ("Hanya satu order", "1 jika hanya punya satu hari order di periode riwayat", "+", "A. Perilaku pembelian"),
    "log_umur_data": ("Lama tercatat (log hari)", "log(1 + hari sejak order pertama di data) - proksi masa berlangganan", "-", "B. Hubungan pelanggan"),
    "is_group": ("Anggota grup", "1 jika pelanggan bagian dari grup usaha", "-", "B. Hubungan pelanggan"),
    "sales_vacant": ("Tanpa sales penanggung jawab", "1 jika sales terakhir VACANT / OFFICE SELLING", "+", "B. Hubungan pelanggan"),
    "ganti_sales": ("Pernah ganti sales", "1 jika lebih dari satu sales di periode riwayat", "+", "B. Hubungan pelanggan"),
    "log_jml_kategori": ("Jumlah kategori (log)", "log(1 + jumlah kategori produk yang dibeli)", "-", "C. Produk"),
    "pct_premium": ("Porsi produk premium", "Proporsi baris transaksi bertipe PREMIUM", "?", "C. Produk"),
    "tunai": ("Bayar tunai", "1 jika > 50% transaksi memakai DIVISI TUNAI", "+", "D. Kredit dan penagihan"),
    "ar_pct_telat": ("% faktur terlambat bayar", "Proporsi faktur jatuh tempo yang dibayar setelah jatuh tempo / belum lunas (potret per tanggal acuan)", "+", "D. Kredit dan penagihan"),
    "ar_tidak_ada": ("Tanpa faktur jatuh tempo", "1 jika tidak ada faktur kredit yang jatuh tempo di periode riwayat", "?", "D. Kredit dan penagihan"),
    "hotel": ("Segmen hotel", "1 jika KELOMPOK = HOTEL (pembanding: resto/kafe & lainnya)", "?", "E. Segmen dan musim"),
    "musim_ramadan": ("Porsi Ramadan di periode tunggu", "Porsi hari periode tunggu yang jatuh pada Ramadan-Lebaran (kontrol musiman)", "?", "E. Segmen dan musim"),
}
FITUR = list(FITUR_INFO)
# kolom biner (untuk SMOTENC dan standardisasi)
FITUR_BINER = ["satu_order", "is_group", "sales_vacant", "ganti_sales", "tunai", "ar_tidak_ada", "hotel"]


# ------------------------------------------------------------------ loader
def _baca(sumber, **kw):
    nama = getattr(sumber, "name", str(sumber)).lower()
    if nama.endswith(".csv"):
        return pd.read_csv(sumber, **kw)
    return pd.read_excel(sumber, **kw)


def baca_penjualan(sumber):
    """Baca ekspor penjualan (xlsx/csv). Mengembalikan DataFrame bersih."""
    df = _baca(sumber)
    df.columns = [str(c).strip() for c in df.columns]
    wajib = ["Tgl", "KODE PEL", "NO INV", "CTGR", "TYPE", "KELOMPOK", "GROUP2", "DIVISI", "SALES", "PENJUALAN"]
    hilang = [c for c in wajib if c not in df.columns]
    if hilang:
        raise ValueError("Kolom penjualan tidak ditemukan: " + ", ".join(hilang))
    for c, isi in [("DISC MST", 0), ("PELANGGAN NPWP", None), ("DAERAH", "TIDAK ADA")]:
        if c not in df.columns:
            df[c] = isi
    df["Tgl"] = pd.to_datetime(df["Tgl"], errors="coerce")
    df = df.dropna(subset=["Tgl", "KODE PEL"])
    for c in ["PENJUALAN", "DISC MST"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    # grup = NPWP; bila NPWP kosong, kode pelanggan dianggap grup tersendiri
    df["PELANGGAN NPWP"] = df["PELANGGAN NPWP"].astype("object").where(df["PELANGGAN NPWP"].notna(), None)
    df["PELANGGAN NPWP"] = df["PELANGGAN NPWP"].fillna(df["KODE PEL"]).astype(str).str.strip()
    return df[KOLOM_PENJUALAN].copy()


def baca_pembayaran(sumber):
    """Baca ekspor pembayaran (xlsx/csv). Hanya kolom yang dipakai."""
    df = _baca(sumber)
    df.columns = [str(c).strip() for c in df.columns]
    hilang = [c for c in KOLOM_BAYAR if c not in df.columns]
    if hilang:
        raise ValueError("Kolom pembayaran tidak ditemukan: " + ", ".join(hilang))
    for c in ["TGL INV", "TGL BAYAR"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["LAMA HARI"] = pd.to_numeric(df["LAMA HARI"], errors="coerce")
    return df[KOLOM_BAYAR].dropna(subset=["TGL BAYAR", "TGL INV"]).copy()


# ---------------------------------------------------------------- musiman
def porsi_ramadan(cutoff, tunggu_hari=AMBANG_UTAMA):
    """Porsi hari pada (cutoff, cutoff + tunggu] yang jatuh di Ramadan-Lebaran."""
    awal = pd.Timestamp(cutoff) + pd.Timedelta(days=1)
    akhir = pd.Timestamp(cutoff) + pd.Timedelta(days=tunggu_hari)
    hari = pd.date_range(awal, akhir)
    dalam = np.zeros(len(hari), dtype=bool)
    for a, b in RAMADAN_LEBARAN:
        dalam |= (hari >= pd.Timestamp(a)) & (hari <= pd.Timestamp(b))
    return float(dalam.mean())


# ------------------------------------------------------------ bangun dataset
def bangun_dataset(sales, bayar=None, cutoff="2026-04-30", awal_data=AWAL_DATA, akhir_data=AKHIR_DATA,
                   riwayat_hari=RIWAYAT_HARI, aktif_hari=AKTIF_HARI, tunggu_hari=AMBANG_UTAMA,
                   dengan_label=True, jatuh_tempo=JATUH_TEMPO_HARI):
    """Satu baris = satu pelanggan aktif pada satu tanggal acuan.

    dengan_label=False -> tanpa label (untuk memprediksi pelanggan saat ini).
    bayar=None         -> variabel penagihan dikosongkan.
    Kolom label: churn_60/90/120 (NaN bila periode tunggu melewati akhir data),
    churn_grup_{tunggu} (churn pada tingkat NPWP; menyaring 'churn semu' akibat pindah kode).
    """
    cutoff, awal_data, akhir_data = pd.Timestamp(cutoff), pd.Timestamp(awal_data), pd.Timestamp(akhir_data)
    ws = cutoff - pd.Timedelta(days=riwayat_hari)              # periode riwayat = (ws, cutoff]
    if ws < awal_data - pd.Timedelta(days=1):
        raise ValueError(f"Riwayat {riwayat_hari} hari belum penuh pada {cutoff:%d %b %Y} "
                         f"(data mulai {awal_data:%d %b %Y}). Gunakan tanggal acuan >= "
                         f"{(awal_data + pd.Timedelta(days=riwayat_hari-1)):%d %b %Y}.")
    S = sales.copy()
    S["Tgl"] = pd.to_datetime(S["Tgl"])
    S = S[S["Tgl"] <= akhir_data]
    pra = S[S["Tgl"] <= cutoff]                                 # semua data s.d. acuan (untuk umur pelanggan)
    s = pra[pra["Tgl"] > ws]

    hari = (s.groupby(["KODE PEL", "Tgl"])
              .agg(nilai=("PENJUALAN", "sum"), disc=("DISC MST", "sum")).reset_index()
              .sort_values(["KODE PEL", "Tgl"]))
    hari["gap"] = hari.groupby("KODE PEL")["Tgl"].diff().dt.days
    aktif = hari.loc[hari["Tgl"] > cutoff - pd.Timedelta(days=aktif_hari), "KODE PEL"].unique()
    hari = hari[hari["KODE PEL"].isin(aktif)]
    s = s[s["KODE PEL"].isin(aktif)]
    if hari.empty:
        raise ValueError("Tidak ada pelanggan aktif pada tanggal acuan ini.")
    inv = (s.assign(b=s["Tgl"].dt.to_period("M"))[["KODE PEL", "b", "NO INV"]]
             .drop_duplicates().groupby("KODE PEL").size())

    g = hari.groupby("KODE PEL")
    X = pd.DataFrame({"recency_hari": (cutoff - g["Tgl"].max()).dt.days,
                      "frek_hari_order": g.size(), "jml_invoice": inv,
                      "total_nilai": g["nilai"].sum(), "gap_rata2": g["gap"].mean()})
    X["rata_nilai_order"] = X["total_nilai"] / X["frek_hari_order"]
    X["rasio_recency_gap"] = X["recency_hari"] / X["gap_rata2"]
    X["pct_diskon"] = g["disc"].sum() / X["total_nilai"].replace(0, np.nan)
    X["satu_order"] = (X["frek_hari_order"] == 1).astype(int)

    # umur tercatat (proksi masa berlangganan): hari sejak order pertama di data s.d. acuan
    pertama = pra.groupby("KODE PEL")["Tgl"].min()
    X["umur_data_hari"] = (cutoff - pertama.reindex(X.index)).dt.days

    # tren: 45 hari terakhir vs 45 hari sebelumnya (dua separuh sama panjang)
    t_split = cutoff - pd.Timedelta(days=riwayat_hari // 2)
    n_baru = hari[hari["Tgl"] > t_split].groupby("KODE PEL").size().reindex(X.index).fillna(0)
    n_lama = hari[hari["Tgl"] <= t_split].groupby("KODE PEL").size().reindex(X.index).fillna(0)
    X["tren_frek"] = np.where(n_lama > 0, n_baru / n_lama.replace(0, np.nan), np.nan)
    X["n_order_separuh_awal"] = n_lama

    gs = s.groupby("KODE PEL")
    X["jml_kategori"] = gs["CTGR"].nunique()
    X["pct_premium"] = s.assign(p=s["TYPE"].eq("PREMIUM")).groupby("KODE PEL")["p"].mean()
    ter = s.sort_values("Tgl").groupby("KODE PEL").last()
    X["kelompok"] = ter["KELOMPOK"].replace({"INSTANSI": "LAINNYA", "---": "LAINNYA"})
    X["daerah"] = ter["DAERAH"]
    X["grup"] = ter["PELANGGAN NPWP"]
    X["is_group"] = ter["GROUP2"].ne("NON GROUP").astype(int)
    X["tunai"] = (s.assign(t=s["DIVISI"].eq("TUNAI")).groupby("KODE PEL")["t"].mean() > 0.5).astype(int)
    X["sales_vacant"] = ter["SALES"].isin(["VACANT", "OFFICE SELLING"]).astype(int)
    X["ganti_sales"] = (gs["SALES"].nunique() > 1).astype(int)

    # ---- variabel penagihan: potret per tanggal acuan (tidak bias sensor)
    # Faktur diterbitkan di periode riwayat dan SUDAH JATUH TEMPO pada tanggal acuan.
    # Faktur yang baru dibayar setelah tanggal acuan tetap dihitung (terlambat/belum lunas
    # pada tanggal acuan), sehingga pembayar lambat tidak hilang dari data.
    X["ar_n_jatuh_tempo"], X["ar_pct_telat"], X["ar_rata_telat_hari"] = 0.0, np.nan, np.nan
    if bayar is not None and len(bayar):
        B = bayar[bayar["NOTA"].isin(["CR", "INV"]) & (bayar["TGL INV"] > ws) & (bayar["TGL INV"] <= cutoff)].copy()
        B["jt"] = B["TGL INV"] + pd.Timedelta(days=jatuh_tempo)
        B = B[B["jt"] <= cutoff]
        B["telat"] = (B["TGL BAYAR"] > B["jt"]).astype(int)
        B["hari_telat"] = (B["TGL BAYAR"].clip(upper=cutoff) - B["jt"]).dt.days.clip(lower=0)
        gb = B.groupby("KODE CUST")
        X["ar_n_jatuh_tempo"] = gb.size().reindex(X.index).fillna(0)
        X["ar_pct_telat"] = gb["telat"].mean().reindex(X.index)
        X["ar_rata_telat_hari"] = gb["hari_telat"].mean().reindex(X.index)

    X["musim_ramadan"] = porsi_ramadan(cutoff, tunggu_hari)

    # ---- label: tidak ada order pada (cutoff, cutoff + N]
    if dengan_label:
        masa = S[S["Tgl"] > cutoff]
        # kode -> grup untuk label tingkat NPWP
        kode_grup = X["grup"]
        for n in (60, 90, 120):
            batas = cutoff + pd.Timedelta(days=n)
            if batas > akhir_data:
                X[f"churn_{n}"] = np.nan
                continue
            order = masa[masa["Tgl"] <= batas]
            ada = set(order["KODE PEL"].unique())
            X[f"churn_{n}"] = (~X.index.isin(ada)).astype(float)
        batas = cutoff + pd.Timedelta(days=tunggu_hari)
        if batas <= akhir_data:
            o = masa[masa["Tgl"] <= batas]
            grup_ada = set(o["PELANGGAN NPWP"].unique())
            X["churn_grup"] = (~kode_grup.isin(grup_ada)).astype(float)
        else:
            X["churn_grup"] = np.nan
    X["cutoff"] = cutoff
    X.index.name = "KODE PEL"
    return X.reset_index()


def bangun_pooled(sales, bayar, acuan=ACUAN_UTAMA, **kw):
    """Tumpuk beberapa tanggal acuan menjadi satu dataset (pooled)."""
    bagian = [bangun_dataset(sales, bayar, cutoff=d, **kw) for d in acuan]
    return pd.concat(bagian, ignore_index=True)


# ------------------------------------------------------------- pra-pemrosesan
class FiturPreprocessor(BaseEstimator, TransformerMixin):
    """Mengubah dataset mentah menjadi matriks fitur model.
    Median dan batas winsorizing (persentil 99) DIPELAJARI dari data latih saja;
    dipakai di dalam pipeline sehingga ikut di-fit ulang di setiap lipatan."""

    def fit(self, X, y=None):
        self.cap_tren_ = float(X["tren_frek"].fillna(1.0).quantile(0.99))
        self.cap_telat_ = float(X["ar_pct_telat"].dropna().quantile(0.99)) if X["ar_pct_telat"].notna().any() else 1.0
        self.cap_nilai_ = float(X["rata_nilai_order"].quantile(0.99))
        return self

    def transform(self, X):
        D = pd.DataFrame(index=X.index)
        D["recency_hari"] = X["recency_hari"].astype(float)
        D["log_frek_order"] = np.log1p(X["frek_hari_order"])
        D["log_nilai_per_order"] = np.log1p(X["rata_nilai_order"].clip(upper=self.cap_nilai_))
        D["tren_frek"] = X["tren_frek"].fillna(1.0).clip(upper=self.cap_tren_)
        D["satu_order"] = X["satu_order"]
        D["log_umur_data"] = np.log1p(X["umur_data_hari"])
        D["is_group"], D["sales_vacant"], D["ganti_sales"] = X["is_group"], X["sales_vacant"], X["ganti_sales"]
        D["log_jml_kategori"] = np.log1p(X["jml_kategori"])
        D["pct_premium"] = X["pct_premium"].fillna(0)
        D["tunai"] = X["tunai"]
        D["ar_pct_telat"] = X["ar_pct_telat"].fillna(0.0).clip(upper=self.cap_telat_)
        D["ar_tidak_ada"] = X["ar_pct_telat"].isna().astype(int)
        D["hotel"] = (X["kelompok"] == "HOTEL").astype(int)
        D["musim_ramadan"] = X["musim_ramadan"]
        return D[FITUR].astype(float)


def anonimkan(kode, prefix="PLG"):
    """Ganti kode dengan ID acak-berurut (PLG-0001, ...)."""
    kode = pd.Series(list(pd.unique(kode)))
    acak = kode.sample(frac=1, random_state=7).reset_index(drop=True)
    return {k: f"{prefix}-{i+1:04d}" for i, k in enumerate(acak)}


# ---------------------------------------------------------- model prediktif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def model_lr(kolom=None, class_weight=None, smote=False, C=1.0, seed=42):
    """Pipeline prediktif: pra-pemrosesan -> (SMOTENC) -> standardisasi -> Logistic Regression.
    Seluruh langkah belajar dari data latih saja (aman untuk validasi silang)."""
    kolom = list(kolom or FITUR)
    pilih = _PilihKolom(kolom)
    langkah = [("pra", FiturPreprocessor()), ("pilih", pilih)]
    lr = LogisticRegression(max_iter=5000, class_weight=class_weight, C=C)
    if smote:
        from imblearn.over_sampling import SMOTENC
        from imblearn.pipeline import Pipeline as ImbPipeline
        idx = [i for i, c in enumerate(kolom) if c in FITUR_BINER]
        return ImbPipeline(langkah + [("smote", SMOTENC(categorical_features=idx, random_state=seed)),
                                      ("sk", StandardScaler()), ("lr", lr)])
    return Pipeline(langkah + [("sk", StandardScaler()), ("lr", lr)])


class _PilihKolom(BaseEstimator, TransformerMixin):
    def __init__(self, kolom=None):
        self.kolom = kolom

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.kolom)] if self.kolom else X


def kontribusi(model, X_mentah):
    """Kontribusi tiap variabel pada skor (koefisien x nilai terstandar) untuk pipeline model_lr."""
    D = model.named_steps["pra"].transform(X_mentah)
    D = model.named_steps["pilih"].transform(D)
    Z = model.named_steps["sk"].transform(D)
    return pd.DataFrame(Z * model.named_steps["lr"].coef_[0], columns=D.columns, index=D.index)
