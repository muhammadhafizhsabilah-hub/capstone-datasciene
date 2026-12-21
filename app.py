import datetime as dt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.joblib")

b = load()
opt, d, m = b["options"], b["defaults"], b["metrics"]

st.title("📦 Prediksi Pengajuan Retur Pesanan")
st.caption(f"Model: {b['name']} (hasil tuning) dengan preprocessing di dalam Pipeline")
for col, k in zip(st.columns(4), ["Accuracy", "Precision", "Recall", "F1"]):
    col.metric(f"{k} (data uji)", f"{m[k]:.3f}")

# nama kolom: (label, min, maks)
NUMS = {
    "support_contact_count": ("Jumlah kontak ke layanan dukungan", 0, 10),
    "survey_satisfaction_score": ("Skor kepuasan survei", 1.0, 10.0),
    "order_amount_hike_pct": ("Kenaikan nilai pesanan (%)", 11.0, 30.0),
    "customer_rating": ("Rating pelanggan", 1, 5),
    "product_weight_kg": ("Berat produk (kg)", 0.1, 300.0),
    "account_age_months": ("Usia akun (bulan, 21 = lebih dari 20)", 0.5, 21.0),
    "promised_delivery_days": ("Estimasi pengiriman (hari)", 1, 15),
    "warehouse_processing_hours": ("Lama proses gudang (jam)", 0.0, 168.0),
    "delivery_attempts": ("Jumlah percobaan pengiriman", 1, 3),
    "locker_distance_km": ("Jarak ke loker (km)", 0.0, 40.0),
    "estimated_monthly_spend_usd": ("Belanja bulanan (USD)", 0.0, 1000.0),
}
with st.form("input"):
    row, cols = {}, st.columns(3)
    for i, (k, (label, lo, hi)) in enumerate(NUMS.items()):
        kind = type(lo)
        row[k] = cols[i % 3].number_input(label, lo, hi, min(max(kind(d[k]), lo), hi))
    for i, (k, values) in enumerate(opt.items(), start=len(NUMS)):
        row[k] = cols[i % 3].selectbox(k.replace("_", " ").title(), values, index=values.index(d[k]),
                                       format_func=str.title)
    row["order_date"] = str(cols[0].date_input("Tanggal pesanan", dt.date(2026, 12, 1)))
    go = st.form_submit_button("Prediksi", type="primary")

if go:
    X = pd.DataFrame([row])
    p = b["model"].predict_proba(X)[0, 1]
    if b["model"].predict(X)[0] == 1:
        st.error(f"⚠️ Pesanan BERPOTENSI diajukan retur (probabilitas {p:.1%})")
    else:
        st.success(f"✅ Pesanan diperkirakan TIDAK diajukan retur (probabilitas retur {p:.1%})")
    st.progress(float(p))

st.subheader("Fitur paling berpengaruh")
st.bar_chart(pd.Series(b["importance"], name="Permutation importance"), horizontal=True)
with st.expander("Penjelasan"):
    st.write("Kolom return_reason tidak dipakai karena baru tersedia setelah retur diajukan (data leakage). "
             "Hasil prediksi adalah alat bantu keputusan, bukan kepastian.")
