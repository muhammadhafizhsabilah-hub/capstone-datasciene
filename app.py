import datetime as dt
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")
st.markdown("""<style>
.block-container{max-width:1080px;padding-top:3.5rem}
.head{background:#17233B;color:#fff;padding:1.6rem 1.8rem;border-radius:12px;border-bottom:6px dashed #E0A43A}
.head h1{color:#fff;font-size:2rem;margin:0;padding:0}
.head p{margin:.4rem 0 0;color:#D5DDEC}
.label{background:#fff;border:2px solid;border-radius:6px;padding:1.2rem 1.5rem;margin:1rem 0}
.label b{font-size:1.5rem;display:block}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    return joblib.load("model.joblib")

b = load()
opt, d, m = b["options"], b["defaults"], b["metrics"]

# nama kolom: (label, min, maks)
F = {
 "support_contact_count": ("Kontak ke layanan dukungan", 0, 10),
 "survey_satisfaction_score": ("Skor kepuasan survei (1–10)", 1.0, 10.0),
 "order_amount_hike_pct": ("Kenaikan nilai pesanan (%)", 11.0, 30.0),
 "customer_rating": ("Rating pelanggan (1–5)", 1, 5),
 "account_age_months": ("Usia akun (bulan, 21 = di atas 20)", 0.5, 21.0),
 "estimated_monthly_spend_usd": ("Belanja bulanan (USD)", 0.0, 1000.0),
 "product_weight_kg": ("Berat produk (kg)", 0.1, 300.0),
 "promised_delivery_days": ("Estimasi pengiriman (hari)", 1, 15),
 "warehouse_processing_hours": ("Proses gudang (jam)", 0.0, 168.0),
 "delivery_attempts": ("Percobaan pengiriman", 1, 3),
 "locker_distance_km": ("Jarak ke loker (km)", 0.0, 40.0),
 "customer_city": "Kota pelanggan", "customer_segment": "Segmen pelanggan",
 "preferred_contact_channel": "Saluran komunikasi", "product_category": "Kategori produk",
 "order_value_band": "Rentang nilai pesanan", "payment_method": "Metode pembayaran",
 "order_priority": "Prioritas pesanan", "package_size": "Ukuran paket",
 "shipping_method": "Metode pengiriman", "delivery_status": "Status pengiriman",
}
GROUPS = {
 "Pelanggan": ["support_contact_count", "survey_satisfaction_score", "customer_rating", "account_age_months",
               "estimated_monthly_spend_usd", "customer_segment", "customer_city", "preferred_contact_channel"],
 "Pesanan": ["product_category", "order_amount_hike_pct", "order_value_band", "payment_method",
             "order_priority", "product_weight_kg", "package_size"],
 "Pengiriman": ["shipping_method", "delivery_status", "promised_delivery_days",
                "warehouse_processing_hours", "delivery_attempts", "locker_distance_km"],
}

st.markdown('<div class="head"><h1>📦 Prediksi Retur Pesanan</h1>'
            '<p>Isi data pesanan untuk memperkirakan apakah pelanggan akan mengajukan retur.</p></div>',
            unsafe_allow_html=True)
predict, perf, about = st.tabs(["Prediksi", "Performa model", "Tentang"])

with predict:
    with st.form("input"):
        row = {}
        for tab, (name, keys) in zip(st.tabs(list(GROUPS)), GROUPS.items()):
            with tab:
                cols = st.columns(2)
                for i, k in enumerate(keys):
                    box = cols[i % 2]
                    if k in opt:
                        row[k] = box.selectbox(F[k], opt[k], index=opt[k].index(d[k]), format_func=str.title)
                    else:
                        label, lo, hi = F[k]
                        row[k] = box.number_input(label, lo, hi, min(max(type(lo)(d[k]), lo), hi))
                if name == "Pesanan":
                    row["order_date"] = str(cols[1].date_input("Tanggal pesanan", dt.date(2026, 12, 1)))
        go = st.form_submit_button("Prediksi retur", type="primary", use_container_width=True)
    if go:
        X = pd.DataFrame([row])
        p = b["model"].predict_proba(X)[0, 1]
        retur = b["model"].predict(X)[0] == 1
        color, title, tip = (("#C23B2E", "Berpotensi diretur", "Periksa pesanan dan hubungi pelanggan lebih awal.")
                             if retur else ("#1D7A4F", "Diperkirakan tidak diretur", "Proses pesanan seperti biasa."))
        st.markdown(f'<div class="label" style="border-color:{color}"><b style="color:{color}">{title}</b>'
                    f'Probabilitas retur {p:.1%}. {tip}</div>', unsafe_allow_html=True)
        st.progress(float(p))

with perf:
    for col, k in zip(st.columns(4), ["Accuracy", "Precision", "Recall", "F1"]):
        col.metric(k, f"{m[k]:.1%}")
    st.subheader("Fitur paling berpengaruh")
    imp = pd.Series(b["importance"]).rename(index=lambda k: F[k][0] if isinstance(F.get(k), tuple) else F.get(k, "Tanggal pesanan"))
    st.bar_chart(imp, horizontal=True, height=380)

with about:
    st.write(f"Model {b['name']} hasil tuning. Preprocessing tersimpan dalam satu Pipeline. "
             "Kolom return_reason tidak dipakai karena baru ada setelah retur diajukan. "
             "Hasil prediksi adalah alat bantu, bukan kepastian.")
    st.write("Muhammad Hafizh Sabilah, A12.2023.07079, Sistem Informasi, Fakultas Teknologi Cerdas, BK-DS-07")
    nb = Path("Capstone_Retur_Ecommerce.ipynb")
    if nb.exists():
        st.download_button("Unduh notebook (.ipynb)", nb.read_bytes(), nb.name)
