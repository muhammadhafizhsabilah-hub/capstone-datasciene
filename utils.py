import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DROP = ["order_id", "return_reason", "origin_zone_code", "product_certification", "return_requested"]
NUM = ["product_weight_kg", "account_age_months", "promised_delivery_days", "warehouse_processing_hours",
       "customer_rating", "delivery_attempts", "survey_satisfaction_score", "order_amount_hike_pct",
       "support_contact_count", "locker_distance_km", "estimated_monthly_spend_usd", "order_month", "order_dayofweek"]
CAT = ["customer_city", "customer_segment", "order_priority", "delivery_status", "package_size",
       "product_category", "order_value_band", "payment_method", "shipping_method", "preferred_contact_channel"]

def clean(df):
    """Pembersihan berbasis aturan (tidak mempelajari statistik data)."""
    d = df.drop(columns=DROP, errors="ignore").copy()
    for c in CAT:
        s = d[c].astype(str).str.strip().str.lower().replace("oct-49", "10-49")
        d[c] = s.mask(s.isin(["?", "-", "tidak diisi", "nan", "none", ""]), np.nan).astype(object)
    age = d["account_age_months"].astype(str).str.replace("months", "").str.strip()
    d["account_age_months"] = age.replace({"<1": "0.5", ">20": "21"})
    date = pd.to_datetime(d.pop("order_date"), errors="coerce")
    d["order_month"], d["order_dayofweek"] = date.dt.month, date.dt.dayofweek
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d.loc[~d["customer_rating"].between(1, 5), "customer_rating"] = np.nan
    d.loc[~d["warehouse_processing_hours"].between(0, 168), "warehouse_processing_hours"] = np.nan
    return d[NUM + CAT]

class Clipper(BaseEstimator, TransformerMixin):
    """Penanganan outlier: batas persentil 1-99 dipelajari dari data latih saja."""
    def fit(self, X, y=None):
        self.low_, self.high_ = np.nanquantile(X, 0.01, axis=0), np.nanquantile(X, 0.99, axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.low_, self.high_)
