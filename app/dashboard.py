"""
Şarj İstasyonu Arıza ve Bakım İhtiyacı Tahmin Paneli
Adım 4: Streamlit Operatör Arayüzü
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="EV Şarj İstasyonu Kestirimci Bakım Paneli",
    page_icon="⚡",
    layout="wide",
)

DATA_PATH = Path("data/raw/ev_charging_stations_data.csv")
RF_MODEL_PATH = Path("models/rf_fault_model.joblib")
ISO_MODEL_PATH = Path("models/iso_anomaly_model.joblib")
METRICS_PATH = Path("reports/metrics.json")

FEATURE_COLS = [
    "charger_type",
    "location_zone",
    "connector_temp_c",
    "session_interruption_rate",
    "grid_voltage_fluctuation_pct",
    "daily_usage_count",
    "operating_hours",
]

NUMERIC_COLS = [
    "connector_temp_c",
    "session_interruption_rate",
    "grid_voltage_fluctuation_pct",
    "daily_usage_count",
    "operating_hours",
]

ACTION_MAP = {
    "Asiri_Isinma": "Konektör ve soğutma fanı acil kontrolü, geçici güç kısıtlaması",
    "Baglanti_Kopmasi": "Haberleşme modülü/OCPP log incelemesi ve soket kilidi kontrolü",
    "Guc_Dususu": "Şebeke faz gerilimi ve güç modülü (IGBT/redresör) testi",
    "Normal": "Rutin periyodik izleme",
}


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_resource
def load_models():
    rf_model = joblib.load(RF_MODEL_PATH)
    iso_model = joblib.load(ISO_MODEL_PATH)
    return rf_model, iso_model


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def get_priority_label(risk_pct: float, temp: float) -> str:
    if risk_pct >= 70 or (risk_pct >= 50 and temp >= 80):
        return "Kritik"
    if risk_pct >= 45:
        return "Yüksek"
    if risk_pct >= 25:
        return "Orta"
    return "Düşük"


# Veri ve modelleri yükle
if not DATA_PATH.exists() or not RF_MODEL_PATH.exists():
    st.error("Veri seti veya eğitilmiş modeller bulunamadı. Önce veri üretim ve eğitim betiklerini çalıştırın.")
    st.stop()

df = load_data()
rf_model, iso_model = load_models()
metrics = load_metrics()

# Her istasyonun en güncel (son gün) kaydını al ve modelle skorla
latest_date = df["timestamp"].max()
latest_df = df[df["timestamp"] == latest_date].copy().reset_index(drop=True)

probs = rf_model.predict_proba(latest_df[FEATURE_COLS])
classes = list(rf_model.classes_)
normal_idx = classes.index("Normal")

latest_df["tahmini_ariza"] = rf_model.predict(latest_df[FEATURE_COLS])
latest_df["ariza_riski_pct"] = np.round((1.0 - probs[:, normal_idx]) * 100, 1)
iso_preds = iso_model.predict(latest_df[NUMERIC_COLS])
latest_df["anomali_durumu"] = np.where(iso_preds == -1, "Anomali", "Normal")
latest_df["bakim_onceligi"] = [
    get_priority_label(r, t)
    for r, t in zip(latest_df["ariza_riski_pct"], latest_df["connector_temp_c"])
]
latest_df["onerilen_aksiyon"] = latest_df["tahmini_ariza"].map(ACTION_MAP)

# Üst Başlık
st.title("⚡ EV Şarj İstasyonu Arıza ve Kestirimci Bakım Paneli")
st.caption(f"Son Telemetri Tarihi: {latest_date.strftime('%d.%m.%Y')} | Toplam İzlenen Ünite: {len(latest_df)}")

# Üst KPI Kartları
kritik_sayisi = int((latest_df["bakim_onceligi"] == "Kritik").sum())
yuksek_sayisi = int((latest_df["bakim_onceligi"] == "Yüksek").sum())
anomali_sayisi = int((latest_df["anomali_durumu"] == "Anomali").sum())
ort_risk = float(latest_df["ariza_riski_pct"].mean())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Kritik Öncelikli Ünite", kritik_sayisi)
c2.metric("Yüksek Riskli Ünite", yuksek_sayisi)
c3.metric("Anomali Tespit Edilen", anomali_sayisi)
c4.metric("Filo Ortalama Riski", f"%{ort_risk:.1f}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "🚨 Uyarılar ve Sağlık Listesi",
    "🛠️ Bakım Öncelik Sırası",
    "📈 İstasyon Arıza Geçmişi",
    "🎛️ Canlı Simülasyon & Model Metrikleri",
])

# SEKME 1: Uyarı Kartları ve Sağlık Listesi
with tab1:
    st.subheader("Yüksek Riskli Üniteler İçin Uyarı Kartları")
    risky_df = latest_df[latest_df["bakim_onceligi"].isin(["Kritik", "Yüksek"])].sort_values(
        "ariza_riski_pct", ascending=False
    )

    if risky_df.empty:
        st.success("Şu anda kritik veya yüksek riskli şarj istasyonu bulunmuyor.")
    else:
        cols = st.columns(3)
        for idx, (_, row) in enumerate(risky_df.iterrows()):
            with cols[idx % 3]:
                box_fn = st.error if row["bakim_onceligi"] == "Kritik" else st.warning
                box_fn(
                    f"**{row['station_id']}** ({row['charger_type']} - {row['location_zone']})\n\n"
                    f"- **Tahmin:** {row['tahmini_ariza']} | **Risk:** %{row['ariza_riski_pct']}\n"
                    f"- **Sıcaklık:** {row['connector_temp_c']} °C | **Kesinti:** %{row['session_interruption_rate']*100:.1f}\n"
                    f"- **Aksiyon:** {row['onerilen_aksiyon']}"
                )

    st.subheader("Tüm İstasyonların Güncel Sağlık Durumu")
    zone_filter = st.multiselect(
        "Bölgeye Göre Filtrele",
        options=sorted(latest_df["location_zone"].unique()),
        default=sorted(latest_df["location_zone"].unique()),
    )
    filtered_df = latest_df[latest_df["location_zone"].isin(zone_filter)].sort_values(
        "ariza_riski_pct", ascending=False
    )

    display_cols = [
        "station_id",
        "charger_type",
        "location_zone",
        "bakim_onceligi",
        "tahmini_ariza",
        "ariza_riski_pct",
        "anomali_durumu",
        "connector_temp_c",
        "session_interruption_rate",
        "grid_voltage_fluctuation_pct",
    ]
    st.dataframe(filtered_df[display_cols], use_container_width=True, hide_index=True)

# SEKME 2: Bakım Öncelik Sırası
with tab2:
    st.subheader("Önerilen Bakım Öncelik Sırası")
    priority_df = latest_df.sort_values(
        ["ariza_riski_pct", "connector_temp_c"], ascending=[False, False]
    ).reset_index(drop=True)
    priority_df.index = priority_df.index + 1
    priority_df.index.name = "Sıra"

    fig_bar = px.bar(
        priority_df.head(15),
        x="station_id",
        y="ariza_riski_pct",
        color="bakim_onceligi",
        color_discrete_map={
            "Kritik": "#d62728",
            "Yüksek": "#ff7f0e",
            "Orta": "#f1c40f",
            "Düşük": "#2ca02c",
        },
        title="En Yüksek Riskli İlk 15 İstasyon",
        labels={"station_id": "İstasyon", "ariza_riski_pct": "Arıza Riski (%)", "bakim_onceligi": "Öncelik"},
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.dataframe(
        priority_df[
            [
                "station_id",
                "location_zone",
                "bakim_onceligi",
                "ariza_riski_pct",
                "tahmini_ariza",
                "onerilen_aksiyon",
            ]
        ],
        use_container_width=True,
    )

# SEKME 3: İstasyon Detay & Arıza Geçmişi
with tab3:
    selected_station = st.selectbox("İncelemek İstediğiniz İstasyonu Seçin", sorted(df["station_id"].unique()))
    st_hist = df[df["station_id"] == selected_station].sort_values("timestamp")

    col_a, col_b = st.columns(2)
    with col_a:
        fig_temp = px.line(
            st_hist,
            x="timestamp",
            y="connector_temp_c",
            title=f"{selected_station} - Konektör Sıcaklığı (°C)",
            labels={"timestamp": "Tarih", "connector_temp_c": "Sıcaklık (°C)"},
        )
        fig_temp.add_hline(y=75, line_dash="dash", line_color="red", annotation_text="Kritik Eşik (75°C)")
        st.plotly_chart(fig_temp, use_container_width=True)

    with col_b:
        fig_grid = px.line(
            st_hist,
            x="timestamp",
            y=["session_interruption_rate", "grid_voltage_fluctuation_pct"],
            title=f"{selected_station} - Kesinti Oranı ve Gerilim Dalgalanması",
            labels={"timestamp": "Tarih", "value": "Değer", "variable": "Metrik"},
        )
        st.plotly_chart(fig_grid, use_container_width=True)

    st.subheader(f"{selected_station} Geçmiş Arıza Kayıtları")
    fault_hist = st_hist[st_hist["fault_occurred"] == 1][
        [
            "timestamp",
            "fault_type",
            "maintenance_priority",
            "connector_temp_c",
            "session_interruption_rate",
            "grid_voltage_fluctuation_pct",
        ]
    ].sort_values("timestamp", ascending=False)

    if fault_hist.empty:
        st.info("Bu istasyonda son 90 günde kayıtlı arıza bulunmuyor.")
    else:
        st.dataframe(fault_hist, use_container_width=True, hide_index=True)

# SEKME 4: Canlı Simülasyon & Model Metrikleri
with tab4:
    st.subheader("Canlı Sensör Simülasyonu (What-If Analizi)")
    s1, s2, s3 = st.columns(3)
    with s1:
        sim_charger = st.selectbox("Şarj Ünitesi Tipi", ["DC-180kW", "DC-120kW", "DC-60kW", "AC-22kW"])
        sim_zone = st.selectbox("Bölge", ["Otoyol-DC", "AVM-Hizli", "Sehir-Merkezi", "Otopark-AC"])
    with s2:
        sim_temp = st.slider("Konektör Sıcaklığı (°C)", 20.0, 100.0, 52.0, 0.5)
        sim_interruption = st.slider("Oturum Kesinti Oranı", 0.0, 0.60, 0.04, 0.01)
    with s3:
        sim_grid = st.slider("Şebeke Gerilim Dalgalanması (%)", 0.5, 15.0, 2.5, 0.1)
        sim_usage = st.slider("Günlük Kullanım Sayısı", 1, 45, 18)
        sim_hours = st.slider("Toplam Çalışma Süresi (Saat)", 500, 22000, 8000, 500)

    sim_input = pd.DataFrame([{
        "charger_type": sim_charger,
        "location_zone": sim_zone,
        "connector_temp_c": sim_temp,
        "session_interruption_rate": sim_interruption,
        "grid_voltage_fluctuation_pct": sim_grid,
        "daily_usage_count": sim_usage,
        "operating_hours": sim_hours,
    }])

    sim_pred = rf_model.predict(sim_input)[0]
    sim_proba = rf_model.predict_proba(sim_input)[0]
    sim_risk = round((1.0 - sim_proba[normal_idx]) * 100, 1)
    sim_iso = "Anomali Tespit Edildi" if iso_model.predict(sim_input[NUMERIC_COLS])[0] == -1 else "Normal"

    r1, r2, r3 = st.columns(3)
    r1.metric("Random Forest Tahmini", sim_pred)
    r2.metric("Toplam Arıza Riski", f"%{sim_risk}")
    r3.metric("Isolation Forest Durumu", sim_iso)

    st.divider()
    if metrics:
        st.subheader("Model Değerlendirme Metrikleri (Test Seti)")
        m1, m2 = st.columns(2)
        with m1:
            cm_fig = px.imshow(
                metrics["confusion_matrix"],
                x=metrics["classes"],
                y=metrics["classes"],
                text_auto=True,
                color_continuous_scale="Blues",
                title="Random Forest Confusion Matrix",
                labels=dict(x="Tahmin", y="Gerçek"),
            )
            st.plotly_chart(cm_fig, use_container_width=True)

        with m2:
            imp_df = pd.DataFrame(metrics["feature_importance"]).head(7)
            imp_fig = px.bar(
                imp_df,
                x="onem",
                y="ozellik",
                orientation="h",
                title="En Önemli 7 Özellik (Feature Importance)",
                labels={"onem": "Önem Düzeyi", "ozellik": "Özellik"},
            )
            imp_fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(imp_fig, use_container_width=True)
            