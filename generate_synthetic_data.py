"""
Şarj İstasyonu Arıza ve Bakım İhtiyacı Tahmin Paneli
Adım 2: Sentetik Veri Üretimi (Synthetic Data Generation)

Bu betik, 30 elektrikli araç (EV) şarj istasyonuna ait 90 günlük sensör,
şebeke ve oturum telemetri verilerini fiziksel ve operasyonel kurallara
uygun olarak sentetik biçimde üretir.

Hedef Arıza Tipleri:
- Normal
- Asiri_Isinma (Aşırı Isınma - yüksek konektör sıcaklığı, yoğun kullanım)
- Baglanti_Kopmasi (Bağlantı Kopması - yüksek oturum kesinti oranı, haberleşme/şebeke sorunu)
- Guc_Dususu (Güç Düşüşü - yüksek şebeke gerilim dalgalanması ve termal güç kısıtlaması)
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_ev_charging_dataset(
    n_stations: int = 30,
    n_days: int = 90,
    seed: int = 42,
    output_path: str | Path = "data/raw/ev_charging_stations_data.csv",
) -> pd.DataFrame:
    """EV şarj istasyonları için zaman serisi tabanlı sentetik bakım veri seti üretir."""
    rng = np.random.default_rng(seed)

    charger_specs = [
        ("DC-180kW", "Otoyol-DC", (18, 34), (40.0, 50.0)),
        ("DC-120kW", "AVM-Hizli", (14, 28), (36.0, 46.0)),
        ("DC-60kW", "Sehir-Merkezi", (10, 22), (33.0, 42.0)),
        ("AC-22kW", "Otopark-AC", (4, 14), (26.0, 35.0)),
    ]

    end_date = pd.Timestamp.today().normalize()
    dates = pd.date_range(end=end_date, periods=n_days, freq="D")

    records = []

    for idx in range(1, n_stations + 1):
        station_id = f"ST-{idx:03d}"
        spec = charger_specs[rng.integers(0, len(charger_specs))]
        charger_type, location_zone, usage_range, base_temp_range = spec

        # İstasyonun başlangıç çalışma süresi (saat) ve temel aşınma eğilimi
        initial_hours = float(rng.uniform(400, 18000))
        base_temp = float(rng.uniform(*base_temp_range))
        base_usage = float(rng.uniform(*usage_range))
        base_grid_instability = float(rng.uniform(0.6, 2.8))

        # Bazı istasyonlara kronik yıpranma / arıza eğilimi ata
        station_health_profile = rng.choice(
            ["saglikli", "orta_yipranmis", "riskli"], p=[0.50, 0.30, 0.20]
        )

        # Arıza olaylarını zaman içinde küçük kümeler (epizotlar) halinde simüle et
        fault_episode_type = "Normal"
        episode_days_left = 0

        cumulative_hours = initial_hours

        for day_idx, current_date in enumerate(dates):
            # Hafta sonu kullanım artışı ve mevsimsel/günlük küçük dalgalanma
            is_weekend = current_date.dayofweek >= 5
            usage_multiplier = 1.15 if is_weekend else 1.0
            daily_usage = int(
                np.clip(
                    rng.normal(base_usage * usage_multiplier, 3.2),
                    1,
                    45,
                )
            )

            # Günlük çalışma saati artışı (DC hızlı şarj oturumları ~0.65s, AC ~1.8s)
            avg_session_hours = 1.75 if charger_type.startswith("AC") else 0.65
            cumulative_hours += min(24.0, daily_usage * avg_session_hours)

            # Yaşlanmaya bağlı kademeli aşınma faktörü (0.0 - 1.0)
            aging_factor = np.clip(cumulative_hours / 22000.0, 0.0, 1.0)

            # Yeni bir arıza epizodu başlatma olasılığı
            if episode_days_left == 0:
                base_prob = {
                    "saglikli": 0.025,
                    "orta_yipranmis": 0.065,
                    "riskli": 0.13,
                }[station_health_profile]
                trigger_prob = np.clip(base_prob + 0.04 * aging_factor, 0.01, 0.30)

                if rng.random() < trigger_prob:
                    fault_episode_type = rng.choice(
                        ["Asiri_Isinma", "Baglanti_Kopmasi", "Guc_Dususu"],
                        p=[0.36, 0.34, 0.30],
                    )
                    episode_days_left = int(rng.integers(2, 6))
                else:
                    fault_episode_type = "Normal"

            # Temel (sağlıklı) sensör değerleri
            connector_temp = (
                base_temp
                + 0.32 * daily_usage
                + 6.5 * aging_factor
                + rng.normal(0, 3.0)
            )
            interruption_rate = (
                0.018
                + 0.030 * aging_factor
                + rng.normal(0, 0.012)
            )
            grid_fluctuation = (
                base_grid_instability
                + 0.8 * aging_factor
                + rng.normal(0, 0.75)
            )

            # Epizot aktifse ilgili fiziksel belirtileri gerçekçi gürültüyle enjekte et
            if episode_days_left > 0:
                if fault_episode_type == "Asiri_Isinma":
                    connector_temp += rng.uniform(18.0, 34.0)
                    interruption_rate += rng.uniform(0.02, 0.09)
                    grid_fluctuation += rng.uniform(0.2, 1.8)
                elif fault_episode_type == "Baglanti_Kopmasi":
                    interruption_rate += rng.uniform(0.14, 0.36)
                    connector_temp += rng.uniform(1.0, 8.0)
                    grid_fluctuation += rng.uniform(0.8, 3.2)
                elif fault_episode_type == "Guc_Dususu":
                    grid_fluctuation += rng.uniform(4.2, 9.5)
                    connector_temp += rng.uniform(8.0, 18.0)
                    interruption_rate += rng.uniform(0.05, 0.14)

                episode_days_left -= 1

            # Fiziksel sınırlandırmalar (clipping)
            connector_temp = float(np.clip(connector_temp, 18.0, 102.0))
            interruption_rate = float(np.clip(interruption_rate, 0.002, 0.65))
            success_rate = float(np.clip(1.0 - interruption_rate, 0.35, 0.998))
            grid_fluctuation = float(np.clip(grid_fluctuation, 0.2, 16.0))

            # Anomali/arıza etiketini sensör eşikleri + stokastik gürültü ile belirle
            # (Modelin ezberlememesi ve gerçekçi sınır belirsizliği olması için)
            heat_score = np.clip((connector_temp - 55.0) / 30.0, 0.0, 1.5)
            conn_score = np.clip((interruption_rate - 0.08) / 0.22, 0.0, 1.5)
            grid_score = np.clip((grid_fluctuation - 4.2) / 6.0, 0.0, 1.5)

            risk_score = (
                0.38 * heat_score
                + 0.34 * conn_score
                + 0.28 * grid_score
                + 0.10 * aging_factor
                + rng.normal(0, 0.04)
            )
            risk_score = float(np.clip(risk_score, 0.0, 1.0))

            if fault_episode_type != "Normal" and risk_score >= 0.32:
                fault_type = fault_episode_type
                fault_occurred = 1
            elif risk_score >= 0.52:
                # Epizot dışı ani eşik aşımı
                scores = {
                    "Asiri_Isinma": heat_score,
                    "Baglanti_Kopmasi": conn_score,
                    "Guc_Dususu": grid_score,
                }
                fault_type = max(scores, key=scores.get)
                fault_occurred = 1
            else:
                fault_type = "Normal"
                fault_occurred = 0

            # Bakım öncelik seviyesi (operatör arayüzü için)
            if risk_score >= 0.72 or (fault_occurred == 1 and connector_temp >= 80.0):
                maintenance_priority = "Kritik"
            elif risk_score >= 0.48 or fault_occurred == 1:
                maintenance_priority = "Yuksek"
            elif risk_score >= 0.26:
                maintenance_priority = "Orta"
            else:
                maintenance_priority = "Dusuk"

            records.append(
                {
                    "timestamp": current_date.strftime("%Y-%m-%d"),
                    "station_id": station_id,
                    "charger_type": charger_type,
                    "location_zone": location_zone,
                    "connector_temp_c": round(connector_temp, 2),
                    "session_success_rate": round(success_rate, 4),
                    "session_interruption_rate": round(interruption_rate, 4),
                    "grid_voltage_fluctuation_pct": round(grid_fluctuation, 2),
                    "daily_usage_count": daily_usage,
                    "operating_hours": round(cumulative_hours, 1),
                    "risk_score_true": round(risk_score, 4),
                    "fault_occurred": fault_occurred,
                    "fault_type": fault_type,
                    "maintenance_priority": maintenance_priority,
                }
            )

    df = pd.DataFrame(records)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False, encoding="utf-8")

    return df


if __name__ == "__main__":
    default_out = Path("data/raw/ev_charging_stations_data.csv")
    df_generated = generate_ev_charging_dataset(
        n_stations=30,
        n_days=90,
        seed=42,
        output_path=default_out,
    )
    print(f"Veri seti oluşturuldu: {default_out.resolve()}")
    print(f"Toplam satır: {len(df_generated)}, Sütun sayısı: {df_generated.shape[1]}")
    print("\nArıza Tipi Dağılımı:")
    print(df_generated["fault_type"].value_counts())
    print("\nBakım Önceliği Dağılımı:")
    print(df_generated["maintenance_priority"].value_counts())