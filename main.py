import os
import numpy as np
import pandas as pd
import matplotlib
# Use a non-interactive backend if running headless
try:
    matplotlib.use("Agg")  # safe if already set
except Exception:
    pass
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime

# 1. Veri Yükleme
df = pd.read_csv("Metro_Interstate_Traffic_Volume.csv")

# 2. İlk bakış
print(df.head())
print(df.info())

# 3. Tarih formatını düzelt
df['date_time'] = pd.to_datetime(df['date_time'])

# 4. Yeni sütunlar oluştur
df['hour'] = df['date_time'].dt.hour
df['day_of_week'] = df['date_time'].dt.dayofweek
df['month'] = df['date_time'].dt.month

# 5. Eksik veri kontrolü
print(df.isnull().sum())

# Ensure output directory exists
os.makedirs("graphs", exist_ok=True)

# 6. Saat bazlı ortalama trafik
hourly_avg = df.groupby('hour')['traffic_volume'].mean()
plt.figure(figsize=(10,5))
sns.lineplot(x=hourly_avg.index, y=hourly_avg.values)
plt.title("Günün Saatine Göre Ortalama Trafik Yoğunluğu")
plt.xlabel("Saat")
plt.ylabel("Ortalama Trafik Hacmi")
plt.tight_layout()
plt.savefig("graphs/hourly_avg.png")
plt.close()

# 7. Hava durumuna göre trafik
plt.figure(figsize=(12,6))
sns.boxplot(x='weather_main', y='traffic_volume', data=df)
plt.xticks(rotation=45)
plt.title("Hava Durumuna Göre Trafik Yoğunluğu")
plt.tight_layout()
plt.savefig("graphs/weather_traffic.png")
plt.close()

# 8. Korelasyon analizi
plt.figure(figsize=(8,6))

# select only numeric columns for correlation
numeric_df = df.select_dtypes(include=['number'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Korelasyon Haritası")
plt.tight_layout()
plt.savefig("graphs/correlation_heatmap.png")
plt.close()

# 9. Yağmur - Trafik ilişkisi analizleri
# 9.1 Korelasyon (Pearson ve Spearman)
rain = df['rain_1h'].astype(float)
traffic = df['traffic_volume'].astype(float)

mask_valid = rain.notna() & traffic.notna()
pearson_r, pearson_p = stats.pearsonr(rain[mask_valid], traffic[mask_valid])
spearman_rho, spearman_p = stats.spearmanr(rain[mask_valid], traffic[mask_valid])

# 9.2 Yağmur var/yok karşılaştırması
df['rain_flag'] = (df['rain_1h'] > 0).astype(int)
traffic_rain = df.loc[df['rain_flag'] == 1, 'traffic_volume']
traffic_norain = df.loc[df['rain_flag'] == 0, 'traffic_volume']

# Welch t-testi (farklı varyanslara dayanıklı)
t_stat, t_p = stats.ttest_ind(traffic_rain, traffic_norain, equal_var=False, nan_policy='omit')

# Mann-Whitney U (dağılım varsayımı gerektirmez)
u_stat, u_p = stats.mannwhitneyu(traffic_rain, traffic_norain, alternative='two-sided')

# Etki büyüklüğü: fark ve Cohen's d (Welch için yaklaşık)
mean_rain = float(traffic_rain.mean())
mean_norain = float(traffic_norain.mean())
diff_mean = mean_rain - mean_norain
std_rain = float(traffic_rain.std(ddof=1))
std_norain = float(traffic_norain.std(ddof=1))
pooled_sd = np.sqrt(((len(traffic_rain)-1)*std_rain**2 + (len(traffic_norain)-1)*std_norain**2) / (len(traffic_rain)+len(traffic_norain)-2))
cohens_d = diff_mean / pooled_sd if pooled_sd > 0 else np.nan

# 9.3 Görseller
plt.figure(figsize=(8,6))
sns.boxplot(x=df['rain_flag'].map({0: 'No rain', 1: 'Rain'}), y=df['traffic_volume'])
plt.title("Yağmur Var/Yok Durumuna Göre Trafik Yoğunluğu")
plt.xlabel("Yağmur Durumu")
plt.ylabel("Trafik Hacmi")
plt.tight_layout()
plt.savefig("graphs/traffic_by_rain_flag.png")
plt.close()

# Yağmur şiddetine göre kategorize et
bins = [-np.inf, 0.0, 1.0, 3.0, np.inf]
labels = ["No rain", "Light (0-1mm/h)", "Moderate (1-3mm/h)", "Heavy (>3mm/h)"]
df['rain_intensity'] = pd.cut(df['rain_1h'], bins=bins, labels=labels, right=True)

plt.figure(figsize=(10,6))
sns.boxplot(x='rain_intensity', y='traffic_volume', data=df, order=labels)
plt.xticks(rotation=15)
plt.title("Yağmur Şiddetine Göre Trafik Yoğunluğu")
plt.xlabel("Yağmur Şiddeti")
plt.ylabel("Trafik Hacmi")
plt.tight_layout()
plt.savefig("graphs/traffic_by_rain_intensity.png")
plt.close()

# 9.4 Özet rapor
summary_lines = [
    "Rain-Traffic Relationship Analysis",
    f"Pearson r: {pearson_r:.4f}, p-value: {pearson_p:.3e}",
    f"Spearman rho: {spearman_rho:.4f}, p-value: {spearman_p:.3e}",
    f"Mean traffic (Rain): {mean_rain:.2f}",
    f"Mean traffic (No rain): {mean_norain:.2f}",
    f"Mean difference (Rain - No rain): {diff_mean:.2f}",
    f"Welch t-test: t={t_stat:.3f}, p-value={t_p:.3e}",
    f"Mann-Whitney U: U={u_stat:.0f}, p-value={u_p:.3e}",
    f"Cohen's d (approx): {cohens_d:.3f}",
]

report_path = os.path.join("graphs", "rain_traffic_summary.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

print("\n".join(summary_lines))

print("Grafikler kaydedildi: graphs/hourly_avg.png, graphs/weather_traffic.png, graphs/correlation_heatmap.png, graphs/traffic_by_rain_flag.png, graphs/traffic_by_rain_intensity.png")

# 10. Ek Analizler
# 10.1 Pik saatler vs diğer saatler
peak_hours = {7, 8, 9, 16, 17, 18}
df['is_peak'] = df['hour'].isin(peak_hours)

def compare_rain_groups(sub_df, label: str):
    a = sub_df.loc[sub_df['rain_flag'] == 1, 'traffic_volume']
    b = sub_df.loc[sub_df['rain_flag'] == 0, 'traffic_volume']
    t_stat_sub, t_p_sub = stats.ttest_ind(a, b, equal_var=False, nan_policy='omit')
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    diff = mean_a - mean_b
    return {
        'label': label,
        'mean_rain': mean_a,
        'mean_norain': mean_b,
        'diff': diff,
        't_stat': float(t_stat_sub),
        't_p': float(t_p_sub)
    }

peak_stats = compare_rain_groups(df[df['is_peak']], 'Peak')
offpeak_stats = compare_rain_groups(df[~df['is_peak']], 'Off-peak')

# Görseller: pik ve diğer saatler
plt.figure(figsize=(8,6))
sns.boxplot(x=df.loc[df['is_peak'], 'rain_flag'].map({0: 'No rain', 1: 'Rain'}),
            y=df.loc[df['is_peak'], 'traffic_volume'])
plt.title("Pik Saatlerde Yağmur Var/Yok Trafik Karşılaştırması")
plt.xlabel("Yağmur Durumu")
plt.ylabel("Trafik Hacmi")
plt.tight_layout()
plt.savefig("graphs/traffic_by_rain_peak.png")
plt.close()

plt.figure(figsize=(8,6))
sns.boxplot(x=df.loc[~df['is_peak'], 'rain_flag'].map({0: 'No rain', 1: 'Rain'}),
            y=df.loc[~df['is_peak'], 'traffic_volume'])
plt.title("Pik Dışı Saatlerde Yağmur Var/Yok Trafik Karşılaştırması")
plt.xlabel("Yağmur Durumu")
plt.ylabel("Trafik Hacmi")
plt.tight_layout()
plt.savefig("graphs/traffic_by_rain_offpeak.png")
plt.close()

# 10.2 Gecikmeli yağmur etkisi (1 saat)
sorted_df = df.sort_values('date_time').copy()
sorted_df['rain_1h_lag1'] = sorted_df['rain_1h'].shift(1)
mask_lag = sorted_df['rain_1h_lag1'].notna() & sorted_df['traffic_volume'].notna()
pearson_lag_r, pearson_lag_p = stats.pearsonr(sorted_df.loc[mask_lag, 'rain_1h_lag1'], sorted_df.loc[mask_lag, 'traffic_volume'])
spearman_lag_rho, spearman_lag_p = stats.spearmanr(sorted_df.loc[mask_lag, 'rain_1h_lag1'], sorted_df.loc[mask_lag, 'traffic_volume'])

plt.figure(figsize=(8,6))
plt.hexbin(sorted_df.loc[mask_lag, 'rain_1h_lag1'], sorted_df.loc[mask_lag, 'traffic_volume'], gridsize=50, cmap='Blues')
cb = plt.colorbar()
cb.set_label('Count')
plt.xlabel('Rain previous hour (mm/h)')
plt.ylabel('Traffic Volume')
plt.title('Traffic vs Lagged Rain (1h)')
plt.tight_layout()
plt.savefig("graphs/traffic_vs_lagged_rain_hexbin.png")
plt.close()

# 10.3 Hafta içi / Hafta sonu etkileşimi
df['is_weekend'] = df['day_of_week'] >= 5
df['rain_label'] = df['rain_flag'].map({0: 'No rain', 1: 'Rain'})
df['day_label'] = df['is_weekend'].map({False: 'Weekday', True: 'Weekend'})
weekend_stats = compare_rain_groups(df[df['is_weekend']], 'Weekend')
weekday_stats = compare_rain_groups(df[~df['is_weekend']], 'Weekday')

plt.figure(figsize=(9,6))
sns.boxplot(x='day_label', y='traffic_volume', hue='rain_label', data=df)
plt.title("Hafta İçi/Hafta Sonu Yağmur Etkisi")
plt.xlabel("Gün Tipi")
plt.ylabel("Trafik Hacmi")
plt.legend(title='Rain')
plt.tight_layout()
plt.savefig("graphs/traffic_by_rain_weekend.png")
plt.close()

# 10.4 Yağmur şiddetine göre ortalama ve %95 GA
group_stats = (
    df.groupby('rain_intensity')['traffic_volume']
      .agg(['count', 'mean', 'std'])
      .reindex(labels)
)
group_stats['se'] = group_stats['std'] / np.sqrt(group_stats['count'])
group_stats['ci95'] = 1.96 * group_stats['se']

plt.figure(figsize=(10,6))
plt.bar(group_stats.index.astype(str), group_stats['mean'], yerr=group_stats['ci95'], capsize=4)
plt.title("Yağmur Şiddetine Göre Ortalama Trafik ve %95 GA")
plt.xlabel("Yağmur Şiddeti")
plt.ylabel("Ortalama Trafik Hacmi")
plt.tight_layout()
plt.savefig("graphs/traffic_by_rain_intensity_bar.png")
plt.close()

# 10.5 Özet metnine eklemeler
extra_lines = [
    "",
    "Additional Analyses",
    f"Peak hours: mean diff={peak_stats['diff']:.2f} (Rain {peak_stats['mean_rain']:.1f} vs No rain {peak_stats['mean_norain']:.1f}), Welch t p={peak_stats['t_p']:.3e}",
    f"Off-peak: mean diff={offpeak_stats['diff']:.2f} (Rain {offpeak_stats['mean_rain']:.1f} vs No rain {offpeak_stats['mean_norain']:.1f}), Welch t p={offpeak_stats['t_p']:.3e}",
    f"Lagged rain (1h): Pearson r={pearson_lag_r:.4f}, p={pearson_lag_p:.3e}; Spearman rho={spearman_lag_rho:.4f}, p={spearman_lag_p:.3e}",
    f"Weekend: mean diff={weekend_stats['diff']:.2f}, Welch t p={weekend_stats['t_p']:.3e}",
    f"Weekday: mean diff={weekday_stats['diff']:.2f}, Welch t p={weekday_stats['t_p']:.3e}",
]

with open(report_path, "a", encoding="utf-8") as f:
    f.write("\n".join(extra_lines))

print("\n".join(extra_lines))

print("Grafikler kaydedildi: graphs/hourly_avg.png, graphs/weather_traffic.png, graphs/correlation_heatmap.png, graphs/traffic_by_rain_flag.png, graphs/traffic_by_rain_intensity.png, graphs/traffic_by_rain_peak.png, graphs/traffic_by_rain_offpeak.png, graphs/traffic_vs_lagged_rain_hexbin.png, graphs/traffic_by_rain_weekend.png, graphs/traffic_by_rain_intensity_bar.png")

# 11. Toplu taşıma kapasite/sefer planlama (MVP)
# Parametreler (ihtiyaca göre değiştirilebilir)
vehicle_capacity = 120          # araç başına hedef kapasite (kişi)
target_load_factor = 0.85       # hedef doluluk oranı
cycle_minutes = 60              # tek araç için çevrim süresi (gidiş-dönüş) dakika
quantile_to_use = 'q90'         # talep için kullanılacak quantile: 'q50' veya 'q90'

# Gün tipi
df['day_type'] = np.where(df['day_of_week'] >= 5, 'weekend', 'weekday')

# Saat-gün-yağmur kırılımında quantile talep tablosu
service_q = (
    df.groupby(['day_type', 'rain_flag', 'hour'])['traffic_volume']
      .agg(q50=lambda x: x.quantile(0.5), q90=lambda x: x.quantile(0.9))
      .reset_index()
)

def build_service_plan(day_type: str, rain_flag_value: int, quantile_col: str = 'q90'):
    sub = service_q[(service_q['day_type'] == day_type) & (service_q['rain_flag'] == rain_flag_value)].copy()
    sub = sub.sort_values('hour')
    demand = sub[quantile_col].values.astype(float)
    effective_capacity = max(vehicle_capacity * target_load_factor, 1e-6)
    departures_per_hour = np.ceil(np.maximum(demand / effective_capacity, 1)).astype(int)
    headway_minutes = 60.0 / departures_per_hour
    vehicles_required = np.ceil(cycle_minutes / headway_minutes).astype(int)

    plan = pd.DataFrame({
        'hour': sub['hour'].values,
        'expected_demand': demand,
        'departures_per_hour': departures_per_hour,
        'headway_minutes': headway_minutes,
        'vehicles_required': vehicles_required
    })
    return plan

# Planları oluştur
weekday_norain_plan = build_service_plan('weekday', 0, quantile_to_use)
weekday_rain_plan = build_service_plan('weekday', 1, quantile_to_use)
weekend_norain_plan = build_service_plan('weekend', 0, quantile_to_use)
weekend_rain_plan = build_service_plan('weekend', 1, quantile_to_use)

# CSV olarak kaydet
weekday_norain_plan.to_csv('graphs/service_plan_weekday_norain.csv', index=False)
weekday_rain_plan.to_csv('graphs/service_plan_weekday_rain.csv', index=False)
weekend_norain_plan.to_csv('graphs/service_plan_weekend_norain.csv', index=False)
weekend_rain_plan.to_csv('graphs/service_plan_weekend_rain.csv', index=False)

# Headway grafikleri (hafta içi)
plt.figure(figsize=(10,6))
plt.plot(weekday_norain_plan['hour'], weekday_norain_plan['headway_minutes'], label='Weekday - No rain')
plt.plot(weekday_rain_plan['hour'], weekday_rain_plan['headway_minutes'], label='Weekday - Rain')
plt.gca().invert_yaxis()  # daha düşük headway daha iyi servis, görsel vurgusu için
plt.xticks(range(0,24))
plt.xlabel('Hour')
plt.ylabel('Headway (min) - lower is more frequent')
plt.title(f'Service Headway (Weekday) using {quantile_to_use.upper()} demand')
plt.legend()
plt.tight_layout()
plt.savefig('graphs/service_headway_weekday.png')
plt.close()

# Headway grafikleri (hafta sonu)
plt.figure(figsize=(10,6))
plt.plot(weekend_norain_plan['hour'], weekend_norain_plan['headway_minutes'], label='Weekend - No rain')
plt.plot(weekend_rain_plan['hour'], weekend_rain_plan['headway_minutes'], label='Weekend - Rain')
plt.gca().invert_yaxis()
plt.xticks(range(0,24))
plt.xlabel('Hour')
plt.ylabel('Headway (min) - lower is more frequent')
plt.title(f'Service Headway (Weekend) using {quantile_to_use.upper()} demand')
plt.legend()
plt.tight_layout()
plt.savefig('graphs/service_headway_weekend.png')
plt.close()

print("Sefer planları oluşturuldu ve kaydedildi: graphs/service_plan_*.csv; headway grafikleri: graphs/service_headway_weekday.png, graphs/service_headway_weekend.png")