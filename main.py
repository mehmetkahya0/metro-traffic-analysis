import pandas as pd
import matplotlib
# Use a non-interactive backend if running headless
try:
    matplotlib.use("Agg")  # safe if already set
except Exception:
    pass
import matplotlib.pyplot as plt
import seaborn as sns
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

print("Grafikler kaydedildi: graphs/hourly_avg.png, graphs/weather_traffic.png, graphs/correlation_heatmap.png")