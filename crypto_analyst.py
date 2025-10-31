# crypto_analysis_ml.py
# ---------------------------------------------------
# Analisis Data Crypto (BTC, ETH, LTC, XPR)
# ---------------------------------------------------
# Fitur utama:
# 1. Menggabungkan data harga historis dari 4 aset
# 2. Menghitung return harian, korelasi, volatilitas (30 hari)
# 3. Visualisasi:
#    - Grafik harga ternormalisasi
#    - Heatmap korelasi return
#    - Rolling volatility
# 4. Analisis dengan Machine Learning (KMeans) untuk mengelompokkan kondisi pasar
# ---------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pickle
def load_crypto(path):
    df = pd.read_csv(path)
    date_cols = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
    if len(date_cols) == 0:
        date_cols = [df.columns[0]]
    date_col = date_cols[0]
    close_cols = [c for c in df.columns if 'close' in c.lower() and 'adjust' not in c.lower()]
    if len(close_cols) == 0:
        close_cols = [c for c in df.columns if c.lower() in ('last','price','close_usd')]
    if len(close_cols) == 0:
        raise ValueError(f"Tidak ditemukan kolom harga pada {path}. Kolom: {df.columns.tolist()}")
    close_col = close_cols[0]
    df = df[[date_col, close_col]].copy()
    df.columns = ['Date','Close']
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df = df.dropna(subset=['Close']).reset_index(drop=True)
    return df

data_dir = Path('.')
files = {
    'BTC': data_dir / 'BTC.csv',
    'ETH': data_dir / 'ETH.csv',
    'LTC': data_dir / 'LTC.csv',
    'XPR': data_dir / 'XPR.csv'
}

loaded = {}
for name, path in files.items():
    if path.exists():
        loaded[name] = load_crypto(path)
        print(f"Loaded {name}: {len(loaded[name])} rows")

if not loaded:
    raise SystemExit("❌ Tidak ada file data crypto ditemukan di folder ini.")

combined = None
for ticker, df in loaded.items():
    df_temp = df[['Date','Close']].copy()
    df_temp.rename(columns={'Close': f'Close_{ticker}'}, inplace=True)
    if combined is None:
        combined = df_temp
    else:
        combined = pd.merge(combined, df_temp, on='Date', how='outer')

combined = combined.sort_values('Date').reset_index(drop=True).ffill().bfill()
print(f"\nData gabungan memiliki {len(combined)} baris dan {len(combined.columns)-1} aset.")

rets = combined.set_index('Date').pct_change().rename(columns=lambda x: x.replace('Close_','Return_')).dropna()
corr = rets.corr()

vol = rets.rolling(window=30).std() * np.sqrt(365)

norm = combined.set_index('Date').copy()
for col in norm.columns:
    if col.startswith('Close_'):
        first = norm[col].dropna().iloc[0]
        norm[col.replace('Close_','Norm_')] = norm[col] / first
norm = norm[[c for c in norm.columns if c.startswith('Norm_')]]

plt.figure(figsize=(12,5))
for col in norm.columns:
    plt.plot(norm.index, norm[col], label=col.replace('Norm_',''))
plt.legend()
plt.title('Perbandingan Harga Ternormalisasi')
plt.xlabel('Tanggal')
plt.ylabel('Harga (Normalized)')
plt.tight_layout()
plt.savefig('normalized_price.png')
plt.close()

# 4.2 Korelasi Return Harian
plt.figure(figsize=(6,5))
plt.imshow(corr.values, aspect='auto', cmap='viridis')
plt.colorbar(fraction=0.046, pad=0.04)
ticks = range(len(corr.columns))
plt.xticks(ticks, [c.replace('Return_','') for c in corr.columns], rotation=45)
plt.yticks(ticks, [c.replace('Return_','') for c in corr.columns])
plt.title('Matriks Korelasi Return Harian')
plt.tight_layout()
plt.savefig('returns_correlation.png')
plt.close()


plt.figure(figsize=(10, 3*len(vol.columns)))
for i, col in enumerate(vol.columns, 1):
    plt.subplot(len(vol.columns), 1, i)
    plt.plot(vol.index, vol[col])
    plt.title(f'Rolling 30-hari Volatilitas - {col.replace("Return_","")}')
    plt.ylabel('Volatilitas')
plt.tight_layout()
plt.savefig('volatility_30d.png')
plt.close()

feat = pd.concat([rets, vol.add_suffix('_vol')], axis=1).dropna()

scaler = StandardScaler()
X = scaler.fit_transform(feat.values)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)
feat['cluster'] = labels

print("\nDistribusi Cluster (k=3):")
print(feat['cluster'].value_counts().sort_index())

stats = []
trading_days = 365
for col in rets.columns:
    mean_daily = rets[col].mean()
    ann_return = (1 + mean_daily) ** trading_days - 1
    ann_vol = rets[col].std() * np.sqrt(trading_days)
    sharpe = ann_return / ann_vol if ann_vol != 0 else np.nan
    stats.append({
        'asset': col.replace('Return_',''),
        'mean_daily': mean_daily,
        'ann_return': ann_return,
        'ann_vol': ann_vol,
        'sharpe_like': sharpe
    })

stats_df = pd.DataFrame(stats).set_index('asset')
stats_df.to_csv('crypto_basic_stats.csv')
feat.to_csv('crypto_features_with_clusters.csv')

with open('crypto_kmeans_scaler.pkl', 'wb') as f:
    pickle.dump({'scaler': scaler, 'kmeans': kmeans}, f)

print("\n✅ Analisis selesai!")
print("File hasil disimpan di folder ini:")
print(" - normalized_price.png")
print(" - returns_correlation.png")
print(" - volatility_30d.png")
print(" - crypto_basic_stats.csv")
print(" - crypto_features_with_clusters.csv")
print(" - crypto_kmeans_scaler.pkl")
