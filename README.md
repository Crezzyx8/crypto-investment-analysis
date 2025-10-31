# Crypto Investment Analysis using Python & Machine Learning

### Data Analyst Portfolio Project  
This project is a **self-initiated data analysis** focused on exploring and modeling cryptocurrency market behavior — ideal for showcasing analytical and Python skills on LinkedIn or GitHub.

---

## Project Overview

The goal of this analysis is to **compare and analyze investment patterns** across several cryptocurrencies:
- Bitcoin (BTC)
- Ethereum (ETH)
- Litecoin (LTC)
- Ripple (XPR)

Key objectives:
1. Analyze and visualize **price trends**, **daily returns**, and **volatility**.
2. Measure **correlation** between assets to understand market relationships.
3. Apply **Machine Learning (K-Means Clustering)** to detect underlying market regimes or behavior patterns.

---

## Dataset

The dataset is sourced from **Kaggle**, containing historical prices for:
- `BTC.csv`
- `ETH.csv`
- `LTC.csv`
- `XPR.csv`

Each dataset includes daily closing prices used to compute returns and volatility.

---

## Tools & Libraries

| Category | Libraries |
|-----------|------------|
| Data Analysis | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Machine Learning | `scikit-learn` |
| Environment | `Python 3.13`, `VS Code` |

---

## Analysis Steps

1. **Data Cleaning & Preparation**
   - Read and merge all CSV files by `Date`.
   - Forward-fill missing values for consistent time series.

2. **Feature Engineering**
   - Compute daily returns (`pct_change()`).
   - Calculate rolling 30-day volatility (annualized approximation).

3. **Visualization**
   - `normalized_price.png` → normalized price comparison.
   - `returns_correlation.png` → heatmap of return correlations.
   - `volatility_30d.png` → 30-day rolling volatility per asset.

4. **Machine Learning (Unsupervised)**
   - Standardized features (returns + volatility).
   - Applied `KMeans(n_clusters=3)` to detect market regimes.
   - Saved model → `crypto_kmeans_scaler.pkl`.

---

## 📈 Results & Insights

| Metric | BTC | ETH | LTC | XPR |
|--------:|-----|-----|-----|-----|
| Annualized Return | *(see `crypto_basic_stats.csv`)* | | | |
| Annualized Volatility | *(see `crypto_basic_stats.csv`)* | | | |
| Sharpe-like Ratio | *(see `crypto_basic_stats.csv`)* | | | |

**Insights:**
- Assets show strong positive correlation → crypto market tends to move together.
- ETH and BTC exhibit higher volatility than LTC and XPR.
- KMeans clustering identified 3 regimes — likely representing *low-vol*, *high-vol*, and *transition* periods.

---

## 📦 Output Files

| File | Description |
|------|--------------|
| `normalized_price.png` | Normalized price trends |
| `returns_correlation.png` | Heatmap of asset correlations |
| `volatility_30d.png` | Rolling volatility visualization |
| `crypto_basic_stats.csv` | Summary statistics (return, vol, Sharpe-like) |
| `crypto_features_with_clusters.csv` | Dataset with cluster labels |
| `crypto_kmeans_scaler.pkl` | Saved KMeans model and scaler |

---

## How to Run

1. Clone or download this repository.  
2. Place your dataset files (`BTC.csv`, `ETH.csv`, `LTC.csv`, `XPR.csv`) in the same folder.
3. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
