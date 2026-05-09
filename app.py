import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Gold Prediction AI: LR vs RF vs XGBoost", layout="wide", page_icon="💰")

# --- 2. FUNGSI LOGIKA DATA & FEATURE ENGINEERING ---
def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def get_live_data(file_path):
    if not os.path.exists(file_path):
        return None
    
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    df = df.sort_values(by='Date').reset_index(drop=True)

    try:
        new_data = yf.download("GC=F", period="30d") # Ambil lebih banyak untuk hitung MA/RSI
        if not new_data.empty:
            if isinstance(new_data.columns, pd.MultiIndex):
                new_data.columns = new_data.columns.get_level_values(0)
            new_data = new_data.reset_index()
            new_data = new_data[['Date', 'Close', 'High', 'Low', 'Open', 'Volume']]
            
            df = pd.concat([df, new_data]).drop_duplicates(subset=['Date'], keep='last')
            df = df.sort_values(by='Date').reset_index(drop=True)
            
            df_save = df.copy()
            df_save['Date'] = df_save['Date'].dt.strftime('%d/%m/%Y')
            df_save.to_csv(file_path, index=False)
    except:
        st.sidebar.warning("Gagal update live, menggunakan cache lokal.")

    # --- Feature Engineering (Sesuai Bab 3) ---
    df['MA7'] = df['Close'].rolling(window=7).mean()
    df['MA21'] = df['Close'].rolling(window=21).mean()
    df['RSI'] = calculate_rsi(df['Close'])
    
    return df.dropna().reset_index(drop=True)

def get_idr_rate():
    try:
        data = yf.download("IDR=X", period="1d")
        return float(data['Close'].iloc[-1]) if not data.empty else 16000.0
    except:
        return 16000.0

# --- 3. LOAD DATA ---
current_dir = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.join(current_dir, 'data_emas_bersih_updated.csv')
df = get_live_data(data_file)

if df is not None and not df.empty:
    kurs_idr = get_idr_rate()
    
    # Sidebar
    st.sidebar.header("⚙️ Konfigurasi Model")
    currency = st.sidebar.selectbox("Mata Uang", ["USD (Dollar)", "IDR (Rupiah)"])
    mult = kurs_idr if currency == "IDR (Rupiah)" else 1
    unit = "Rp" if currency == "IDR (Rupiah)" else "$"

    # --- 4. MODELING (LR, RF, XGBOOST) ---
    features = ['Open', 'High', 'Low', 'Volume', 'MA7', 'MA21', 'RSI']
    X = df[features]
    y = df['Close']
    
    model_lr = LinearRegression().fit(X, y)
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
    model_xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42).fit(X, y)
    
    preds = {
        "LR": model_lr.predict(X),
        "RF": model_rf.predict(X),
        "XGB": model_xgb.predict(X)
    }

    # --- 5. TAMPILAN DASHBOARD ---
    st.title("⚖️ ANALISIS KOMPARATIF: LR VS RF VS XGBOOST")
    st.markdown(f"**Judul Penelitian:** Analisis Perbandingan Algoritma dalam Memprediksi Harga Emas Dunia dengan Integrasi RSI & MA")
    
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    diff = (latest['Close'] - prev['Close']) * mult
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Harga Saat Ini", f"{unit}{latest['Close']*mult:,.2f}", f"{diff:,.2f}")
    m2.metric("RSI (Momentum)", f"{latest['RSI']:.2f}")
    m3.metric("MA-7 (Weekly)", f"{unit}{latest['MA7']*mult:,.2f}")
    m4.metric("MA-21 (Monthly)", f"{unit}{latest['MA21']*mult:,.2f}")
    
    st.divider()

    # --- 6. METRIK EVALUASI ---
    st.subheader("📋 Duel Akurasi (Metrik Performa)")
    col_m1, col_m2, col_m3 = st.columns(3)

    metrics = {}
    for name, model_name, col in [("LR", "Linear Regression", col_m1), ("RF", "Random Forest", col_m2), ("XGB", "XGBoost", col_m3)]:
        mae = mean_absolute_error(y, preds[name])
        rmse = np.sqrt(mean_squared_error(y, preds[name]))
        r2 = r2_score(y, preds[name])
        metrics[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        
        with col:
            st.info(f"### {model_name}")
            st.metric("MAE", f"{mae:.2f}")
            st.metric("RMSE", f"{rmse:.2f}")
            st.metric("R² Score", f"{r2:.4f}")

    # --- 7. VISUALISASI ---
    st.divider()
    st.subheader("📈 Visualisasi Perbandingan Tren")
    
    fig_duel = go.Figure()
    fig_duel.add_trace(go.Scatter(x=df['Date'], y=df['Close']*mult, name="Aktual", line=dict(color='white', width=2.5)))
    fig_duel.add_trace(go.Scatter(x=df['Date'], y=preds['LR']*mult, name="Prediksi LR", line=dict(color='cyan', width=1, dash='dot')))
    fig_duel.add_trace(go.Scatter(x=df['Date'], y=preds['RF']*mult, name="Prediksi RF", line=dict(color='gold', width=1, dash='dash')))
    fig_duel.add_trace(go.Scatter(x=df['Date'], y=preds['XGB']*mult, name="Prediksi XGBoost", line=dict(color='orange', width=1)))
    
    fig_duel.update_layout(template="plotly_dark", height=500, hovermode="x unified")
    st.plotly_chart(fig_duel, use_container_width=True)

    # --- 8. PREDIKSI BESOK ---
    st.divider()
    st.subheader("🔮 Estimasi Harga Besok")
    X_today = df[features].iloc[[-1]]
    
    p1, p2, p3 = st.columns(3)
    for name, model, col, color in [("LR", model_lr, p1, "blue"), ("RF", model_rf, p2, "yellow"), ("XGB", model_xgb, p3, "orange")]:
        res_usd = model.predict(X_today)[0]
        status = "📈 NAIK" if res_usd > latest['Close'] else "📉 TURUN"
        with col:
            st.markdown(f"**Model {name}:**")
            st.subheader(f"{unit}{res_usd*mult:,.2f}")
            st.write(f"Sinyal: {status}")

else:
    st.error("Dataset tidak ditemukan. Pastikan file CSV tersedia.")