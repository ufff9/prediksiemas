import yfinance as yf
import pandas as pd
import os

def download_ulang_dataset():
    print("🚀 Memulai proses download ulang data emas...")
    
    # Simbol Gold Futures
    symbol = "GC=F"
    
    # Ambil data dari 5 April 2021 hingga 6 April 2026 (agar hari ini tercover)
    # yfinance mengambil data hingga H-1 dari end date
    data = yf.download(symbol, start="2021-04-05", end="2026-04-06")
    
    if data.empty:
        print("❌ Gagal mengambil data. Periksa koneksi internet.")
        return

    # Penanganan format kolom yfinance terbaru (MultiIndex)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    # Reset index agar kolom 'Date' muncul
    data = data.reset_index()
    
    # Memilih kolom utama sesuai kebutuhan model
    data = data[['Date', 'Close', 'High', 'Low', 'Open', 'Volume']]
    
    # Mengubah format tanggal menjadi DD/MM/YYYY agar konsisten dengan file lama
    data['Date'] = data['Date'].dt.strftime('%d/%m/%Y')
    
    # Membersihkan baris yang kosong
    data = data.dropna()
    
    # Menyimpan ke file CSV (akan menimpa file lama yang berantakan)
    filename = 'data_emas_bersih_updated.csv'
    data.to_csv(filename, index=False)
    
    print(f"✅ Berhasil! File '{filename}' telah diperbarui.")
    print(f"📊 Total data: {len(data)} baris.")
    print("📅 Data terakhir:", data.iloc[-1]['Date'], "| Harga Close:", data.iloc[-1]['Close'])

if __name__ == "__main__":
    download_ulang_dataset()