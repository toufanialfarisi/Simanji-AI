import pandas as pd
import joblib
import os

# --- 1. KONFIGURASI ---
nama_model = "model_data/model_klasifikasi_2_fitur.joblib"
# Nama file yang ingin diprediksi (pastikan kolomnya sama dengan saat training)
file_data_baru = "source_data/simanji.xlsx" 
output_prediksi = "output_data/Hasil_Prediksi_Baru.xlsx"

# --- 2. LOAD MODEL ---
if not os.path.exists(nama_model):
    print(f"Error: Model '{nama_model}' tidak ditemukan!")
else:
    print(f"Memuat model: {nama_model}...")
    model = joblib.load(nama_model)

    # --- 3. LOAD DATA BARU ---
    if not os.path.exists(file_data_baru):
        print(f"Error: File data baru '{file_data_baru}' tidak ditemukan!")
    else:
        df_baru = pd.read_excel(file_data_baru)

        # Pastikan nama kolom sama persis dengan saat training
        kolom_x1 = 'nama'
        kolom_x2 = 'bidang'

        # Cek apakah kolom tersedia di file baru
        if kolom_x1 in df_baru.columns and kolom_x2 in df_baru.columns:
            
            # Ambil data fitur
            X_new = df_baru[[kolom_x1, kolom_x2]].fillna("") # Isi kosong dengan string kosong

            # --- 4. PROSES PREDIKSI ---
            print("Melakukan prediksi...")
            prediksi = model.predict(X_new)
            
            # Mendapatkan probabilitas (Confidence Score)
            probabilitas = model.predict_proba(X_new)
            import numpy as np
            skor_keyakinan = [np.max(p) * 100 for p in probabilitas]

            # --- 5. SIMPAN HASIL ---
            df_baru['Prediksi_Model'] = prediksi
            df_baru['Confidence_Percent'] = skor_keyakinan

            df_baru.to_excel(output_prediksi, index=False)
            print(f"Prediksi selesai! Hasil disimpan di: {output_prediksi}")
            
            # Tampilkan 5 hasil pertama di console
            print("\nSamples Hasil Prediksi:")
            print(df_baru[[kolom_x1, kolom_x2, 'Prediksi_Model', 'Confidence_Percent']].head())
        else:
            print(f"Error: Kolom '{kolom_x1}' atau '{kolom_x2}' tidak ditemukan di file Excel!")