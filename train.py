import pandas as pd
import numpy as np
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# --- 1. KONFIGURASI FILE ---
# Ganti 'data_training.xlsx' dengan nama file Anda yang ada di folder yang sama
input_file = "source_data/simanji.xlsx" 
nama_model = "model_data/model_klasifikasi_2_fitur.joblib"
nama_output = "output_data/Hasil_Training_ML.xlsx"

# Cek apakah file ada
if not os.path.exists(input_file):
    print(f"Error: File '{input_file}' tidak ditemukan di folder ini!")
else:
    # --- 2. MEMBACA DATA ---
    print(f"Sedang membaca file: {input_file}")
    df_input = pd.read_excel(input_file)

    # Sesuaikan nama kolom di bawah ini dengan file Excel Anda
    kolom_x1 = 'nama'  
    kolom_x2 = 'bidang'  
    kolom_y = 'standar_alat_tsj_revisi'   

    # Membersihkan data dari nilai kosong
    df_input = df_input.dropna(subset=[kolom_x1, kolom_x2, kolom_y])

    X_train_data = df_input[[kolom_x1, kolom_x2]]
    y_target_data = df_input[kolom_y].astype(str)

    # --- 3. MEMBUAT DAN MELATIH MODEL ---
    print("Memulai proses training model...")
    
    # Preprocessor untuk menangani 2 kolom teks
    preprocessor = ColumnTransformer([
        ('tfidf1', TfidfVectorizer(ngram_range=(1, 2)), kolom_x1),
        ('tfidf2', TfidfVectorizer(ngram_range=(1, 2)), kolom_x2)
    ])

    # Pipeline Utama
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ])

    model_pipeline.fit(X_train_data, y_target_data)
    print("Training selesai!")

    # --- 4. MENYIMPAN MODEL ---
    joblib.dump(model_pipeline, nama_model)
    print(f"Model berhasil disimpan: {nama_model}")

    # --- 5. PREDIKSI DAN EXPORT HASIL ---
    print("Membuat laporan hasil training...")
    hasil_prediksi = model_pipeline.predict(X_train_data)
    probabilitas = model_pipeline.predict_proba(X_train_data)
    skor_keyakinan = [np.max(p) * 100 for p in probabilitas]

    df_hasil = pd.DataFrame({
        'Fitur 1': df_input[kolom_x1],
        'Fitur 2': df_input[kolom_x2],
        'Target Asli': y_target_data,
        'Prediksi Model': hasil_prediksi,
        'Confidence (%)': skor_keyakinan
    })

    df_hasil.to_excel(nama_output, index=False)
    print(f"Laporan berhasil disimpan: {nama_output}")
    print("\nProses Selesai!")