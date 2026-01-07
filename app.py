from flask import Flask, request, jsonify, send_file # Tambahkan send_file
from flask_restful import Resource, Api
import joblib
import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

app = Flask(__name__)
api = Api(app)

# Konfigurasi Nama File
NAMA_MODEL = "model_training_simanji_ai.joblib"
NAMA_LAPORAN = "laporan_hasil_training.xlsx"

# --- 1. RESOURCE UNTUK TRAINING ---
class Trainer(Resource):
    def post(self):
        try:
            file = request.files['file']
            if not file:
                return {"status": "error", "message": "No file uploaded"}, 400
            
            df = pd.read_excel(file)
            
            kolom_x1 = 'nama'
            kolom_x2 = 'bidang'
            kolom_y = 'standar_alat_tsj_revisi'
            
            df = df.dropna(subset=[kolom_x1, kolom_x2, kolom_y])
            X = df[[kolom_x1, kolom_x2]]
            y = df[kolom_y].astype(str)

            preprocessor = ColumnTransformer([
                ('tfidf1', TfidfVectorizer(ngram_range=(1, 2)), kolom_x1),
                ('tfidf2', TfidfVectorizer(ngram_range=(1, 2)), kolom_x2)
            ])

            model_pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('clf', RandomForestClassifier(n_estimators=100, random_state=42)),
            ])

            model_pipeline.fit(X, y)
            joblib.dump(model_pipeline, NAMA_MODEL)

            # --- BAGIAN BARU: BUAT LAPORAN TRAINING ---
            y_pred = model_pipeline.predict(X)
            prob = model_pipeline.predict_proba(X)
            confidence = [np.max(p) * 100 for p in prob]

            df_laporan = df.copy()
            df_laporan['Prediksi_Model'] = y_pred
            df_laporan['Confidence_Score'] = confidence
            df_laporan.to_excel(NAMA_LAPORAN, index=False)
            
            return {
                "status": "success", 
                "message": "Model berhasil dilatih",
                "download_model_url": "/download-model",
                "download_report_url": "/download-report"
            }, 200
        except Exception as e:
            return {"status": "error", "message": str(e)}, 500

# --- 2. RESOURCE UNTUK PREDIKSI ---
class Predictor(Resource):
    def post(self):
        if not os.path.exists(NAMA_MODEL):
            return {"status": "error", "message": "Model belum ada."}, 404
        
        try:
            model = joblib.load(NAMA_MODEL)
            json_data = request.get_json()
            data_list = json_data['data']
            
            df_input = pd.DataFrame(data_list)
            predictions = model.predict(df_input)
            probabilities = model.predict_proba(df_input)
            
            results = []
            for i in range(len(predictions)):
                confidence = np.max(probabilities[i]) * 100
                results.append({
                    "prediksi": str(predictions[i]),
                    "confidence": f"{confidence:.2f}%"
                })
            
            return {"status": "success", "results": results}, 200
        except Exception as e:
            return {"status": "error", "message": str(e)}, 400

# --- 3. ENDPOINT UNTUK DOWNLOAD FILE ---

@app.route('/download-model', methods=['GET'])
def download_model():
    if os.path.exists(NAMA_MODEL):
        return send_file(NAMA_MODEL, as_attachment=True)
    return jsonify({"status": "error", "message": "File model tidak ditemukan"}), 404

@app.route('/download-report', methods=['GET'])
def download_report():
    if os.path.exists(NAMA_LAPORAN):
        return send_file(NAMA_LAPORAN, as_attachment=True)
    return jsonify({"status": "error", "message": "File laporan tidak ditemukan"}), 404

# --- 4. DAFTAR ENDPOINT ---
api.add_resource(Trainer, '/train')
api.add_resource(Predictor, '/predict')

if __name__ == '__main__':
    # Pastikan app ini dipanggil saat deploy (untuk Vercel)
    app.run(debug=True, port=5000)