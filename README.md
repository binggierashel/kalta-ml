# 🍈 Kalta Farm Melon ML API (Versi Ringan — Gemini Vision + Model Kebun)

Server REST API (**FastAPI + Google Gemini Vision API + OpenCV/scikit-learn**) untuk aplikasi **Kalta Dose (Flutter)** pada proyek **Kalta Farm Smart Autodosing IoT**.

Tanpa PyTorch dan tanpa CLIP lokal — penggunaan RAM < 200 MB sehingga bisa di-deploy **100% gratis di Render.com (Free Tier 512 MB RAM)** tanpa kartu kredit.

## Fitur Utama
- **Prediksi Fase Pertumbuhan Melon** (`1_semai` s.d. `5_siap_panen`) + rekomendasi **PPM / EC / pH** yang terhubung langsung ke tombol terapkan setpoint di aplikasi Flutter.
- **Prediksi Penyakit Daun Melon** (`sehat`, `embun_tepung`, `embun_bulu`, `antraknosa`, `virus_mosaik`, `gummy_stem_blight`).
- **AI Siap Pakai (Gemini Vision API):** Memakai SDK resmi `google-genai` (`gemini-4-hydrogen`) untuk validasi objek melon & klasifikasi awal yang akurat.
- **Dataset Kebun Sendiri (`POST /dataset/upload`) & Training Cepat (`POST /train`):** Ekstraksi fitur warna/tekstur OpenCV + `scikit-learn` selesai dalam 1–5 detik di CPU (`models/model_light_<task>.joblib`).
- **Backup Dataset Cloud Opsional (`hf_sync.py`):** Otomatis sinkron ke Hugging Face Dataset Repo (gratis) agar foto dataset & model tidak hilang saat Render restart.

---

## Cara Deploy Gratis ke Render.com (Tanpa Kartu Kredit)

### 1. Buat Gemini API Key (Gratis)
1. Buka https://aistudio.google.com/apikey lalu login dengan akun Google.
2. Klik **Create API key**, lalu salin kodenya (`AIza...`).

### 2. Push Folder ML Ini ke GitHub
Upload / push isi folder `ML/machinelearning_melon-main/machinelearning_melon-main` ke repositori GitHub Anda (bisa Public atau Private).

### 3. Deploy di Render.com (Free Tier)
1. Login ke https://dashboard.render.com memakai GitHub.
2. Klik **New + → Web Service** → pilih repositori GitHub Anda.
3. Isi pengaturan berikut (otomatis terbaca jika memakai `render.yaml`):
   - **Runtime:** `Python 3`
   - **Instance Type:** **Free ($0/month)**
   - **Build Command:** `pip install -r requirements-api.txt`
   - **Start Command:** `uvicorn api_server:app --host 0.0.0.0 --port $PORT`
4. Di bagian **Environment Variables**, tambahkan:
   - `GEMINI_API_KEY` = `<API key dari Google AI Studio>`
   - `GEMINI_MODEL` = `gemini-4-hydrogen`
   - *(Opsional agar dataset & model kebun permanen)*:
     - `HF_DATASET_REPO` = `<username-hf-anda>/kalta-farm-melon-dataset`
     - `HF_TOKEN` = `<Hugging Face Write Token>`
5. Klik **Create Web Service** dan tunggu ±2–3 menit sampai status **Live**.
6. Anda akan mendapat URL online seperti `https://kalta-farm-melon-ml.onrender.com`.

### 4. Hubungkan ke Aplikasi Flutter Kalta Dose (Tanpa Rebuild APK!)
1. Buka aplikasi **Kalta Dose** di HP → **Menu → AI Melon**.
2. Tekan ikon **Pengaturan (⚙️)** di kartu status Server ML.
3. Tempel URL Render Anda (`https://kalta-farm-melon-ml.onrender.com`) → tekan **Simpan & Tes Koneksi**.

---

## Menjalankan Lokal di Laptop (Untuk Uji Cepat)
```bash
pip install -r requirements-api.txt
set GEMINI_API_KEY=AIzaSy_API_KEY_ANDA
run_ml_api.bat
```
