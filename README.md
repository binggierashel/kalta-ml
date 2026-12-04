# 🍈 Kalta Farm Melon ML API (100% Mandiri — Dataset Publik + Kebun Sendiri)

Server REST API (**FastAPI + OpenCV + scikit-learn**) untuk aplikasi **Kalta Dose (Flutter)** pada proyek **Kalta Farm Smart Autodosing IoT**.

- **Tanpa API Key AI eksternal** (tidak butuh Gemini API Key, tidak ada batas kuota).
- **Tanpa PyTorch / CLIP** (RAM < 150 MB → 100% gratis di **Render.com Free Tier**).
- **Alur Dataset Hibrida:** Mulai cepat dengan **dataset publik** (Kaggle / Roboflow / Mendeley), lalu terus tambah **foto asli kebun Kalta Farm** langsung dari kamera HP & latih ulang kapan saja dalam 2–5 detik.

---

## 1. Struktur Folder Dataset
Jalankan sekali di laptop untuk membuat semua folder kelas otomatis:
```bash
python import_dataset.py --init
```
Akan terbentuk folder berikut:
- **Fase Pertumbuhan (`dataset/fase/`):**
  - `1_semai`
  - `2_vegetatif`
  - `3_pembungaan`
  - `4_pembentukan_buah`
  - `5_siap_panen`
- **Penyakit Daun (`dataset/penyakit/`):**
  - `sehat`
  - `embun_tepung`
  - `embun_bulu`
  - `antraknosa`
  - `virus_mosaik`
  - `gummy_stem_blight`

## 2. Mengisi Dataset Publik Awal & Melatih Model
1. Unduh dataset publik daun/tanaman melon & cucurbit (mis. dari Kaggle / Roboflow — kata kunci: *melon leaf disease dataset*, *cucurbit leaf disease*, *melon growth stage*).
2. Salin/impor foto ke masing-masing folder kelas (ideal 30–150 foto per kelas):
   ```bash
   python import_dataset.py --import-dir "C:\Downloads\powdery_mildew" --task penyakit --label embun_tepung --limit 120
   ```
3. Latih kedua model secara lokal (±2–5 detik):
   ```bash
   python import_dataset.py --train-all
   ```
4. Unggah `dataset/` & `models/` ke **Hugging Face Dataset Repo (GRATIS)** agar server Render otomatis langsung memuatnya:
   ```bat
   set HF_DATASET_REPO=binggiershl/kalta-farm-melon-dataset
   set HF_TOKEN=hf_TOKEN_WRITE_ANDA
   python import_dataset.py --push-hf
   ```

## 3. Deploy Online Gratis di Render.com
1. Push folder ini ke GitHub, lalu hubungkan di https://dashboard.render.com (**Web Service → Free**).
   - **Build Command:** `pip install -r requirements-api.txt`
   - **Start Command:** `uvicorn api_server:app --host 0.0.0.0 --port $PORT`
2. Di **Render → Environment**, cukup isi 2 variabel untuk penyimpanan permanen dataset & model:
   - `HF_DATASET_REPO` = `binggiershl/kalta-farm-melon-dataset`
   - `HF_TOKEN` = `<Hugging Face Write Token>`
3. Setiap kali petani menambah foto asli kebun lewat tab **Dataset Kebun** di aplikasi **Kalta Dose** lalu menekan **Latih Model Kebun**, foto & model baru otomatis tersimpan permanen ke repo Hugging Face Dataset Anda.
