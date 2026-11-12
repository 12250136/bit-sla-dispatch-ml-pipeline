# 🛡️ bit-sla-dispatch-ml-pipeline
**Sistem Peringatan Dini Risiko Pelanggaran Service Level Agreement (SLA) Tiket Dukungan Teknis TI Berbasis Machine Learning & Microservice FastAPI–Streamlit**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4.2-orange.svg)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Optuna-3.6.1-blueviolet.svg)](https://optuna.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35.0-FF4B4B.svg)](https://streamlit.io/)

Repositori resmi **Proposal Ujian Tengah Semester (UTS)** Mata Kuliah **Pembelajaran Mesin (S1 - 3 SKS)**, Semester Gasal 2026/2027, **Universitas Nusa Mandiri**.

---

## 👥 Identitas Tim Peneliti (Kelompok 04 — Kelas 12.8A.12 / KG.043.10.A)

| No | NIM | Nama Lengkap Mahasiswa | Peran & Tanggung Jawab Teknis |
| :---: | :---: | :--- | :--- |
| 1 | `12250166` | **Cristina Putri** | Ketua Tim, Desain Arsitektur Pipeline & Kalibrasi Decision Threshold |
| 2 | `12250141` | **Radik Dwiyoga** | Eksperimen Optimasi Hiperparameter Bayesian (Optuna) & Validasi Silang |
| 3 | `12250136` | **Yohana Basuki** | Evaluasi Confusion Matrix, Analisis Risiko Bisnis, Penyusunan Proposal UTS & Dokumentasi Repositori |

- **Dosen Pengampu:** Dr. Irwansyah Saputra, M.Kom. (NIP: 201909149)
- **Objek Studi Kasus:** PT Bringin Inti Teknologi (BIT) — Divisi IT Operational (*Digital Infrastructure & IT Operations / DIIO SME*)
- **Tautan Repositori GitHub:** [https://github.com/12250136/bit-sla-dispatch-ml-pipeline](https://github.com/12250136/bit-sla-dispatch-ml-pipeline)

---

## 🎯 Ringkasan Riset & Metodologi Anti-Leakage

Penelitian ini merancang **Ticket Dispatching Risk Model** untuk memprediksi potensi pelanggaran SLA (`Target_SLA_Breach`) pada saat tiket dukungan teknis TI pertama kali dibuka (*pre-dispatching phase*), tanpa melibatkan atribut pasca-kejadian (*Resolution Timestamp*) dan mematuhi ketentuan perlindungan data pribadi **UU PDP No. 27 Tahun 2022**.

1. **Tata Kelola Data & Split-Before-Transform:**
   - Total dataset valid: **$N = 682$ tiket** (Kelas 0 / *SLA Met*: 548 tiket [80,35%]; Kelas 1 / *SLA Breached*: 134 tiket [19,65%]; rasio ketimpangan $4,09 : 1$).
   - Pemisahan *Stratified Split 80:20* (`random_state=42`): **$N_{\text{train}} = 545$** dan **$N_{\text{test}} = 137$** (*unseen test set*).
2. **ColumnTransformer 3 Jalur Paralel (Total 42 Fitur):**
   - **9 Fitur Numerik** (`Daily_Ticket_Load`, `Engineer_Queue_Load`, `Hour_Created`, `Day_Of_Week`, `Is_Weekend`, `Text_Char_Length`, `Text_Word_Count`, `Initial_Priority_Score`, `Historical_Component_Risk`): `SimpleImputer(strategy='median')` + `RobustScaler()`.
   - **3 Fitur Kategorikal** (`Infrastructure_Domain`, `Ticket_Type`, `Client_Segment`): `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore')` (17 kolom).
   - **1 Fitur Teks Keluhan** (`Ticket_Summary`): `TfidfVectorizer(ngram_range=(1, 2), max_features=16)` (16 unigram-bigram).
3. **Optimasi Bayesian Optuna (30 Trials, 5-Fold Stratified CV):**
   - Konfigurasi terbaik **Trial #17** meningkatkan skor 5-Fold CV F1-Macro dari **84,72%** (Baseline Tugas 03) menjadi **87,98%** (`n_estimators=290`, `max_depth=13`, `min_samples_split=6`, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight='balanced_subsample'`).
4. **Kalibrasi Decision Threshold Out-Of-Fold ($Th = 0,35$) & Mitigasi Human-in-the-Loop:**
   - Pergeseran ambang keputusan dari baku `0,50` ke titik optimal OOF **`0,35`** mengeliminasi seluruh kegagalan deteksi pada data uji (**Recall Kelas 1 = 100,00%**, **$FN = 0$**, **$TP = 27/27$**, **$F_2\text{-Score} = 91,22\%$**, **ROC-AUC = 0,9721**, **PR-AUC = 0,8917**), menangkap kasus *borderline* seperti `TICKET_0119` ($p=0,4379$) dan `TICKET_0524` ($p=0,4438$).

---

## 📊 Ringkasan Kinerja Model pada Unseen Test Set ($N_{\text{test}} = 137$)

| Metrik Evaluasi | Default Threshold ($Th = 0,50$) | Optimal OOF Threshold ($Th = 0,35$) | Dampak Operasional BIT |
| :--- | :---: | :---: | :--- |
| **ROC-AUC / PR-AUC** | `0,9721` / `0,8917` | `0,9721` / `0,8917` | Diskriminasi probabilitas sangat tinggi |
| **Recall (Kelas 1 - Breached)** | `92,59%` (25/27) | **`100,00%` (27/27)** | **Zero Missed SLA Breach** |
| **False Negative (FN)** | `2 kasus` | **`0 kasus`** | Menghindari denda kontrak SLA perbankan |
| **Precision (Kelas 1)** | `73,53%` | `67,50%` | Trade-off terkendali (FP = 13 tiket) |
| **Macro F1-Score** | `88,40%` | `87,16%` | Keseimbangan performa lintas kelas |
| **Weighted F1-Score** | `92,30%` | `91,13%` | Stabilitas populasi keseluruhan |

---

## 📁 Struktur Direktori Repositori

```text
bit-sla-dispatch-ml-pipeline/
├── README.md                      # Dokumentasi utama repositori & panduan reproduktifitas
├── requirements.txt               # Daftar dependensi & versi pustaka untuk reproduktifitas lingkungan
├── train_pipeline.py              # Pelatihan CRISP-DM, Optuna 30 trials, OOF calibration & serialisasi
├── api.py                         # Microservice REST API FastAPI (/predict, /batch-predict, /health)
├── app.py                         # Portal Web Interaktif Streamlit dengan mekanisme Human-in-the-Loop
├── test_api.py                    # Pengujian otomatis validasi Pydantic, edge cases & benchmark latensi
├── model_final_bit_sla.joblib     # Artefak tunggal Pipeline terlatih (ColumnTransformer + Tuned RF)
├── model_metadata.json            # Spesifikasi parameter model, threshold operasional & skema fitur
├── optuna_trials_history.csv      # Log riwayat lengkap 30 trial optimasi Optuna
├── Dockerfile                     # Konfigurasi containerisasi microservice FastAPI
├── .gitignore                     # Aturan eksklusi berkas sensitif sesuai UU PDP No. 27 Tahun 2022
├── data/
│   └── bit_sla_tickets_anonymized_sample.csv  # Sampel data teranonimisasi untuk uji reproduktifitas
└── figures/
    ├── confusion_matrix_comparison_th50_vs_th35.png
    └── roc_pr_curves_calibrated.png
```

---

## ⚙️ Panduan Instalasi & Reproduktifitas Lingkungan (*Environment Reproduction*)

### 1. Kloning Repositori & Buat Virtual Environment
```bash
git clone https://github.com/12250136/bit-sla-dispatch-ml-pipeline.git
cd bit-sla-dispatch-ml-pipeline

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate
```

### 2. Instalasi Dependensi
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Reproduksi Pelatihan Model & Kalibrasi Threshold
```bash
python train_pipeline.py
```
Perintah ini akan mengeksekusi validasi silang *Stratified 5-Fold*, mencatat `optuna_trials_history.csv`, menyimpan artefak `model_final_bit_sla.joblib`, dan memperbarui `model_metadata.json`.

### 4. Pengujian Otomatis API & Benchmark Latensi
```bash
python test_api.py
```

### 5. Menjalankan Layanan Microservice (FastAPI) & Portal Web (Streamlit)
- **Jalankan Backend REST API FastAPI (Port 8000):**
  ```bash
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload
  ```
  Dokumentasi interaktif Swagger UI tersedia di `http://localhost:8000/docs`.
- **Jalankan Frontend Portal Web Streamlit (Port 8501):**
  ```bash
  streamlit run app.py
  ```
