# Laporan Tim 10 — Diagnosis Sumbatan Pompa dari Getaran dan Suara

Capstone Deep Learning, Ruang Cerdas Meja 5 Volt (Program Studi Sains Data ITERA), pembimbing **Christyan Tamaro Nadeak**.

## Ringkasan

Tim 10 membandingkan tiga keluarga model *deep learning* (**CNN 1D**, **RNN BiGRU**, **Denoising Autoencoder**) serta satu pembanding non-DL (**Random Forest + statistik & FFT**) pada kasus deteksi tingkat sumbatan selang pompa (`0%`, `50%`, `90%`) dari sinyal getaran IMU dan audio 1 detik (`sesi-20261117-074827`). Temuan utama: pemisahan acak dalam-blok (`S0`) menghasilkan F1-makro semu hingga `0.82–0.95` karena kebocoran sidik blok, sedangkan pada protokol jujur lintas-ulangan-blok (`S1`) dan penghilangan offset DC per jendela, **CNN getaran (122450042)** mencapai F1-makro tertinggi pada skrip reproduksi `run_all.py` (`0.6107 ± 0.0139` pada lingkungan PyTorch 2.15; `0.6059 ± 0.0019` pada hasil awal) disusul **Denoising AE (123450093)** sebesar `0.5528 ± 0.0122`, keduanya melampaui Random Forest (`0.3983 ± 0.0057`).

## Protokol

Perbandingan antar-jalur dijaga adil melalui aturan baku di `src/protokol/PROTOKOL.md`:
- **Split beku lintas-blok (`S1`):** `blok == 3` (seluruh kelas `90%`) ditahan sebagai data uji *hold-out*, `ulangan_blok == 1` menjadi data latih, dan `ulangan_blok == 2` menjadi data validasi. Diperiksa otomatis lewat `cek_anti_irisan_blok` (`tests/test_blok.py`).
- **Metrik & seed:** Metrik utama adalah `val_macro_f1` dan `val_acc` yang dihitung seragam lewat `src.common.evaluate`, dilaporkan sebagai rerata ± simpangan baku dari **3 seed** (`1, 2, 3`) dengan `data_hash` tunggal `18927fddda9a8aadcdd2422a792f3dd7`.
- **Anggaran komputasi & aturan data uji:** Seluruh pelatihan berjalan di **CPU laptop** (`< 60` detik per run, jauh di bawah batas 20 menit). Evaluasi data uji (`--final`) **dilarang** selama Sprint 2 dan hanya dijalankan sekali pada akhir oleh Penjaga Data.

## Hasil

Tabel komparasi pada validasi `S1` (3 seed, dari `reports/hasil_komparasi.md` melalui `python run_all.py --seeds 1 2 3`):

| Jalur | NIM | `n_val` | val Acc (rerata) | val F1-makro (rerata ± sd) | Durasi/run (s) | Status |
|---|---|---:|---:|---:|---:|---|
| Random Forest + FFT (non-DL) | `baseline` | 373 | 0.5013 | 0.3983 ± 0.0057 | ~12.1 | Selesai |
| CNN getaran (Conv1d, buang DC) | `122450042` | 282 | 0.6158 | **0.6107 ± 0.0139** | ~22.1 | Selesai (9.907 param) |
| RNN BiGRU (`X0` gabung bawaan) | `123450012` | 373 | 0.4701 | 0.3916 ± 0.0117 | ~53.8 | Selesai (`X2` audio: `0.7029 ± 0.0107` di catatan individu) |
| Denoising AE (Conv1D IMU, buang DC) | `123450093` | 373 | 0.5594 | 0.5528 ± 0.0122 | ~26.9 | Selesai (45.979 param) |
| Transfer Learning (`tl`) | `123450121` | — | — | — | — | Belum tersedia (masih kerangka template) |

*(Data uji `blok == 3` / `test_acc` belum dievaluasi karena `--final` ditahan untuk Penjaga Data pada tahap akhir.)*

**Analisis kesalahan per model:**
- **CNN (`122450042`):** Kesalahan `0% ↔ 50%` relatif seimbang; akurat pada daya pompa rendah (`PWM 150` → akurasi ~0.79) namun setara acak pada daya tinggi (`PWM 200/255`).
- **RNN (`123450012`):** Pada mode bawaan `X0` (getaran + audio), cabang getaran kipas yang tidak terbuang DC-nya mengganggu generalisasi (`0.3916`); ketika hanya memakai 16 pita Log-Mel audio (`X2`), F1-makro naik ke `0.7029 ± 0.0107`.
- **Autoencoder (`123450093`):** Pada validasi `S1`, prediksi condong ke kelas `0%` pada sebagian jendela `50%` (seed 3: `[[136, 46], [120, 71]]`), terutama ketika amplitudo getaran tidak cukup kontras dibanding derau antar-blok.

## Analisis

1. **Kebocoran sidik blok (Fakta eksperimen):** Baik diagnostik Penjaga Data (tebak ID blok F1 `0.96–0.98`, label acak `S0` F1 `0.9165`) maupun ablation AE (`S0` audio `0.8199` vs `S1` `0.4031`) membuktikan bahwa jendela dalam blok yang sama memiliki sidik latar/posisi yang sangat mudah dihafal.
2. **Hilangnya kanal pompa (Fakta eksperimen):** Pemeriksaan `imu.csv` menemukan `0` baris `imu == 'pompa'` (seluruhnya `imu == 'k'`, sensor kipas) serta 2 baris pesan non-numerik. Akibatnya, sinyal getaran hanya menangkap rambatan getaran pada meja/kipas.
3. **Peran offset DC & representasi (Interpretasi berbasis ablation):** Pada CNN dan AE getaran, menghilangkan offset DC tiap jendela menghilangkan bias posisi tempel sensor antar-blok (`AE`: `0.4005 → 0.5734` pada seed 1; `CNN`: `0.162 → 0.596`). Pada AE, penambahan galat rekonstruksi $\log(1+\text{MSE})$ menambah sinyal diskriminatif (`+0.0417` F1), sedangkan *fine-tuning* penuh pada 434 sampel memicu *overfitting* (`-0.0645` F1).

## Rekomendasi

Untuk **Purwarupa B-min (`inferensi.py`)**, jalur yang dipilih adalah **CNN getaran (`cnn_imu.onnx`, `122450042`)** dengan pertimbangan:
1. **Akurasi/F1 `S1` terbaik** pada `run_all.py` (`0.6107 ± 0.0139` vs AE `0.5528 ± 0.0122`, RNN `X0` `0.3916 ± 0.0117`, dan RF `0.3983 ± 0.0057`).
2. **Ukuran & latensi CPU paling ringkas:** berkas ONNX tunggal berukuran **`61.13 KB`** (40 KB pada ekspor PyTorch 2.5) dengan latensi inferensi CPU **`0.198 ms` mean (`0.196 ms` median)** via `onnxruntime`, lebih ringan dan lebih cepat dibandingkan `ae_imu.onnx` (`235.76 KB`, latensi mean `0.524 ms`).

**Batas berlaku (Status L3):** Karena validasi `S1` hanya memuat kelas `0%` dan `50%` (kelas `90%` belum diuji) dan `imu.csv` hanya merekam kanal kipas (`imu == 'k'`), purwarupa ini berfungsi sebagai **artefak diagnostik B-min** dan belum layak digunakan sebagai sistem penghenti pompa otomatis tanpa pengambilan data ulang dengan sensor pompa terkalibrasi dan pengacakan kondisi di dalam blok.

## Pembagian kerja

| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Abit Ahmad Oktarian | `122450042` | `cnn` | Integrator (`run_all.py`) | Jalur CNN, integrasi `run_all.py`, hasil & analisis kesalahan CNN |
| Anggi Puspita Ningrum | `123450012` | `rnn` | Penjaga Data & Evaluasi | Protokol `S1`, diagnostik mutu data, jalur RNN BiGRU & analisis `X2` |
| Syahrialdi Rachim Akbar | `123450093` | `ae` | Reproduksi & Demo | Jalur Denoising AE, purwarupa B-min `inferensi.py`, kompilasi `reports/tim.md` & `README.md` |
| Ahmad Farhan Ghani | `123450121` | `tl` | Analis Utama | Pembanding non-DL Random Forest + FFT (`src/protokol/baseline_rf.py`) |

**Komponen yang tidak tersedia:** Jalur **Transfer Learning (`123450121`)** masih berupa kerangka template sehingga gagal dijalankan pada `run_all.py` (karena `src/protokol/data.py` memerlukan argumen `folder_sesi`), dan jalur **Transformer** belum terisi karena tim beranggotakan 4 orang. Dampaknya, komparasi model hanya membandingkan 3 keluarga DL (CNN, RNN, AE) dan 1 pembanding non-DL (Random Forest).
