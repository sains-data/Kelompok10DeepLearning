# Capstone Deep Learning — Tim 10: Diagnosis Sumbatan Pompa dari Getaran dan Suara

Repositori Tim 10 untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model** (Program Studi
Sains Data ITERA, Data Science Workbench, Ruang Cerdas Meja 5 Volt), pembimbing Christyan Tamaro Nadeak.

- **Laporan Tim:** [reports/tim.md](reports/tim.md)
- **Catatan Penggunaan AI:** [AI_LOG.md](AI_LOG.md)
- **Tabel Komparasi Otomatis:** [reports/hasil_komparasi.md](reports/hasil_komparasi.md)
- **Protokol Evaluasi:** [src/protokol/PROTOKOL.md](src/protokol/PROTOKOL.md)
- **Ablation Pembanding Non-DL:** [results/nondl_ablation/ablation.md](results/nondl_ablation/ablation.md)

## Kasus & Pertanyaan yang Dijawab

- **Kasus:** sumbatan pada selang pompa menurunkan aliran dan membebani motor, tetapi sering tidak
  terlihat dari luar. Tim mengklasifikasikan **tingkat sumbatan 0 %, 50 %, dan 90 %** dari getaran
  badan pompa dan suara dalam **jendela 1 detik**. Purwarupanya memberi peringatan, dan mematikan
  pompa bila sumbatan berat terdeteksi beberapa detik berturut-turut.
- **Pertanyaan yang dijawab:**
  1. Apakah tingkat sumbatan dapat dikenali **lintas blok** (bukan sekadar menghafal sidik blok
     rekaman), dan modalitas mana yang membawa informasinya: getaran, suara, atau keduanya?
  2. Keluarga model mana (CNN, RNN, Autoencoder, dibanding pembanding non-DL) yang paling layak
     dijalankan ringan di CPU sebagai purwarupa (**B-min**)?

## Data Meja & Protokol Evaluasi

- **Sumber sesi:** `sesi-20261117-074827` (17 Nov 2026, 72/72 kondisi selesai). Daftar berkas dan
  `sha256` tercatat di [data/MANIFEST.json](data/MANIFEST.json).
- **Desain:** 72 kondisi = 2 ulangan blok × 3 blok × 12 kondisi (daya pompa 150/200/255 × 4 ulangan),
  20 detik per kondisi; setiap blok memakai satu tingkat sumbatan (klem bertanda 0/50/90 %).
- **Masukan:** getaran MPU6050 (baris `imu = k`, 6 kanal, 400 Hz; log sesi mencatat sensor dipindah ke
  badan pompa) dan audio diturunkan ke 16 kHz. Jendela 1 detik; detik pertama tiap kondisi dibuang.
- **Pemisahan lintas-blok (split S1, anti-leakage):**
  - Latih: `ulangan_blok == 1` (blok 1–2)
  - Validasi: `ulangan_blok == 2` (blok 1–2), 373 jendela (282 untuk jalur getaran setelah jendela
    dengan celah IMU dibuang)
  - Uji: `blok == 3`, ditahan dan **belum dievaluasi** di Sprint 2
- **`data_hash`:** `18927fddda9a8aadcdd2422a792f3dd7` (seragam di semua jalur).
- **Aturan:** normalisasi dihitung dari data latih saja; konfigurasi akhir dilaporkan sebagai rerata ±
  simpangan baku dari 3 seed (`1, 2, 3`); seluruh pelatihan di CPU laptop (< 1 menit per run).

## Jalur yang Dibandingkan & Hasil Komparasi (3 Seed)

Metrik utama: F1-makro validasi S1 (dari `python run_all.py --seeds 1 2 3`).

| NIM | Jalur | Model | n_seed | val_acc (rerata) | val_macro_f1 (rerata ± sd) |
|---|---|---|---:|---:|---:|
| `baseline` | Non-DL (batas bawah) | Random Forest, 72 fitur statistik + FFT | 3 | 0.5013 | 0.3983 ± 0.0057 |
| `122450042` | `cnn` | CNN getaran (Conv1d, buang offset DC) | 3 | 0.6158 | **0.6107 ± 0.0139** |
| `123450012` | `rnn` | BiGRU (`X0` getaran + suara) | 3 | 0.4701 | 0.3916 ± 0.0117 |
| `123450093` | `ae` | Denoising Autoencoder Conv1d + galat rekonstruksi | 3 | 0.5594 | 0.5528 ± 0.0122 |
| `123450121` | `tl` | Transfer learning | — | — | belum tersedia |

Rincian tiap jalur ada di `models/<nim>/catatan.md` dan laporan perorangan `reports/individu/<nim>.md`.

### Temuan utama

- **Sidik blok, bukan sumbatan.** Pada pemisahan acak dalam-blok (S0) model mudah mencapai F1 0,82–0,95,
  tetapi pada S1 angkanya turun tajam. Random Forest di S1 (0,396) bahkan di bawah patokan label acak
  (0,475 ± 0,044): fitur amplitudo menghafal kondisi tiap blok.
- **Membuang offset DC per jendela** adalah kunci jalur getaran: CNN naik dari 0,16 ke 0,60, AE dari
  0,40 ke 0,57.
- **Getaran lebih informatif daripada suara** pada CNN, AE, dan Random Forest; pada RNN, varian audio
  saja (`X2`, 0,70 ± 0,01) yang terbaik, sehingga peran suara masih perlu diuji lebih lanjut.

## Purwarupa B-min

```bash
python inferensi.py
```

- **Jalur terpilih:** CNN getaran (`122450042`), `results/purwarupa/cnn_imu.onnx`. Dipilih karena
  F1-makro S1 tertinggi (0,6107 ± 0,0139) **dan** paling ringan: ukuran ONNX **61,13 KB**, latensi CPU
  **0,198 ms** per jendela (`onnxruntime`), dibanding AE 235,76 KB dan 0,524 ms.
- **Contoh inferensi pada validasi S1** (`ulangan_blok == 2`, bukan blok uji):

| Indeks Val | Kondisi | Blok/UB | PWM | Label Asli | Prediksi | Prob | Aksi Purwarupa | Benar? |
|---:|---:|---|---:|---|---|---:|---|---|
| 169 | #51 | b2/ub2 | 150 | 0% | 0% | 0.7911 | NORMAL | Ya |
| 192 | #52 | b2/ub2 | 255 | 0% | 0% | 0.8158 | NORMAL | Ya |
| 40 | #39 | b1/ub2 | 150 | 50% | 50% | 0.7328 | PERINGATAN_SEDANG | Ya |
| 100 | #46 | b1/ub2 | 200 | 50% | 0% | 0.6617 | NORMAL | Tidak |
| 64 | #44 | b1/ub2 | 255 | 50% | 0% | 0.6189 | NORMAL | Tidak |

## Batas Berlaku Data

- Validasi S1 hanya memuat kelas **0 % dan 50 %**, karena seluruh kelas 90 % berada di blok 3 (uji).
  Kemampuan mengenali sumbatan berat belum teruji.
- Setiap blok berimpit dengan satu tingkat sumbatan, sehingga perbedaan antar-blok (posisi sensor,
  tinggi air, klem) dapat tercampur dengan efek sumbatan.
- Data IMU memiliki celah karena koneksi Wi-Fi ESP32 terputus; jendela dengan isi IMU < 90 % dibuang.
- Hanya satu sesi rekaman. Purwarupa berstatus diagnostik B-min dan belum layak dipakai di lapangan.

## Anggota Tim 10

| Anggota | NIM | Jalur | Peran |
|---|---|---|---|
| Abit Ahmad Oktarian | 122450042 | `cnn` | Integrator |
| Anggi Puspita Ningrum | 123450012 | `rnn` | Penjaga Data & Evaluasi |
| Syahrialdi Rachim Akbar | 123450093 | `ae` | Reproduksi & Demo |
| Ahmad Farhan Ghani | 123450121 | `tl`, pembanding non-DL | Analis Utama |

## Cara Menjalankan Ulang

```bash
git clone https://github.com/sains-data/Kelompok10DeepLearning.git
cd Kelompok10DeepLearning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Data (satu kali): unduh dari Workbench, Meja 5 Volt → Data meja →
# "17 Nov 2026, 07.48–08.30 · Eksperimen · tim 10" (tim10_sesi-20261117-074827.tar.gz, 211,5 MB)
tar -xzf tim10_sesi-20261117-074827.tar.gz -C data/

python -m pytest -q tests            # cek protokol anti-irisan blok

# Semua jalur + pembanding non-DL, 3 seed (±3 menit CPU) -> reports/hasil_komparasi.md
python run_all.py --seeds 1 2 3

# Purwarupa B-min: ukuran ONNX, latensi, 5 contoh inferensi
python inferensi.py

# Ablation pembanding non-DL -> results/nondl_ablation/
python analisis/nondl_ablation.py
```

(Pada Windows PowerShell, aktifkan virtual environment dengan `.venv\Scripts\Activate.ps1`.)

Struktur repositori dan aturan starter dosen: [docs/panduan-starter.md](docs/panduan-starter.md).

Lisensi: MIT.
