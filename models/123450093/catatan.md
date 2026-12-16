# Catatan Model 123450093 — Jalur Autoencoder (`ae`)

Reproduksi konfigurasi akhir:

```bash
python models/123450093/run.py --seed 1
python models/123450093/run.py --seed 2
python models/123450093/run.py --seed 3
```

Atau jalankan seluruh jalur tim sekaligus: `python run_all.py --seeds 1 2 3`.

## 1. Data dan Split (`models/123450093/data_ae.py`)

- **Sesi primer:** `data/sesi-20261117-074827` (`data_hash`: `18927fddda9a8aadcdd2422a792f3dd7`).
- **Diagnostik kanal IMU:** Kolom `imu == 'pompa'` berjumlah 0 baris; seluruh rekaman IMU berlabel `imu == 'k'` (sensor kipas). Baris komentar non-numerik dibersihkan dengan `pd.to_numeric(..., errors="coerce").dropna(...)`.
- **Jendela & praproses:** Jendela 1 detik tanpa tumpang-tindih setelah membuang 1 detik pertama per kondisi (`BUANG_AWAL_DETIK = 1.0`). Sinyal IMU diinterpolasi ke 400 Hz (`[6, 400]`); audio di-resample ke 16 kHz menjadi spektrogram Log-Mel `[32, 32]`. Untuk getaran IMU, offset DC tiap jendela dikurangkan per kanal (`buang_dc_imu=True`), lalu Z-score dihitung **hanya dari data latih**.
- **Split S1 (lintas-ulangan-blok):** `blok == 3` ditahan sebagai uji (`n = 365`, kelas `90%`, tidak disentuh di Sprint 2); `ulangan_blok == 1` sebagai latih (`n = 434`, kelas `0%`: 224, `50%`: 210); `ulangan_blok == 2` sebagai validasi (`n = 373`, kelas `0%`: 182, `50%`: 191). Diverifikasi dengan `cek_anti_irisan_blok` (`tests/test_blok.py`).

## 2. Arsitektur Autoencoder (`models/123450093/run.py`)

- **Tahap 1 (Denoising Autoencoder tak terawasi, 35 epoch):**
  - *Encoder* Conv1D (`6 → 16 → 32 → 48` dengan kernel 5, stride 2, `BatchNorm1d`, `ReLU`, `Dropout 0.15`) → `AdaptiveAvgPool1d(4)` → `Linear(192, 16)` menghasilkan vektor laten $z \in \mathbb{R}^{16}$.
  - *Decoder* simetris (`Linear(16, 48×25)` → 3 tahap `Upsample` + `Conv1d` kembali ke `[6, 400]`) dilatih meminimalkan MSE rekonstruksi terhadap sinyal bersih ketika masukan diberi derau Gaussian $\mathcal{N}(0, 0.05^2)$.
- **Tahap 2 (Klasifikasi berbasis representasi laten + galat rekonstruksi, 60 epoch):**
  - Bobot *encoder-decoder* **dibekukan** (`finetune=False`). Fitur klasifikasi menggabungkan vektor laten $z$ (16 dimensi) dan skor galat rekonstruksi $\log(1 + \text{MSE})$ (1 dimensi) menjadi 17 fitur, lalu dipetakan oleh kepala MLP (`LayerNorm → Dropout(0.15) → Linear(17, 32) → ReLU → Dropout(0.15) → Linear(32, 3)`) dengan `CrossEntropyLoss` berbobot kelas.
  - Total parameter: **45.979**. Pada inferensi validasi S1, logit dimasking ke kelas yang ada pada data latih (`0%` dan `50%`).

## 3. Alasan Pemilihan Optimizer & Regularisasi

- **Optimizer (Modul 03):** `AdamW` (`lr_ae=2e-3`, `lr_cls=3e-3`, `weight_decay=1e-4`) dengan `CosineAnnealingLR`. `AdamW` memisahkan *weight decay* dari pembaruan gradien adaptif sehingga konvergensi stabil di antara lapisan konvolusi dan linear yang berskala gradien berbeda pada dataset kecil (434 jendela).
- **Regularisasi (Modul 04):** Kombinasi *weight decay* (`1e-4`), `Dropout(0.15)`, *BatchNorm1d*/*LayerNorm*, serta **derau Gaussian denoising (`noise=0.05`)** pada masukan *encoder* agar representasi laten tidak menghafal fluktuasi acak tiap blok.

## 4. Pencarian Hyperparameter (S1, Seed 1)

Skrip `python models/123450093/eksperimen_ablation.py` menguji 18 konfigurasi pada `S1` (seed 1), lalu menguji 3 kandidat terbaik dengan 3 seed (`results/123450093/ablation_summary.json`).

| Modal | `latent` | `dropout` | `noise` | val Acc (seed 1) | val F1-makro (seed 1) |
|---|---:|---:|---:|---:|---:|
| `imu` | 16 | 0.15 | 0.00 | 0.5228 | 0.5210 |
| `imu` | 16 | 0.15 | 0.05 | 0.5657 | 0.5654 |
| `imu` | 16 | 0.30 | 0.00 | 0.5630 | 0.5550 |
| `imu` | 16 | 0.30 | 0.05 | 0.5845 | 0.5734 |
| `imu` | 24 | 0.15 | 0.00 | 0.5469 | 0.5450 |
| `imu` | 24 | 0.15 | 0.05 | 0.5496 | 0.5441 |
| `imu` | 24 | 0.30 | 0.00 | 0.5496 | 0.5388 |
| `imu` | 24 | 0.30 | 0.05 | 0.5442 | 0.5402 |
| `audio` | 16 | 0.15 | 0.00 | 0.5013 | 0.3872 |
| `audio` | 16 | 0.15 | 0.05 | 0.5040 | 0.3815 |
| `audio` | 16 | 0.30 | 0.00 | 0.4879 | 0.3325 |
| `audio` | 16 | 0.30 | 0.05 | 0.5147 | 0.3837 |
| `audio` | 24 | 0.15 | 0.00 | 0.5308 | 0.4682 |
| `audio` | 24 | 0.15 | 0.05 | 0.4692 | 0.3513 |
| `audio` | 24 | 0.30 | 0.00 | 0.5040 | 0.3740 |
| `audio` | 24 | 0.30 | 0.05 | 0.5791 | 0.5029 |
| `gabung` | 16 | 0.25 | 0.05 | 0.5442 | 0.4732 |
| `gabung` | 24 | 0.25 | 0.05 | 0.4960 | 0.4003 |

Uji 3 seed untuk tiga kandidat teratas pada `S1` (`imu`, `latent=16`):

| Kandidat | val F1-makro (3 seed) | val Acc (3 seed) |
|---|---:|---:|
| **`imu`, `latent=16`, `dropout=0.15`, `noise=0.05`** | **0.5528 ± 0.0122** | **0.5594 ± 0.0056** |
| `imu`, `latent=16`, `dropout=0.30`, `noise=0.00` | 0.5410 ± 0.0133 | 0.5585 ± 0.0056 |
| `imu`, `latent=16`, `dropout=0.30`, `noise=0.05` | 0.5355 ± 0.0334 | 0.5514 ± 0.0322 |

Dipilih `imu`, `latent=16`, `dropout=0.15`, `noise=0.05` karena memiliki rerata F1-makro tertinggi dan simpangan antar-seed terkecil (`± 0.0122`).

## 5. Eksperimen Ablation (Sprint 2, Seed 1)

### Ablation 1 — Validasi Dalam-Blok (`S0`) vs Lintas-Blok (`S1`)

| Modalitas (`latent=24, dropout=0.25, noise=0.05`) | `S0` F1-makro | `S0` Acc | `S1` F1-makro | `S1` Acc |
|---|---:|---:|---:|---:|
| `gabung` (`X0`) | 0.6755 | 0.6770 | 0.4003 | 0.4960 |
| `imu` (`X1`) | 0.5045 | 0.5217 | 0.5780 | 0.5845 |
| `audio` (`X2`) | 0.8199 | 0.8199 | 0.4031 | 0.5228 |

**Kesimpulan:** Pada `S0` (acak dalam-blok), *Autoencoder* audio mencapai F1 `0.8199` lalu anjlok ke `0.4031` pada `S1` lintas-blok, membuktikan bahwa rekonstruksi audio di `S0` menghafal akustik latar/sidik blok daripada tingkat sumbatan.

### Ablation 2 — Kontribusi Modalitas pada `S1`

| Kode Modalitas | Deskripsi | Konfigurasi AE | val Acc | val F1-makro |
|---|---|---|---:|---:|
| `X0` (`gabung`) | IMU + Audio Log-Mel | `latent=16, dropout=0.25, noise=0.05` | 0.5442 | 0.4732 |
| `X1` (`imu`) | Getaran IMU 6 kanal (buang DC) | `latent=16, dropout=0.15, noise=0.05` | 0.5657 | **0.5654** |
| `X2` (`audio`) | Audio Log-Mel 32×32 | `latent=24, dropout=0.30, noise=0.05` | 0.5791 | 0.5029 |

**Kesimpulan:** Pada arsitektur *Autoencoder* tak terawasi ini, modalitas getaran terbuang-DC (`X1`) menghasilkan representasi lintas-blok paling konsisten (`0.5654` di seed 1) dibanding audio (`0.5029`) atau gabungan (`0.4732`) yang rekonstruksinya mudah terdistraksi oleh variasi latar antar-blok.

### Ablation 3 — Filter Daya (`D0` vs `D1`), Offset DC, dan Desain AE (`S1`, Seed 1)

| Varian | Perubahan dari Acuan (`imu, z=16, d=0.30, n=0.05`) | `n_val` | val Acc | val F1-makro |
|---|---|---:|---:|---:|
| Acuan (`D0`) | Semua daya (150/200/255), buang DC, pakai `err_rek`, encoder beku | 373 | 0.5845 | **0.5734** |
| `D1` (daya 255 saja) | Hanya `pompa == 255` | 131 | 0.4885 | 0.4708 |
| Tanpa galat rekonstruksi | Hanya vektor laten $z$ tanpa $\log(1+\text{MSE})$ | 373 | 0.5442 | 0.5317 |
| Fine-tune encoder | Encoder ikut dilatih saat klasifikasi (48,4 dtk) | 373 | 0.5362 | 0.5089 |
| IMU tanpa buang DC | Offset gravitasi/tempelan tidak dikurangkan | 373 | 0.5013 | 0.4005 |
| Audio dengan buang DC | Pengurangan rerata per jendela pada Log-Mel (`z=24, d=0.30`) | 373 | 0.5228 | 0.4101 |

**Kesimpulan:** Membuang offset DC IMU (`+0.1729` F1), membekukan *encoder* saat klasifikasi (`+0.0645` F1), mempertahankan seluruh taraf daya `D0` (`+0.1026` F1), serta menyertakan galat rekonstruksi (`+0.0417` F1) seluruhnya terbukti meningkatkan generalisasi lintas-blok pada *Autoencoder*.

## 6. Hasil Akhir 3 Seed (`S1`, `imu`, `latent=16`, `dropout=0.15`, `noise=0.05`)

| Seed | val Acc | val F1-makro | Durasi (s) | Matriks Kebingungan (`0%` / `50%`) |
|---:|---:|---:|---:|---|
| 1 | 0.5657 | 0.5654 | 25.57 | `[[110, 72], [90, 101]]` |
| 2 | 0.5576 | 0.5520 | 25.36 | `[[125, 57], [108, 83]]` |
| 3 | 0.5550 | 0.5410 | 29.78 | `[[136, 46], [120, 71]]` |
| **Rerata ± SD** | **0.5594 ± 0.0056** | **0.5528 ± 0.0122** | **26.90** | — |

- **Ukuran ONNX & Latensi CPU (`results/123450093/ae_imu.onnx`):** `235.8 KB` (`45.979` parameter), latensi inferensi CPU `0.407 ms` per jendela via `onnxruntime` (`1.809 ms` pada PyTorch eager).
- **Keterbatasan:** Validasi `S1` hanya memuat kelas `0%` dan `50%` (kelas `90%` ditahan di blok uji `3`); rekaman `imu.csv` tidak memiliki kanal `imu == 'pompa'` (hanya `imu == 'k'`); serta pemilihan hyperparameter menggunakan data validasi yang sama sehingga performa pada `blok 3` baru dapat dipastikan saat evaluasi `--final`.
