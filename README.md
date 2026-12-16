# Tim 10 — Diagnosis sumbatan pompa dari getaran dan suara

Capstone Deep Learning, Ruang Cerdas Meja 5 Volt (Sains Data ITERA), pembimbing Christyan Tamaro Nadeak.

**Pertanyaan.** Dapatkah tingkat sumbatan selang pompa (0 %, 50 %, 90 %) dikenali dari getaran badan
pompa (MPU6050, 6 kanal, 400 Hz) dan suara (16 kHz) dalam jendela 1 detik? Purwarupanya mematikan
pompa bila sumbatan berat terdeteksi beberapa detik berturut-turut.

**Data.** Satu sesi meja 17 Nov 2026 (`sesi-20261117-074827`): 72 kondisi = 2 ulangan blok × 3 blok ×
12 kondisi (daya pompa 150/200/255 × 4 ulangan), 20 detik per kondisi. Setiap blok memakai satu
tingkat sumbatan. Protokol evaluasi ada di [`src/protokol/PROTOKOL.md`](src/protokol/PROTOKOL.md)
(split S1: blok 3 ditahan sebagai uji, ulangan blok 1 latih, ulangan blok 2 validasi).

## Reproduksi dari nol

```bash
git clone https://github.com/sains-data/Kelompok10DeepLearning.git
cd Kelompok10DeepLearning
python -m venv .venv && .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Unduh arsip sesi dari Workbench (Meja 5 Volt → Data meja → **17 Nov 2026, 07.48–08.30 ·
Eksperimen · tim 10**, berkas `tim10_sesi-20261117-074827.tar.gz`, 211,5 MB), lalu ekstrak ke `data/`:

```bash
tar -xzf tim10_sesi-20261117-074827.tar.gz -C data/
# hasilnya: data/sesi-20261117-074827/{label.csv, imu.csv, audio/, ...}
```

Satu perintah untuk semua jalur dan pembanding non-DL (3 seed, ±3 menit CPU):

```bash
python run_all.py --seeds 1 2 3
```

Tabel hasil dibangkitkan ke [`reports/hasil_komparasi.md`](reports/hasil_komparasi.md), salinan
`metrics.json` per seed ke `results/run_all/`. Data uji (blok 3) hanya dievaluasi sekali oleh
Penjaga Data pada sprint terakhir.

## Hasil sementara (validasi S1, F1-makro, 3 seed)

| Jalur | Anggota | val F1-makro | Catatan |
|---|---|---|---|
| CNN getaran (Conv1d) | 122450042 | 0,6107 ± 0,0139 (awal: 0,606 ± 0,002) | 9,9 ribu parameter, ONNX `61,13 KB` (40 KB PyTorch 2.5), latensi CPU `0,198 ms` |
| Denoising Autoencoder (Conv1d IMU) | 123450093 | 0,5528 ± 0,0122 | 46,0 ribu parameter, getaran buang-DC + galat rekonstruksi, ONNX `235,8 KB`, `0,41–0,52 ms` |
| RNN (BiGRU) | 123450012 | 0,3916 ± 0,0117 (`X0`) / 0,7029 ± 0,0107 (`X2`) | `X0` gabung pada `run_all.py`; `X2` audio saja pada catatan individu |
| Random Forest statistik + FFT (non-DL) | pembanding | 0,3983 ± 0,0057 | 72 fitur statistik + FFT (`n_val = 373`) |

Validasi S1 hanya memuat kelas 0 % dan 50 % karena seluruh kelas 90 % berada di blok uji. Angka
terbaru selalu ada di `reports/hasil_komparasi.md`; rincian tiap jalur ada di `models/<nim>/catatan.md`.

## Purwarupa B-min (`inferensi.py`)

Satu perintah untuk mengekspor/memuat ONNX, mengukur ukuran dan latensi CPU satu jendela, lalu menjalankan 5 contoh inferensi dari validasi S1 (`ulangan_blok == 2`, bukan blok uji 3):

```bash
python inferensi.py
```

- **Jalur terpilih:** `results/purwarupa/cnn_imu.onnx` (CNN getaran, `122450042`) — dipilih berdasarkan kombinasi **F1-makro S1 tertinggi pada `run_all.py`** (`0,6107 ± 0,0139` vs AE `0,5528 ± 0,0122`, RNN `X0` `0,3916 ± 0,0117`, RF `0,3983 ± 0,0057`), **ukuran ONNX paling ringkas** (`61,13 KB` tunggal dengan PyTorch 2.15; 40 KB di PyTorch 2.5), serta **latensi CPU tercepat** (`0,198 ms` mean / `0,196 ms` median pada `onnxruntime` CPU, dibanding `ae_imu.onnx` `235,76 KB`, `0,524 ms` mean).
- **Contoh inferensi validasi S1 (`ulangan_blok == 2`):**

| Indeks Val | Kondisi | Blok/UB | PWM | Label Asli | Prediksi | Prob | Aksi Purwarupa |
|---:|---:|---|---:|---|---|---:|---|
| 169 | #51 | b2/ub2 | 150 | 0% | 0% | 0.7911 | NORMAL (0%) |
| 192 | #52 | b2/ub2 | 255 | 0% | 0% | 0.8158 | NORMAL (0%) |
| 40 | #39 | b1/ub2 | 150 | 50% | 50% | 0.7328 | PERINGATAN_SEDANG (50%) |
| 100 | #46 | b1/ub2 | 200 | 50% | 0% | 0.6617 | NORMAL (0%) |
| 64 | #44 | b1/ub2 | 255 | 50% | 0% | 0.6189 | NORMAL (0%) |

> **Catatan L3 / Batas Purwarupa:** Validasi `S1` hanya menguji kelas `0%` dan `50%` (seluruh kelas `90%` ditahan di `blok == 3` untuk `--final`), dan `imu.csv` sesi 17 Nov 2026 hanya merekam sensor di posisi kipas (`imu == 'k'`). Purwarupa ini berstatus diagnostik B-min dan belum layak menggantikan sensor pompa terkalibrasi di lapangan.

---

# Capstone Deep Learning — panduan starter

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
