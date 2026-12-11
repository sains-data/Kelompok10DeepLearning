# Catatan model 122450042 — jalur CNN

Reproduksi: `python models/122450042/run.py --seed 1` (bawaan `--modal imu`, ±5 detik CPU),
atau semua jalur dan seed sekaligus: `python run_all.py`.

## Data dan split (`data_cnn.py`, mengikuti protokol S1 di `src/protokol/PROTOKOL.md`)

- Sesi primer 17 Nov 2026 (`data/sesi-20261117-074827`). Jendela 1 detik tanpa tumpang-tindih,
  detik pertama tiap kondisi dibuang.
- Kolom `imu` pada sesi ini bernilai `k`. Menurut `log.txt` sesi, MPU6050 dipindah ke badan pompa
  ("IMU (MPU6050, kolom imu=k) dipasang di: pompa"), jadi baris `k` berisi getaran pompa.
- Waktu IMU memakai jam ESP32 (`t_esp_ms`), karena `t_host` tertunda saat Wi-Fi tersendat.
  Jendela dengan isi IMU < 90 % dibuang: 890 dari 1.368 jendela dipakai.
- Audio terekam 48 kHz (rencana 16 kHz), diturunkan ke 16 kHz → log-mel 64 × 63.
- Split S1 tim: blok 3 ditahan sebagai uji (244 jendela, belum disentuh); latih = ulangan blok 1
  (364 jendela), validasi = ulangan blok 2 (282 jendela). Karena setiap blok hanya berisi satu
  tingkat sumbatan, latih dan validasi S1 hanya memuat kelas 0 % dan 50 %. Kelas 90 % seluruhnya ada
  di blok uji, sehingga prediksi validasi dibatasi pada kelas yang ada di data latih.

## Arsitektur

- Cabang IMU: 3 × (Conv1d → BatchNorm → ReLU → MaxPool), kanal 16/32/64, lalu global average pool.
- Cabang audio: 3 × (Conv2d 3×3 → BatchNorm → ReLU → MaxPool 2), kanal 16/32/64, lalu GAP.
- Kepala: Dropout 0,3 → Linear(3). `--modal imu|audio|gabung` memilih cabang.

## Alasan optimizer

AdamW (weight decay 1e-4) dengan cosine annealing, batch 32. Data latih kecil (364 jendela dari
23 kondisi), dan Adam stabil tanpa penyetelan momentum. Loss cross-entropy diberi bobot kelas
karena data latih tidak seimbang (204 vs 160).

## Regularisasi

Dropout 0,3, weight decay 1e-4, dan BatchNorm. Model sengaja kecil (9.907 parameter untuk IMU)
karena jumlah kondisi latih sedikit. Augmentasi belum dipakai.

## Pencarian hyperparameter (Sprint 2)

`python models/122450042/eksperimen.py` mencoba 27 kombinasi lr {3e-4, 1e-3, 3e-3} × dropout
{0; 0,3; 0,5} × epoch {15, 30, 60} pada seed 1 (tabel lengkap: `results/122450042/eksperimen.csv`,
ringkas: `eksperimen.md`). F1 validasi berkisar 0,53–0,62 (median 0,58). Selisih antar-konfigurasi
hampir sebesar variasi antar-seed, jadi tiga kandidat teratas diuji ulang dengan 3 seed:

| lr | epoch | dropout | val F1 (3 seed) |
|---|---|---|---|
| 3e-4 | 60 | 0,3 | **0,606 ± 0,002** |
| 3e-4 | 60 | 0,0 | 0,610 ± 0,012 |
| 1e-3 | 30 | 0,3 | 0,596 ± 0,018 (konfigurasi Sprint 1) |

Dipilih **lr 3e-4, 60 epoch, dropout 0,3**. Reratanya praktis sama dengan dropout 0, tetapi
simpangan antar-seed paling kecil, dan dropout tetap dipertahankan sebagai regularisasi untuk data
sekecil ini. Catatan jujur: pemilihan ini memakai data validasi yang sama dengan yang dilaporkan,
jadi angka validasi sedikit optimistis. Penilaian yang bersih baru dari data uji (`--final`).

## Ablation (Sprint 2, 3 seed, konfigurasi lr 1e-3 / 30 epoch)

| Modal | Buang offset DC | val F1-makro | val acc |
|---|---|---|---|
| **getaran (IMU)** | ya | **0,596 ± 0,018** | 0,606 ± 0,023 |
| gabung getaran + suara | ya | 0,416 ± 0,018 | 0,577 ± 0,005 |
| suara saja | ya | 0,363 ± 0,005 | 0,558 ± 0,002 |
| getaran (IMU) | tidak | 0,162 ± 0,014 | 0,177 ± 0,016 |
| gabung | tidak | 0,258 ± 0,011 | 0,340 ± 0,016 |
| suara saja | tidak | 0,369 ± 0,011 | 0,556 ± 0,002 |

Temuan:
- **Offset DC.** Tanpa membuangnya, CNN getaran menghafal offset gravitasi atau posisi tempel
  sensor yang berbeda per blok. Karena blok = kelas, prediksinya terbalik (acc 0,18, jauh di bawah
  0,5 untuk dua kelas). Sejalan dengan diagnostik sidik blok Penjaga Data.
- **Suara.** Suara saja condong menebak satu kelas (acc 0,56 tetapi F1 0,36). Menambahkan suara
  ke getaran justru menurunkan F1, jadi untuk sesi ini suara lebih banyak membawa ciri blok
  daripada ciri sumbatan.

## Hasil 3 seed konfigurasi akhir (S1, getaran, lr 3e-4, 60 epoch, dropout 0,3)

| Seed | val acc | val F1-makro | latensi CPU b=1 (ms) |
|---|---|---|---|
| 1 | 0,610 | 0,608 | 0,60 |
| 2 | 0,606 | 0,604 | 0,80 |
| 3 | 0,617 | 0,606 | 0,61 |
| **rerata ± sd** | **0,611 ± 0,005** | **0,606 ± 0,002** | ≈ 0,7 |

Ukuran ONNX 40 KB (`results/122450042/cnn_imu.onnx`, tidak di-commit; dibuat ulang oleh `run.py`),
9.907 parameter. Pembanding pada split yang sama (`reports/hasil_komparasi.md`): RNN 0,403 ± 0,014,
Random Forest statistik + FFT 0,396 ± 0,007.

## Analisis kesalahan (seed 3)

- Matriks kebingungan validasi (baris = benar 0 %/50 %, kolom = prediksi): [[111, 47], [61, 63]].
  Kesalahan kurang lebih simetris; tidak ada kelas yang ditebak terus-menerus.
- Per daya pompa, akurasi jendela: 150 → 0,79; 200 → 0,47; 255 → 0,56. Pada daya rendah getaran
  sumbatan paling mudah dibedakan; pada daya 200 model setara tebakan acak.
- Bila jendela dalam satu kondisi (20 detik) di-voting, 13 dari 22 kondisi validasi benar. Ini
  relevan untuk purwarupa, yang memutuskan dari beberapa detik berturut-turut, bukan satu jendela.

## Keterbatasan

- Validasi S1 hanya dua kelas (0 % vs 50 %), jadi kemampuan mengenali 90 % belum teruji dan baru
  terlihat saat evaluasi `--final` oleh Penjaga Data.
- Hanya dua ulangan blok per tingkat sumbatan, sehingga perbedaan klem/posisi sensor antar-blok
  masih bisa tercampur dengan efek sumbatan.
- Pemotong CNN membuang jendela yang IMU-nya bolong (Wi-Fi), sehingga n_val CNN (282) lebih kecil
  dari jalur lain (373). Perbandingan antar-jalur tidak memakai himpunan jendela yang persis sama.
