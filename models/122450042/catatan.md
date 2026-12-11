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

AdamW (lr 1e-3, weight decay 1e-4) dengan cosine annealing 30 epoch, batch 32. Data latih kecil
(364 jendela dari 23 kondisi), jadi Adam konvergen cepat tanpa penyetelan lr yang panjang.
Loss cross-entropy diberi bobot kelas karena data latih tidak seimbang (204 vs 160).

## Regularisasi

Dropout 0,3, weight decay 1e-4, dan BatchNorm. Model sengaja kecil (9,9 ribu parameter untuk IMU,
33,6 ribu untuk gabung) karena jumlah kondisi latih sedikit.

## Ablation (split S1, seed 1, F1-makro validasi)

| Konfigurasi | val F1-makro | val acc | latensi CPU b=1 (ms) |
|---|---|---|---|
| **IMU, offset DC per jendela dibuang (bawaan)** | **0,575** | 0,582 | ≈ 1,0 |
| IMU, offset DC tidak dibuang (`--dengan-dc`) | 0,159 | 0,174 | — |
| Audio saja (`--modal audio`) | 0,366 | 0,560 | ≈ 1,2 |
| Gabung IMU + audio (`--modal gabung`) | 0,398 | 0,571 | ≈ 1,7 |

Temuan:
- Tanpa membuang offset DC, model menghafal offset gravitasi atau posisi tempel sensor. Offset
  itu berbeda per blok, dan karena blok = kelas, hasil validasinya terbalik (acc 0,17, jauh di bawah
  tebakan acak 0,5 untuk dua kelas). Ini sejalan dengan diagnostik sidik blok Penjaga Data
  (`models/123450012/catatan.md`).
- Audio dan gabung condong ke satu kelas (F1 rendah walau acc sekitar 0,56). Getaran tanpa DC
  paling tahan terhadap perbedaan antar-blok.

## Hasil 3 seed konfigurasi akhir (S1, `--modal imu`)

| Seed | val acc | val F1-makro |
|---|---|---|
| 1 | 0,582 | 0,575 |
| 2 | 0,610 | 0,604 |
| 3 | 0,628 | 0,608 |
| **rerata ± sd** | **0,606 ± 0,023** | **0,596 ± 0,018** |

Latensi CPU laptop sekitar 0,5–1,0 ms per jendela (batch 1); model punya 9.907 parameter. Ukuran
ONNX belum terukur karena paket `onnx` belum terpasang (`pip install onnx`; skrip otomatis
menulis `onnx_kb` setelah paket ada).

## Keterbatasan

- Validasi S1 hanya dua kelas (0 % vs 50 %), jadi kemampuan mengenali 90 % belum teruji dan baru
  terlihat saat evaluasi `--final` oleh Penjaga Data.
- Hanya dua ulangan blok per tingkat sumbatan, sehingga perbedaan klem/posisi sensor antar-blok
  masih bisa tercampur dengan efek sumbatan.
