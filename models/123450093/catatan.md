# Catatan jalur AE (autoencoder) — Tim 10

**Dikerjakan oleh:** Abit Ahmad Oktarian (122450042, Integrator).
**Penanggung jawab awal jalur:** Syahrialdi Rachim Akbar (123450093).

Folder `models/123450093/` adalah slot jalur AE. Sampai 16 Des 2026 jalur ini belum berisi kode,
sehingga tabel komparasi tim kehilangan satu dari empat jalur. Kartu #17 menyebut "bila tugas ini
belum punya penanggung jawab, anggota lain mengambilnya", jadi Integrator mengerjakannya agar
komparasi tim lengkap. Kode, hasil, dan catatan di folder ini adalah pekerjaan 122450042 dan
tercatat di `AI_LOG.md` atas NIM tersebut.

Reproduksi:

```bash
python models/123450093/run.py --seed 1 --simulasi   # uji bentuk pada data sintetis (kartu #17)
python models/123450093/run.py --seed 1              # data primer meja, split S1 (kartu #18)
python run_all.py --seeds 1 2 3                      # semua jalur, termasuk AE
```

## Data dan split

- Sama dengan jalur CNN: pemotong `models/122450042/data_cnn.py`, jendela getaran pompa 1 detik
  (6 kanal × 400 sampel), detik pertama tiap kondisi dibuang, jendela dengan IMU bolong dibuang.
- `src.protokol.data.muat()` tidak dipakai karena di `main` masih gagal membaca MANIFEST
  (`'berkas' wajib daftar jalur berkas data`), sama seperti yang dialami jalur 123450121.
- Split S1 tim: latih = ulangan blok 1 (364 jendela), validasi = ulangan blok 2 (282 jendela),
  blok 3 ditahan sebagai uji dan tidak disentuh. Latih dan validasi hanya berisi kelas 0 % dan 50 %.
- Offset DC tiap jendela dibuang, lalu standarisasi per kanal dari data latih saja.

## Model

- **Autoencoder konvolusi 1D** (67.830 parameter): penyandi 3 × Conv1d stride 2 (6→16→32→32 kanal,
  400→50 sampel) → Linear ke laten 16 dimensi; pengurai cermin dengan ConvTranspose1d.
- Dilatih **tanpa label** untuk merekonstruksi jendela (MSE, AdamW lr 1e-3, wd 1e-4, 40 epoch,
  batch 32).
- Laten 16 dimensi dari penyandi dipakai sebagai fitur untuk **regresi logistik**
  (`class_weight="balanced"`), sesuai deskripsi jalur: "representasi dari rekonstruksi, dipakai
  sebagai penyandi fitur bagi penaksir sederhana".
- Galat rekonstruksi per jendela dicatat di `results/123450093/ringkas_s<seed>.json` sebagai skor
  anomali.

## Uji pada data simulasi (kartu #17)

`--simulasi` membangkitkan getaran sintetis 3 kelas (frekuensi dan amplitudo berbeda, ditambah
derau dan offset acak) dengan bentuk yang sama dengan data meja. Hasil seed 1: masukan (6, 400) →
laten 16 → rekonstruksi (6, 400), F1-makro 1,00. Ini hanya membuktikan alur dan ukuran tensor
benar; data sintetis sengaja mudah dan bukan ukuran kinerja.

## Hasil pada data primer meja (kartu #18, split S1)

| Seed | val acc | val F1-makro | durasi (s) |
|---|---|---|---|
| 1 | 0,507 | 0,505 | ±7 |
| 2 | 0,521 | 0,521 | ±7 |
| 3 | 0,475 | 0,472 | ±7 |
| **rerata ± sd** | **0,501** | **0,499 ± 0,025** | |

`data_hash` sama dengan MANIFEST tim (`18927fddda9a8aadcdd2422a792f3dd7`). Pembanding pada split
yang sama: CNN 0,606 ± 0,002, RNN 0,403 ± 0,014, Random Forest statistik + FFT 0,396 ± 0,007.

## Pengamatan dan keterbatasan

- Galat rekonstruksi latih rata-rata 0,90 dari varians 1, jadi autoencoder hanya menangkap sebagian
  kecil isi sinyal. Getaran pompa per jendela sebagian besar berupa derau lebar pita yang sulit
  dipadatkan ke 16 dimensi.
- Galat rekonstruksi validasi lebih besar pada kelas 50 % (1,13) daripada 0 % (0,97). Ini
  mengisyaratkan skor anomali bisa berguna bila AE hanya dilatih pada kondisi normal (0 %); belum diuji.
- Laten AE tidak dilatih untuk membedakan sumbatan, sehingga F1-nya di bawah CNN yang dilatih
  langsung dengan label. Simpangan antar-seed juga lebih besar (0,025).
- Kelas 90 % belum teruji karena seluruhnya ada di blok uji.
- Belum ada penyetelan hyperparameter, ablation, atau cabang suara (log-mel); itu target Sprint 2.
