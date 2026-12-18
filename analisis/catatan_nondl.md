# Catatan analis: ablation pembanding non-DL (kartu #23)

**Dikerjakan oleh:** Abit Ahmad Oktarian (122450042, Integrator).
**Pembanding yang dianalisis:** Random Forest + fitur statistik & FFT, `src/protokol/baseline_rf.py`
(dibuat Ahmad Farhan Ghani, 123450121, PR #9). Berkas itu **tidak diubah**; ablation memanggil
fungsi `muat_fitur_sesi` dan `bagi_split_protokol` dari sana.

Kartu #23 meminta minimal satu ablation fitur atau bobot kelas dan tiga seed pada konfigurasi akhir.
Sampai 17 Des 2026 ablation non-DL belum tercatat di repo, jadi Integrator melengkapinya.

Reproduksi:

```bash
python analisis/nondl_ablation.py          # semua varian -> results/nondl_ablation/ablation.{md,csv}
python -m src.protokol.baseline_rf --seed 1    # konfigurasi resmi (dijalankan run_all.py untuk seed 1, 2, 3)
```

## Hasil (F1-makro validasi; blok uji 3 tidak disentuh)

Angka dari laptop 122450042. Tabel tim (`reports/hasil_komparasi.md`) dibangkitkan di lingkungan lain
dan mencatat 0,398 ± 0,006 untuk konfigurasi resmi; selisih 0,002 kemungkinan dari perbedaan versi pustaka antar-laptop.

### A. Split dalam-blok (S0) vs lintas-blok (S1)

| Varian | n latih / val | val F1-makro |
|---|---|---|
| S0, acak 80/20 dalam blok yang sama | 646 / 161 | 0,894 |
| S0, tanpa fitur rerata (offset DC) | 646 / 161 | 0,876 |
| **S1, konfigurasi resmi (3 seed)** | 434 / 373 | **0,396 ± 0,007** |
| S1, label latih diacak (patokan acak, 3 seed) | 434 / 373 | 0,475 ± 0,044 |

Kesimpulan: F1 0,89 pada S0 adalah sidik blok, bukan sumbatan; pada S1 Random Forest bahkan di
bawah patokan label acak, artinya pola blok yang dihafal menyesatkan di blok baru.

### B. Modalitas (S1, seed 1)

| Varian | n fitur | val F1-makro |
|---|---|---|
| X0 getaran + suara (resmi) | 72 | 0,397 |
| X1 getaran saja | 60 | 0,397 |
| X2 suara saja | 12 | 0,338 |

Kesimpulan: fitur suara tidak menambah apa pun; suara saja paling rendah.

### C. Jenis fitur (S1)

| Varian | n fitur | seed | val F1-makro |
|---|---|---|---|
| Semua fitur (resmi) | 72 | 1, 2, 3 | 0,396 ± 0,007 |
| Tanpa fitur rerata (offset DC) | 65 | 1, 2, 3 | 0,390 ± 0,003 |
| Statistik saja (mean, std, RMS, puncak, kurtosis, frek. puncak) | 42 | 1 | 0,407 |
| **Energi pita FFT saja** | 30 | 1, 2, 3 | **0,488 ± 0,015** |
| Energi pita FFT saja, S0 | 30 | 1 | 0,832 |

Kesimpulan: fitur statistik amplitudo (std, RMS, puncak) membawa sidik blok paling kuat, sehingga
membuangnya dan memakai energi pita FFT saja menaikkan F1 S1 dari 0,40 ke 0,49 — tetapi itu baru
setara patokan acak, bukan bukti mengenali sumbatan. Membuang rerata saja tidak cukup (S0 tetap 0,88).

### D. Bobot kelas (S1, seed 1)

| Varian | val F1-makro |
|---|---|
| `class_weight="balanced_subsample"` (resmi) | 0,397 |
| Tanpa bobot kelas | 0,404 |

Kesimpulan: bobot kelas tidak berpengaruh berarti; data latih S1 hampir seimbang (0 % vs 50 %).

## Konfigurasi akhir dan peran sebagai batas bawah

Konfigurasi akhir tetap konfigurasi resmi `baseline_rf.py` (S1, 72 fitur, 200 pohon,
`balanced_subsample`), dijalankan `run_all.py` untuk seed 1, 2, 3; `results/run_all/baseline_s{1,2,3}.json`
valid dan `data_hash` sama dengan MANIFEST tim. Konfigurasi resmi tidak diganti ke "FFT saja" karena
peningkatannya hanya sampai level acak, dan mengubah berkas milik Analis Utama bukan wewenang Integrator.

Di `reports/hasil_komparasi.md`, baris `baseline` kini ditandai **batas bawah non-DL**. CNN getaran
(122450042) dan Denoising AE (123450093) berada di atasnya; RNN (123450012) setara.

## Keterbatasan

- Validasi S1 hanya berisi kelas 0 % dan 50 %; kelas 90 % seluruhnya ada di blok uji.
- Patokan label acak sendiri bervariasi lebar (sd 0,044) karena hanya dua ulangan blok.
- Ablation daya (D1) tidak dijalankan karena fungsi fitur `baseline_rf.py` tidak menyimpan daya pompa
  per jendela, dan berkas itu sengaja tidak diubah.
