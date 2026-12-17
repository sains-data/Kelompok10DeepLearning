# Hasil komparasi tim 10 (dibangkitkan `run_all.py`)

Seed: 1, 2, 3. Metrik: F1-makro validasi pada split S1 (PROTOKOL.md). Data uji (blok 3) belum disentuh. Baris `baseline` (Random Forest statistik + FFT) adalah batas bawah: jalur DL dianggap berguna hanya bila F1-nya di atas baris ini. Ablation non-DL: `results/nondl_ablation/ablation.md`.

## Ringkasan per jalur

| NIM | Model | n seed | val F1-makro (rerata ± sd) | val acc (rerata) | data_hash |
|---|---|---|---|---|---|
| baseline (batas bawah non-DL) | random_forest_fft | 3 | 0.3983 ± 0.0057 | 0.5013 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 122450042 | cnn | 3 | 0.6107 ± 0.0139 | 0.6158 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 123450012 | rnn | 3 | 0.3916 ± 0.0117 | 0.4701 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 123450093 | ae | 3 | 0.5528 ± 0.0122 | 0.5594 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 123450121 | — | 0 | gagal | — | — |

## Semua run

| NIM | seed | status | val F1-makro | val acc | n_val | durasi (s) | eksperimen |
|---|---|---|---|---|---|---|---|
| baseline | 1 | ok | 0.3988 | 0.4987 | 373 | 13.2 |  |
| baseline | 2 | ok | 0.3924 | 0.4987 | 373 | 11.2 |  |
| baseline | 3 | ok | 0.4037 | 0.5067 | 373 | 11.9 |  |
| 122450042 | 1 | ok | 0.6113 | 0.6135 | 282 | 29.5 | split=S1, modal=imu, buang_dc=True, epoch=60, lr=0.0003, batch=32, dropout=0.3, wd=0.0001 |
| 122450042 | 2 | ok | 0.5966 | 0.5993 | 282 | 19.4 | split=S1, modal=imu, buang_dc=True, epoch=60, lr=0.0003, batch=32, dropout=0.3, wd=0.0001 |
| 122450042 | 3 | ok | 0.6243 | 0.6348 | 282 | 17.5 | split=S1, modal=imu, buang_dc=True, epoch=60, lr=0.0003, batch=32, dropout=0.3, wd=0.0001 |
| 123450012 | 1 | ok | 0.3908 | 0.4906 | 373 | 55.7 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.389152 |
| 123450012 | 2 | ok | 0.4037 | 0.5121 | 373 | 57.9 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.389152 |
| 123450012 | 3 | ok | 0.3804 | 0.4075 | 373 | 47.8 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.389152 |
| 123450093 | 1 | ok | 0.5654 | 0.5657 | 373 | 25.6 | split=S1, modal=imu, daya=D0, buang_dc_imu=True, buang_dc_audio=False, latent=16, dropout=0.15, noise=0.05, pakai_error_rek=True, finetune=False, loss_rek_akhir=0.96443 |
| 123450093 | 2 | ok | 0.5520 | 0.5576 | 373 | 25.4 | split=S1, modal=imu, daya=D0, buang_dc_imu=True, buang_dc_audio=False, latent=16, dropout=0.15, noise=0.05, pakai_error_rek=True, finetune=False, loss_rek_akhir=0.96511 |
| 123450093 | 3 | ok | 0.5410 | 0.5550 | 373 | 29.8 | split=S1, modal=imu, daya=D0, buang_dc_imu=True, buang_dc_audio=False, latent=16, dropout=0.15, noise=0.05, pakai_error_rek=True, finetune=False, loss_rek_akhir=0.98199 |
| 123450121 | 1 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |
| 123450121 | 2 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |
| 123450121 | 3 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |

`data_hash` seragam: ya
