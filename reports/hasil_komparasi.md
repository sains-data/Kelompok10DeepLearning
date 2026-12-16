# Hasil komparasi tim 10 (dibangkitkan `run_all.py`)

Seed: 1, 2, 3. Metrik: F1-makro validasi pada split S1 (PROTOKOL.md). Data uji (blok 3) belum disentuh.

## Ringkasan per jalur

| NIM | Model | n seed | val F1-makro (rerata ± sd) | val acc (rerata) | data_hash |
|---|---|---|---|---|---|
| baseline | random_forest_fft | 3 | 0.3961 ± 0.0066 | 0.4996 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 122450042 | cnn | 3 | 0.6059 ± 0.0019 | 0.6111 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 123450012 | rnn | 3 | 0.4031 ± 0.0139 | 0.4325 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 123450093 | ae | 3 | 0.4993 ± 0.0250 | 0.5012 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 123450121 | — | 0 | gagal | — | — |

## Semua run

| NIM | seed | status | val F1-makro | val acc | n_val | durasi (s) | eksperimen |
|---|---|---|---|---|---|---|---|
| baseline | 1 | ok | 0.3972 | 0.4960 | 373 | 4.1 |  |
| baseline | 2 | ok | 0.3890 | 0.4987 | 373 | 3.9 |  |
| baseline | 3 | ok | 0.4021 | 0.5040 | 373 | 3.8 |  |
| 122450042 | 1 | ok | 0.6080 | 0.6099 | 282 | 8.8 | split=S1, modal=imu, buang_dc=True, epoch=60, lr=0.0003, batch=32, dropout=0.3, wd=0.0001 |
| 122450042 | 2 | ok | 0.6042 | 0.6064 | 282 | 9.7 | split=S1, modal=imu, buang_dc=True, epoch=60, lr=0.0003, batch=32, dropout=0.3, wd=0.0001 |
| 122450042 | 3 | ok | 0.6056 | 0.6170 | 282 | 7.6 | split=S1, modal=imu, buang_dc=True, epoch=60, lr=0.0003, batch=32, dropout=0.3, wd=0.0001 |
| 123450012 | 1 | ok | 0.4096 | 0.4638 | 373 | 23.0 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.38743 |
| 123450012 | 2 | ok | 0.4126 | 0.4263 | 373 | 23.9 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.38743 |
| 123450012 | 3 | ok | 0.3871 | 0.4075 | 373 | 24.7 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.38743 |
| 123450093 | 1 | ok | 0.5048 | 0.5071 | 282 | 7.4 | split=S1, modal=imu, buang_dc=True, laten=16, epoch=40, lr=0.001, batch=32, penaksir=logreg, dikerjakan_oleh=122450042 |
| 123450093 | 2 | ok | 0.5211 | 0.5213 | 282 | 8.3 | split=S1, modal=imu, buang_dc=True, laten=16, epoch=40, lr=0.001, batch=32, penaksir=logreg, dikerjakan_oleh=122450042 |
| 123450093 | 3 | ok | 0.4720 | 0.4752 | 282 | 8.3 | split=S1, modal=imu, buang_dc=True, laten=16, epoch=40, lr=0.001, batch=32, penaksir=logreg, dikerjakan_oleh=122450042 |
| 123450121 | 1 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |
| 123450121 | 2 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |
| 123450121 | 3 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |

`data_hash` seragam: ya
