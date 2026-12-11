# Hasil komparasi tim 10 (dibangkitkan `run_all.py`)

Seed: 1, 2, 3. Metrik: F1-makro validasi pada split S1 (PROTOKOL.md). Data uji (blok 3) belum disentuh.

## Ringkasan per jalur

| NIM | Model | n seed | val F1-makro (rerata ± sd) | val acc (rerata) | data_hash |
|---|---|---|---|---|---|
| 122450042 | cnn | 3 | 0.5956 ± 0.0183 | 0.6064 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 123450012 | rnn | 3 | 0.4031 ± 0.0139 | 0.4325 | `18927fddda9a8aadcdd2422a792f3dd7` |
| 123450121 | — | 0 | gagal | — | — |

## Semua run

| NIM | seed | status | val F1-makro | val acc | n_val | durasi (s) | eksperimen |
|---|---|---|---|---|---|---|---|
| 122450042 | 1 | ok | 0.5746 | 0.5816 | 282 | 4.5 | split=S1, modal=imu, buang_dc=True, epoch=30, lr=0.001, batch=32 |
| 122450042 | 2 | ok | 0.6042 | 0.6099 | 282 | 4.4 | split=S1, modal=imu, buang_dc=True, epoch=30, lr=0.001, batch=32 |
| 122450042 | 3 | ok | 0.6081 | 0.6277 | 282 | 4.0 | split=S1, modal=imu, buang_dc=True, epoch=30, lr=0.001, batch=32 |
| 123450012 | 1 | ok | 0.4096 | 0.4638 | 373 | 21.7 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.38743 |
| 123450012 | 2 | ok | 0.4126 | 0.4263 | 373 | 20.0 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.38743 |
| 123450012 | 3 | ok | 0.3871 | 0.4075 | 373 | 21.7 | split=S1, modalitas=X0, daya=D0, val_macro_f1_nondl_1nn=0.38743 |
| 123450121 | 1 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |
| 123450121 | 2 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |
| 123450121 | 3 | gagal | — | — | — | — | ValueError: MANIFEST.json: 'berkas' wajib daftar jalur berkas data. |

`data_hash` seragam: ya
