# Eksperimen CNN 122450042 (split S1, F1-makro validasi)

## Pencarian hyperparameter (IMU, buang DC, seed 1) — 5 teratas dan 3 terbawah

| lr | dropout | epoch | val F1 | val acc |
|---|---|---|---|---|
| 0.0003 | 0.0 | 60 | 0.615 | 0.617 |
| 0.0003 | 0.3 | 60 | 0.608 | 0.610 |
| 0.0003 | 0.5 | 60 | 0.605 | 0.606 |
| 0.001 | 0.0 | 15 | 0.604 | 0.606 |
| 0.003 | 0.3 | 60 | 0.599 | 0.610 |
| 0.003 | 0.5 | 30 | 0.536 | 0.557 |
| 0.003 | 0.0 | 15 | 0.530 | 0.535 |
| 0.0003 | 0.5 | 15 | 0.528 | 0.528 |

## Ablation (3 seed, rerata ± sd)

| Modal | Buang DC | val F1 | val acc |
|---|---|---|---|
| imu | ya | 0.596 ± 0.018 | 0.606 ± 0.023 |
| audio | ya | 0.363 ± 0.005 | 0.558 ± 0.002 |
| gabung | ya | 0.416 ± 0.018 | 0.577 ± 0.005 |
| imu | tidak | 0.162 ± 0.014 | 0.177 ± 0.016 |
| audio | tidak | 0.369 ± 0.011 | 0.556 ± 0.002 |
| gabung | tidak | 0.258 ± 0.011 | 0.340 ± 0.016 |
