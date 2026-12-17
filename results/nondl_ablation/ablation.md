# Ablation pembanding non-DL (Random Forest + statistik & FFT)

Dibangkitkan `python analisis/nondl_ablation.py`. Metrik: F1-makro validasi. Blok uji 3 tidak disentuh.

| Kelompok | Varian | Split | n fitur | n latih / val | seed | val F1-makro | val acc |
|---|---|---|---|---|---|---|---|
| A split | S0 dalam-blok (acak 80/20) | S0 | 72 | 646 / 161 | 1 | 0.8944 | 0.8944 |
| A split | S1 lintas-blok (resmi) | S1 | 72 | 434 / 373 | 1 2 3 | 0.3961 ± 0.0066 | 0.4996 |
| A split | S1, label latih diacak (patokan acak) | S1 | 72 | 434 / 373 | 1 2 3 | 0.4752 ± 0.0435 | 0.4781 |
| B modalitas | X0 getaran + suara (resmi) | S1 | 72 | 434 / 373 | 1 | 0.3972 | 0.4960 |
| B modalitas | X1 getaran saja | S1 | 60 | 434 / 373 | 1 | 0.3966 | 0.4853 |
| B modalitas | X2 suara saja | S1 | 12 | 434 / 373 | 1 | 0.3382 | 0.4906 |
| C fitur | tanpa fitur rerata (offset DC) | S1 | 65 | 434 / 373 | 1 2 3 | 0.3902 ± 0.0025 | 0.4915 |
| C fitur | statistik saja | S1 | 42 | 434 / 373 | 1 | 0.4067 | 0.5013 |
| C fitur | energi pita FFT saja | S1 | 30 | 434 / 373 | 1 2 3 | 0.4883 ± 0.0145 | 0.5460 |
| C fitur | energi pita FFT saja, S0 | S0 | 30 | 646 / 161 | 1 | 0.8322 | 0.8323 |
| D bobot kelas | tanpa bobot kelas | S1 | 72 | 434 / 373 | 1 | 0.4036 | 0.5013 |
| A split | S0 tanpa fitur rerata | S0 | 65 | 646 / 161 | 1 | 0.8758 | 0.8758 |
