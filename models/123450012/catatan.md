# Catatan Eksperimen Jalur RNN (`BiGRU`) — Sprint 2

* **NIM / Anggota:** 123450012
* **Jalur Model:** `rnn` (2-layer Bidirectional GRU + LayerNorm + Dropout `0.35`, fitur sekuensial 20 langkah × 50 ms)
* **Sesi Dataset:** `sesi-20261117-074827` (`data_hash`: `f40b6c7f0092a8efdc5439405c12b4f588adec8ac0ed70ccc937f10491e16aae`)
* **Metrik Utama:** F1-makro (*macro-F1*) — tanpa menyentuh `X_test` / flag `--final`

---

## 1. Temuan Diagnostik & Keterbatasan Data Sprint 1

1. **Absennya Kanal Getaran Pompa (`imu == 'pompa'`):**
   Pemeriksaan langsung pada `data/sesi-20261117-074827/imu.csv` membuktikan bahwa dari **705.698 baris** data IMU, **100% berlabel `imu == 'k'` (sensor kipas)** dan **0 baris berlabel `imu == 'pompa'`**. Dengan demikian, sinyal getaran pada sesi ini tidak merekam getaran bodi pompa secara langsung.
2. **Pembersihan Baris Kotor pada `imu.csv`:**
   Ditemukan baris komentar teks `# antrean perintah penuh` di dalam kolom numerik `imu.csv` yang menyebabkan kegagalan konversi `float32` pada skrip bawaan. Pipeline telah dibersihkan dengan konversi numerik paksa (`errors='coerce'`) sebelum resampling jendela 1 detik.
3. **Batas Data:**
   Sesuai aturan Sprint 2, tidak dilakukan pengambilan data ulang. Eksperimen ablation membuktikan dampak absennya sensor getaran pompa secara kuantitatif.

---

## 2. Ablation 1 — Deteksi Kebocoran Sidik Blok (`S0` vs `S1`, Modalitas `X0`, Seed `42`)

Skema `S0` mencampur jendela 1 detik dari blok dan ulangan yang sama ke dalam latih dan validasi, sedangkan `S1` memisahkan validasi secara lintas-ulangan-blok (`ulangan_blok == 1` untuk latih, `ulangan_blok == 2` untuk validasi, serta menahan `blok == 3` sebagai *hold-out*).

| Skema Split | Deskripsi | F1-makro RNN (`BiGRU`) | Akurasi RNN | F1-makro Pembanding Non-DL (`1-NN`) | Selisih (RNN − Non-DL) |
|---|---|---:|---:|---:|---:|
| **`S0`** | Validasi dalam-blok (acak per jendela 1 dtk) | `0.9512` | `0.9512` | `0.8046` | `+0.1466` |
| **`S1`** | Validasi lintas-blok (tanpa irisan ulangan/blok) | `0.3871` | `0.5026` | `0.3749` | `+0.0122` |

**Analisis Ablation 1:**
Skor tinggi `0.9512` pada `S0` terbukti merupakan **kebocoran sidik blok** (*block fingerprinting*): model menghafal karakteristik latar tiap blok rekaman karena jendela bertetangga masuk ke latih dan validasi sekaligus. Saat diuji secara jujur lintas-blok (`S1`), skor `X0` anjlok sebesar `-0.5641` F1-makro hingga mendekati tebakan acak 3 kelas (`0.3333`).

---

## 3. Ablation 2 — Kontribusi Modalitas Sensor pada Split Lintas-Blok `S1` (Seed `42`)

Untuk mengetahui penyebab turunnya skor pada `S1`, dilakukan uji ablasi sensor dengan mengevaluasi gabungan sensor (`X0`), getaran 6 kanal saja (`X1`), dan spektrum suara Log-Mel 16 pita saja (`X2`).

| Kode Modalitas | Fitur Masukan | F1-makro RNN (`BiGRU`) | Akurasi RNN | F1-makro Non-DL (`1-NN`) | Selisih (RNN − Non-DL) |
|---|---|---:|---:|---:|---:|
| **`X0`** | Getaran 6 kanal + Suara Log-Mel | `0.3871` | `0.5026` | `0.3749` | `+0.0122` |
| **`X1`** | Getaran 6 kanal saja (`imu == 'k'`) | `0.3607` | `0.4684` | `0.3081` | `+0.0526` |
| **`X2`** | Suara saja (16 pita Log-Mel, 16 kHz) | **`0.6615`** | **`0.6658`** | `0.4965` | **`+0.1650`** |

**Analisis Ablation 2:**
* **Getaran saja (`X1`) gagal generalisasi lintas-blok (`0.3607`):** Konsisten dengan temuan diagnostik bagian 1, `imu.csv` hanya merekam sensor kipas (`'k'`), sehingga tidak memuat informasi sumbatan pompa dan justru menjadi *noise* lintas-blok.
* **Gabungan (`X0`) terganggu kanal kipas (`0.3871`):** Menggabungkan kanal kipas yang *noisy* ke dalam jaringan RNN membuat model *overfit* pada variasi kipas antar-blok.
* **Suara saja (`X2`) menjadi sinyal utama (`0.6615`):** Begitu kanal getaran kipas dinolkan, fitur sekuensial akustik 16 pita Log-Mel mampu membedakan tingkat sumbatan `0%`, `50%`, dan `90%` secara lintas-blok dengan F1-makro `0.6615` (unggul `+0.1650` di atas baseline Non-DL `0.4965`).

---

## 4. Ablation 3 (Opsional) — Pengaruh Filter Daya Pompa pada `S1` (Seed `42`)

| Kode Daya | Cakupan Data | F1-makro RNN (`S1 \| X0`) | Akurasi RNN | F1-makro Non-DL (`1-NN`) |
|---|---|---:|---:|---:|
| **`D0`** | Semua level daya (`150`, `200`, `255`) | `0.3871` | `0.5026` | `0.3749` |
| **`D1`** | Hanya daya tinggi (`pompa == 255`) | `0.3640` | `0.5113` | `0.3335` |

Pemfilteran hanya pada daya tinggi (`D1`) mengurangi ukuran sampel latih menjadi sepertiganya tanpa menghilangkan *noise* dari kanal IMU kipas, sehingga `D0` (seluruh variasi daya) tetap dipertahankan agar model mengenali sumbatan di berbagai kecepatan pompa.

---

## 5. Evaluasi Multi-Seed Konfigurasi Terbaik (`S1 | X2 | D0`)

Karena konfigurasi **`S1 | X2 | D0`** (BiGRU sekuensial berbasis spektrum suara Log-Mel pada validasi lintas-blok) terbukti jauh di atas tebakan acak (`0.3333`), dilakukan evaluasi ulang menggunakan 3 *random seed* berbeda (`1`, `2`, `3`):

| Seed | F1-makro Validasi | Akurasi Validasi | Durasi Latih |
|---:|---:|---:|---:|
| `1` | `0.7135` | `0.7158` | 57.0 dtk |
| `2` | `0.7032` | `0.7053` | 50.0 dtk |
| `3` | `0.6921` | `0.6921` | 46.8 dtk |
| **Rata-rata ± SD** | **`0.7029 ± 0.0107`** | **`0.7044 ± 0.0119`** | **51.3 dtk** |

---

## 6. Keputusan Desain & Rencana Menuju Sprint 3

1. **Keputusan untuk Sprint 3:** Gunakan representasi sekuensial **suara Log-Mel (`X2`)** sebagai modalitas utama pada evaluasi lintas-blok (`S1`) apabila data uji Sprint 3 memakai sesi tanpa IMU pompa, atau lakukan *gating* / penyeimbangan cabang jika sesi baru memiliki kanal `imu == 'pompa'` yang valid.
2. **Perbaikan Arsitektur dari Sprint 1:** Penggantian ringkasan statistik datar menjadi sekuens 20 langkah × 50 ms dengan **2-layer BiGRU + LayerNorm + Dropout (0.35) + AdamW + CosineAnnealingLR** memberikan stabilitas tinggi antar-seed (simpangan baku F1-makro hanya `0.0107`) dan selesai dalam < 1 menit di CPU laptop.