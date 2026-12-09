# Catatan Diagnostik & Eksperimen Jalur RNN (`BiGRU`) ? Sprint 2

* **NIM / Anggota:** 123450012
* **Jalur Model:** `rnn` (2-layer Bidirectional GRU + LayerNorm + Dropout `0.35`, fitur sekuensial 20 langkah ? 50 ms)
* **Sesi Dataset:** `sesi-20261117-074827` (`data_hash`: `18927fddda9a8aadcdd2422a792f3dd7`)
* **Metrik Utama:** `macro-F1` (F1-makro) ? data uji (`--final`) **belum disentuh**

---

## 1. Diagnostik Mutu Data & Modalitas Hilang (`models/123450012/diagnostik.py`)

Sesuai catatan pembimbing untuk status tim **L3**, dilakukan pemeriksaan kuantitatif langsung terhadap data Sprint 1 tanpa pengambilan data ulang:

1. **Hilangnya Kanal Getaran Pompa (`imu == 'pompa'`):**
   Dari **705.698 baris** pada `imu.csv`, kanal `pompa` berjumlah **0 baris (hilang 100%)** dan seluruh rekaman berlabel `imu == 'k'` (sensor kipas). Dengan demikian, informasi getaran langsung dari bodi pompa tidak terekam pada sesi ini.
2. **Mutu Rekaman & Baris Kotor:**
   Ditemukan **2 baris komentar non-numerik** (`# antrean perintah penuh`) di dalam `imu.csv` dan jeda antar-blok hingga `17,499 detik` pada laju cuplik efektif `500,0 Hz`. Seluruh `42/42` berkas audio WAV tersedia utuh.
3. **Bukti Sidik Blok (*Block Fingerprinting*):**
   Ketika klasifikasi dilakukan untuk menebak **ID Blok** di dalam kelas sumbatan yang **sama**, model membedakan blok-blok berbeda dengan F1-makro mendekati `1,00`:
   * Kelas sumbatan `0%` (2 blok berbeda): F1-makro tebak ID Blok = **`0.9607`** (`Acc = 0.9612`)
   * Kelas sumbatan `50%` (2 blok berbeda): F1-makro tebak ID Blok = **`0.9779`** (`Acc = 0.9780`)
   * Kelas sumbatan `90%` (2 blok berbeda): F1-makro tebak ID Blok = **`0.9729`** (`Acc = 0.9731`)
4. **Uji Geser Label & Acak Label (`S0` Dalam-Blok vs `S1` Lintas-Ulangan-Blok):**
   * Pada **`S0` (dalam-blok)**: Label asli menghasilkan F1-makro `0.8864`, label **diacak per blok** tetap menghasilkan **`0.9165`**, dan label **digeser 30 detik** tetap menghasilkan **`0.8568`**. Ini membuktikan bahwa F1 tinggi Sprint 1 merupakan ilusi akibat kebocoran antar-jendela bertetangga dan penghafalan sidik blok.
   * Pada **`S1` (lintas-ulangan-blok)**: Evaluasi jujur tanpa irisan blok menurunkan fitur getaran kipas (`X1`) ke `0.3965` (mendekati acak `0.3333`) karena kanal pompa kosong.

---

## 2. Ablation 1 ? Deteksi Kebocoran Sidik Blok pada Jalur RNN (`S0` vs `S1`, `X0`, Seed `42`)

| Skema Split | Deskripsi | F1-makro RNN (`BiGRU`) | Akurasi RNN | F1-makro Pembanding Non-DL (`1-NN`) | Selisih (RNN ? Non-DL) |
|---|---|---:|---:|---:|---:|
| **`S0`** | Validasi dalam-blok (acak per jendela 1 dtk) | `0.9512` | `0.9512` | `0.8046` | `+0.1466` |
| **`S1`** | Validasi lintas-blok (tanpa irisan ulangan/blok) | `0.3871` | `0.5026` | `0.3749` | `+0.0122` |

---

## 3. Ablation 2 ? Kontribusi Modalitas Sensor pada Protokol `S1` (Seed `42`)

| Kode Modalitas | Fitur Masukan | F1-makro RNN (`BiGRU`) | Akurasi RNN | F1-makro Non-DL (`1-NN`) | Selisih (RNN ? Non-DL) |
|---|---|---:|---:|---:|---:|
| **`X0`** | Getaran 6 kanal + Suara Log-Mel | `0.3871` | `0.5026` | `0.3749` | `+0.0122` |
| **`X1`** | Getaran 6 kanal saja (`imu == 'k'`) | `0.3607` | `0.4684` | `0.3081` | `+0.0526` |
| **`X2`** | Suara saja (16 pita Log-Mel, 16 kHz) | **`0.6615`** | **`0.6658`** | `0.4965` | **`+0.1650`** |

**Temuan Utama:**
Getaran saja (`X1`) gagal generalisasi lintas-blok (`0.3607`) karena `imu.csv` tidak memiliki sensor pompa (`0` baris). Ketika kanal kipas yang *noisy* dinolkan, representasi sekuensial akustik 16 pita Log-Mel (`X2`) pada `BiGRU` mampu menangkap dinamika sumbatan lintas-blok dengan F1-makro **`0.6615`** (mengungguli `1-NN` sebesar `+0.1650`).

---

## 4. Ablation 3 ? Pengaruh Filter Daya Pompa pada `S1` (Seed `42`)

| Kode Daya | Cakupan Data | F1-makro RNN (`S1 \| X0`) | Akurasi RNN | F1-makro Non-DL (`1-NN`) |
|---|---|---:|---:|---:|
| **`D0`** | Semua level daya (`150`, `200`, `255`) | `0.3871` | `0.5026` | `0.3749` |
| **`D1`** | Hanya daya tinggi (`pompa == 255`) | `0.3640` | `0.5113` | `0.3335` |

---

## 5. Evaluasi Multi-Seed Konfigurasi Terbaik (`S1 | X2 | D0`)

Karena konfigurasi **`S1 | X2 | D0`** jauh melampaui tebakan acak (`0.3333`) pada validasi lintas-blok, dilakukan evaluasi pada 3 *seed* (`1`, `2`, `3`):

| Seed | F1-makro Validasi | Akurasi Validasi | Durasi Latih |
|---:|---:|---:|---:|
| `1` | `0.7135` | `0.7158` | 57.0 dtk |
| `2` | `0.7032` | `0.7053` | 50.0 dtk |
| `3` | `0.6921` | `0.6921` | 46.8 dtk |
| **Rata-rata ? SD** | **`0.7029 ? 0.0107`** | **`0.7044 ? 0.0119`** | **51.3 dtk** |

---

## 6. Batas Data & Rencana Menuju Sprint 3

* **Batas Data Sprint 1:** Data sesi `sesi-20261117-074827` tidak menyediakan sinyal getaran pompa (`imu == 'pompa'` = 0), sehingga diagnosis sumbatan hanya dapat bertumpu pada sinyal akustik (`X2`) dengan batas F1 lintas-blok sekitar `0.70`.
* **Keputusan Sprint 3:** Mempertahankan protokol evaluasi lintas-blok `S1`, menggunakan fitur sekuensial audio Log-Mel (`X2`) sebagai tulang punggung utama, dan hanya mengaktifkan cabang IMU apabila dataset uji Sprint 3 memiliki kanal `imu == 'pompa'` yang valid.
