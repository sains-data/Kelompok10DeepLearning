# Protokol Evaluasi Tim 10 — Diagnosis Sumbatan Pompa

Diisi Penjaga Data & Evaluasi, diperbarui pada **Sprint 2** sesuai catatan pembimbing (Status Tim: **L3**), digabung ke `main` lewat *pull request* yang disetujui pembimbing, lalu **dibekukan**.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Tim 10 — Diagnosis sumbatan pompa dari getaran dan suara (pembimbing: Christyan Tamaro Nadeak) |
| Sumber dataset | Data sesi simulasi `rencana/t10-pompa-sumbatan.yaml` (`sesi-20261117-074827`: `imu.csv` & audio 16 kHz) / tautan dataset pada kartu Kasus tim di Workbench & `data/MANIFEST.json` |
| Jenis tugas (`TUGAS`) | Klasifikasi multikelas (3 kelas) |
| Target / label | Tingkat sumbatan pompa (`0%`, `50%`, `90%`) |
| Ukuran data latih / validasi / uji | Ditentukan dari pemisahan per satuan blok/ulangan (`blok == 3` ditahan sebagai uji *hold-out*, `ulangan_blok == 1` latih, `ulangan_blok == 2` validasi pada protokol `S1`) |
| Cara split | **Protokol `S1` (Lintas-Blok / Lintas-Ulangan-Blok):** Wajib memastikan tidak ada satuan pemisahan (`blok` / `ulangan_blok`) yang muncul di latih dan validasi/uji sekaligus (`cek_anti_irisan_blok`). Skema `S0` (acak dalam-blok) hanya digunakan sebagai pembanding diagnostik kebocoran sidik blok. |
| Metrik utama untuk komparasi | `macro-F1` (F1-makro) |
| Praproses yang sama untuk semua model | Potong jendela 1 detik pada getaran IMU (6 kanal, 400 Hz) dan audio (16 kHz); buang 1 detik pertama setiap kondisi (`BUANG_AWAL_DETIK = 1.0`); bersihkan baris non-numerik pada `imu.csv`; normalisasi Z-score dihitung dari data latih saja lalu diterapkan ke validasi dan uji |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop (atau sesuai yang disetujui pembimbing) |
| Evaluasi data uji | **Sekali**, oleh Penjaga Data, pada sprint terakhir (`--final`). **Dilarang keras menjalankan `--final` pada Sprint 2.** |
| `data_hash` saat dibekukan | `18927fddda9a8aadcdd2422a792f3dd7` |

---

## Perubahan Protokol dari Sprint 1 ke Sprint 2 (Catatan Pembimbing — Status L3)

1. **Penggantian Split Evaluasi Utama dari `S0` ke `S1` (Lintas-Blok):**
   * *Sprint 1 (`S0`):* Jendela 1 detik diacak ke dalam latih dan validasi sehingga jendela dari blok dan ulangan yang sama tercampur. Hasil F1 validasi `~0,95–1,00` terbukti merupakan **kebocoran sidik blok** (*block fingerprinting*), bukan pengenalan tingkat sumbatan.
   * *Sprint 2 (`S1`):* Wajib memisahkan seluruh blok/ulangan secara utuh antar-partisi (`blok == 3` ditahan untuk uji *hold-out*; partisi latih dan validasi tidak berbagi satuan blok/ulangan yang sama).
2. **Penambahan Uji Diagnostik Mutu Data & Sidik Blok:**
   * Setiap anggota wajib membuktikan dampak keterbatasan data Sprint 1 secara jujur melalui eksperimen ablasi: (a) uji sidik blok & geser/acak label (`S0` vs `S1`), (b) ablasi modalitas sensor (`X0` gabungan, `X1` getaran IMU saja, `X2` audio saja), dan (c) ablasi daya (`D0` semua daya vs `D1` daya `255`).
   * Ditemukan bahwa `imu.csv` pada `sesi-20261117-074827` **tidak memiliki kanal `imu == 'pompa'` (0 baris)** dan hanya berisi sensor kipas (`imu == 'k'`), serta mengandung baris teks `# antrean perintah penuh`.
3. **Pembekuan Data Uji (`--final`) & Keseragaman `data_hash`:**
   * Tidak dilakukan pengambilan data ulang pada Sprint 2.
   * Data uji (`X_test` / flag `--final`) **belum disentuh** sama sekali.
   * Seluruh anggota dan berkas `metrics.json` wajib merujuk pada `data_hash` tunggal: `18927fddda9a8aadcdd2422a792f3dd7`.