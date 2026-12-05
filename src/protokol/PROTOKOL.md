# Protokol evaluasi tim — <tim 10>

Diisi Penjaga Data & Evaluasi pada Sprint 0, digabung ke `main` lewat *pull request* yang
disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request*
baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) |Tim 10 — Diagnosis sumbatan pompa dari getaran dan suara (pembimbing: Christyan Tamaro Nadeak)|
| Sumber dataset | Data sesi simulasi rencana/t10-pompa-sumbatan.yaml (imu.csv baris imu = pompa, 6 kanal, 400 Hz & audio 16 kHz) / tautan dataset pada kartu Kasus tim di Workbench & data/MANIFEST.json(tautan dari kartu Kasus tim) |
| Jenis tugas (`TUGAS`) | klasifikasi (3 kelas)|
| Target / label | Tingkat sumbatan pompa (3 kelas: 0%, 50%, 90%) |
| Ukuran data latih / validasi / uji | … / … / … |
| Cara split | Data uji dipisah per blok (tanpa blok yang sama muncul di latih dan uji sekaligus); latih/validasi selaras dengan src.common.split (split.indeks seed 2026 / indeks_urut sesuai urutan waktu/blok) |
| Metrik utama untuk komparasi | macro-F1 (F1-makro) |
| Praproses yang sama untuk semua model | Potong jendela 1 detik pada getaran IMU (6 kanal, 400 Hz) dan audio (16 kHz); buang 1 detik pertama setiap kondisi; normalisasi dihitung dari data latih saja lalu diterapkan ke validasi dan uji |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop (atau sesuai yang disetujui pembimbing) |
| Evaluasi data uji | sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) |
| `data_hash` saat dibekukan | Diisi dari results/baseline/metrics.json (atau data/MANIFEST.json) setelah baseline/data tersedia |

Disetujui pembimbing pada: … (tautan *pull request*)
