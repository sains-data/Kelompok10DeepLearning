# AI_LOG — Tim 10 (Kelompok10DeepLearning)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-01 | 123450093 | ChatGPT / Codex | Panduan setup Python, diagnosis Git dan push, uji baseline contoh, serta tindak lanjut review PR #3 | Panduan disesuaikan dengan folder dan cabang pribadi. Fashion-MNIST diuji pada salinan terpisah; hasil diperiksa dari eksekusi lokal dan dibedakan dari hasil kasus pompa. Catatan dipindahkan mengikuti sprint/README.md dan review rekan. |
| 2026-11-01 | 123450093 | ChatGPT / Codex | Penyusunan usulan judul dan ringkasan profil Galeri AKG | Klaim rekaman dan evaluasi ditulis sebagai rencana; hasil pompa ditandai belum tersedia dan petunjuk reproduksi sebagai target. Usulan tetap perlu disepakati tim. |
| 2026-12-08 | 122450042 | Claude Code | Membaca data sesi meja 17 Nov, membuat pemotong jendela 1 detik dan CNN getaran/suara untuk jalur saya, menjalankan ablation, dan merapikan run_all.py agar menjalankan semua jalur | Pemuat data yang awalnya ditulis AI di src/protokol saya batalkan karena bertabrakan dengan PR Penjaga Data; jalur CNN saya ikutkan split S1 tim dan pemotongnya dipindah ke folder saya sendiri. Dari ablation saya memilih model getaran saja (F1 0,596 ± 0,018) karena versi gabung dan suara lebih rendah, dan tetap membuang offset DC karena tanpa itu model menghafal blok (F1 0,159). Commit dan pull request saya buat sendiri. |
| 2026-12-10 | 122450042 | Claude Code | Sprint 2: grid tuning CNN (lr × dropout × epoch), ablation 3 seed, ukuran ONNX dan latensi, run_all.py dengan pembanding Random Forest, README reproduksi, requirements dipatok | Konfigurasi akhir dipilih yang paling stabil antar-seed (F1 0,606 ± 0,002), bukan yang tertinggi di satu seed; di catatan.md saya tulis bahwa validasi dipakai berulang sehingga angkanya agak optimistis. Evaluasi --final tidak dijalankan karena dilarang di Sprint 2. Folder anggota lain tidak diubah. |
