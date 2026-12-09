"""Pemuat data kasus tim — MILIK TIM, dibekukan setelah Sprint 0 dengan persetujuan pembimbing.

Isi oleh Penjaga Data & Evaluasi. Kontrak yang dipakai penilai dan baseline starter:

    TUGAS = "klasifikasi"  # atau "regresi"
    muat() -> (X_train, y_train, X_val, y_val, X_test, y_test)

- X berupa array NumPy (bentuk bebas: [N, fitur], [N, C, H, W], [N, langkah, fitur]);
  y klasifikasi = label bulat 0..K-1, y regresi = float.
- Split latih/validasi WAJIB memakai ``src.common.split`` (seed 2026) agar sama di semua laptop.
- y_test boleh ``None`` bila dataset tidak punya bagian uji; bila ada, data uji hanya dievaluasi
  sekali di sprint terakhir.
- Berkas data dibaca dari ``data/`` dan dicantumkan di ``data/MANIFEST.json`` (sidik data).

Contoh lengkap: ``contoh_fashion_mnist.py`` di folder ini.
"""
from __future__ import annotations

from pathlib import Path
import wave
import numpy as np
import pandas as pd

from src.common import manifest, split

TUGAS = "klasifikasi"
FS_IMU = 400
FS_AUDIO = 16000
DURASI_JENDELA_DETIK = 1.0
BUANG_AWAL_DETIK = 1.0
KANAL_IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
PETA_LABEL = {"0%": 0, "50%": 1, "90%": 2}


def cek_anti_irisan_blok(blok_latih, blok_uji) -> None:
    """Pastikan tidak ada blok yang muncul di data latih dan data uji sekaligus."""
    set_latih = set(blok_latih)
    set_uji = set(blok_uji)
    irisan = sorted(set_latih.intersection(set_uji), key=str)
    if irisan:
        raise ValueError(f"Kebocoran blok terdeteksi antara latih dan uji: {irisan}")


def _baca_wav_mono(path_wav: Path) -> tuple[np.ndarray, int]:
    """Baca file WAV mono/multikanal dan kembalikan array float32 [-1, 1] + sample rate."""
    with wave.open(str(path_wav), "rb") as wf:
        sr = wf.getframerate()
        n_kanal = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Format sampwidth {sampwidth} byte belum didukung pada {path_wav}")

    if n_kanal > 1:
        data = data.reshape(-1, n_kanal).mean(axis=1)
    return data.astype(np.float32), sr


def _resample_1d(sinyal: np.ndarray, sr_asal: int, sr_target: int) -> np.ndarray:
    """Resample sinyal 1D secara linear/interpolasi ke sample rate target."""
    if len(sinyal) == 0 or sr_asal == sr_target:
        return sinyal.astype(np.float32)
    durasi = len(sinyal) / float(sr_asal)
    n_target = max(1, int(round(durasi * sr_target)))
    t_asal = np.linspace(0.0, durasi, num=len(sinyal), endpoint=False)
    t_target = np.linspace(0.0, durasi, num=n_target, endpoint=False)
    return np.interp(t_target, t_asal, sinyal).astype(np.float32)


def _siapkan_audio_terhubung(folder_sesi: Path) -> tuple[np.ndarray, np.ndarray]:
    """Gabungkan segmen audio dari audio_index.csv dan kembalikan (waktu_detik, sampel_16k)."""
    idx_path = folder_sesi / "audio_index.csv"
    if not idx_path.exists():
        raise FileNotFoundError(f"Berkas audio_index.csv tidak ditemukan di {folder_sesi}")

    df_idx = pd.read_csv(idx_path).sort_values("t_mulai_host").reset_index(drop=True)
    daftar_t: list[np.ndarray] = []
    daftar_x: list[np.ndarray] = []

    for _, row in df_idx.iterrows():
        nama_berkas = str(row["berkas"])
        path_wav = folder_sesi / nama_berkas
        if not path_wav.exists():
            path_wav = folder_sesi / "audio" / Path(nama_berkas).name
        if not path_wav.exists():
            continue

        sinyal, sr_asli = _baca_wav_mono(path_wav)
        sr_pakai = int(row["sample_rate"]) if "sample_rate" in row and pd.notna(row["sample_rate"]) else sr_asli
        sinyal_16k = _resample_1d(sinyal, sr_pakai, FS_AUDIO)
        t0 = float(row["t_mulai_host"])
        t_vec = t0 + (np.arange(len(sinyal_16k), dtype=np.float64) / FS_AUDIO)

        daftar_t.append(t_vec)
        daftar_x.append(sinyal_16k)

    if not daftar_x:
        raise FileNotFoundError(f"Tidak ada berkas audio valid yang terbaca dari {idx_path}")

    waktu_audio = np.concatenate(daftar_t)
    sinyal_audio = np.concatenate(daftar_x)
    return waktu_audio, sinyal_audio


def _normalisasi_dari_latih(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hitung mean dan std hanya dari data latih lalu terapkan ke semua split."""
    axes = tuple(range(x_train.ndim - 1))
    mean = x_train.mean(axis=axes, keepdims=True)
    std = x_train.std(axis=axes, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)

    return (
        ((x_train - mean) / std).astype(np.float32),
        ((x_val - mean) / std).astype(np.float32),
        ((x_test - mean) / std).astype(np.float32),
    )


def _ambil_jendela_sesi(
    folder_sesi: Path,
    izinkan_fallback_kipas: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ekstrak jendela 1 detik (buang 1 detik awal kondisi) beserta label & id blok."""
    label_path = folder_sesi / "label.csv"
    imu_path = folder_sesi / "imu.csv"
    if not label_path.exists() or not imu_path.exists():
        raise FileNotFoundError("label.csv atau imu.csv tidak ditemukan di folder sesi.")

    df_label = pd.read_csv(label_path)
    df_imu = pd.read_csv(imu_path, low_memory=False)

    if "imu" in df_imu.columns:
        df_pompa = df_imu[df_imu["imu"].astype(str).str.strip() == "pompa"].copy()
        if df_pompa.empty:
            if izinkan_fallback_kipas:
                df_pompa = df_imu.copy()
            else:
                raise ValueError(
                    "Tidak ada baris dengan imu == 'pompa' pada imu.csv di sesi ini. "
                    "Pastikan data getaran pompa tersedia atau gunakan sesi yang memiliki baris imu='pompa'."
                )
    else:
        df_pompa = df_imu.copy()

    df_pompa = df_pompa.sort_values("t_host").reset_index(drop=True)
    t_imu = df_pompa["t_host"].to_numpy(dtype=np.float64)
    val_imu = df_pompa[KANAL_IMU].to_numpy(dtype=np.float32)

    waktu_audio, sinyal_audio = _siapkan_audio_terhubung(folder_sesi)

    n_sampel_imu = int(round(DURASI_JENDELA_DETIK * FS_IMU))
    n_sampel_audio = int(round(DURASI_JENDELA_DETIK * FS_AUDIO))

    fitur_jendela: list[np.ndarray] = []
    label_jendela: list[int] = []
    blok_jendela: list[str] = []

    for _, baris in df_label.iterrows():
        sumbatan_str = str(baris["sumbatan"]).strip()
        if sumbatan_str not in PETA_LABEL:
            continue
        y_cls = PETA_LABEL[sumbatan_str]

        t_awal = float(baris["t_mulai_host"]) + BUANG_AWAL_DETIK
        t_akhir = float(baris["t_selesai_host"])
        if t_akhir - t_awal < DURASI_JENDELA_DETIK:
            continue

        id_blok = f"blok_{baris['blok']}_ub_{baris.get('ulangan_blok', 0)}"

        t_mulai_win = t_awal
        while t_mulai_win + DURASI_JENDELA_DETIK <= t_akhir + 1e-9:
            t_selesai_win = t_mulai_win + DURASI_JENDELA_DETIK

            idx_imu = np.flatnonzero((t_imu >= t_mulai_win) & (t_imu < t_selesai_win))
            idx_aud = np.flatnonzero((waktu_audio >= t_mulai_win) & (waktu_audio < t_selesai_win))

            if len(idx_imu) >= 10 and len(idx_aud) >= 100:
                t_grid_imu = np.linspace(t_mulai_win, t_selesai_win, n_sampel_imu, endpoint=False)
                imu_win = np.column_stack(
                    [np.interp(t_grid_imu, t_imu[idx_imu], val_imu[idx_imu, c]) for c in range(len(KANAL_IMU))]
                ).astype(np.float32)

                t_grid_aud = np.linspace(t_mulai_win, t_selesai_win, n_sampel_audio, endpoint=False)
                aud_win = np.interp(t_grid_aud, waktu_audio[idx_aud], sinyal_audio[idx_aud]).astype(np.float32)

                # Ringkasan energi per jendela 1 detik: 6 kanal IMU (mean & std) + energi/RMS audio -> 13 fitur
                fitur_1d = np.concatenate(
                    [
                        imu_win.mean(axis=0),
                        imu_win.std(axis=0),
                        np.array([np.sqrt(np.mean(aud_win**2) + 1e-12)], dtype=np.float32),
                    ]
                )
                fitur_jendela.append(fitur_1d)
                label_jendela.append(y_cls)
                blok_jendela.append(id_blok)

            t_mulai_win += DURASI_JENDELA_DETIK

    if not fitur_jendela:
        raise ValueError("Tidak ada jendela 1 detik valid yang berhasil dibentuk dari sesi ini.")

    return (
        np.asarray(fitur_jendela, dtype=np.float32),
        np.asarray(label_jendela, dtype=np.int64),
        np.asarray(blok_jendela, dtype=object),
    )


def muat(
    folder_sesi: str | Path | None = None,
    porsi_uji: float = 0.2,
    porsi_val: float = 0.1,
    seed: int = 2026,
    izinkan_fallback_kipas: bool = False,
):
    """Muat (X_train, y_train, X_val, y_val, X_test, y_test) dengan split uji per blok."""
    if folder_sesi is None:
        _ = manifest.baca()
        raise NotImplementedError(
            "Berikan path folder_sesi (misalnya 'data/sesi-20261117-074827') atau sesuaikan dengan data/MANIFEST.json."
        )

    X, y, blok = _ambil_jendela_sesi(Path(folder_sesi), izinkan_fallback_kipas=izinkan_fallback_kipas)

    blok_unik = np.array(sorted(set(blok), key=str), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(blok_unik)

    n_blok_uji = max(1, int(round(len(blok_unik) * porsi_uji)))
    if n_blok_uji >= len(blok_unik):
        n_blok_uji = 1

    set_blok_uji = set(blok_unik[:n_blok_uji])
    mask_uji = np.array([b in set_blok_uji for b in blok], dtype=bool)
    mask_non_uji = ~mask_uji

    X_test, y_test = X[mask_uji], y[mask_uji]
    X_rem, y_rem = X[mask_non_uji], y[mask_non_uji]

    blok_latih = blok[mask_non_uji]
    blok_uji = blok[mask_uji]
    cek_anti_irisan_blok(blok_latih, blok_uji)

    # Split latih / validasi selaras dengan src.common.split (seed 2026)
    idx_rem = np.arange(len(X_rem))
    if hasattr(split, "indeks"):
        try:
            idx_train, idx_val = split.indeks(len(X_rem), porsi_val=porsi_val, seed=seed)
        except TypeError:
            idx_train, idx_val = split.indeks(idx_rem, porsi_val, seed)
    else:
        n_val = max(1, int(round(len(idx_rem) * porsi_val)))
        perm = rng.permutation(idx_rem)
        idx_val = perm[:n_val]
        idx_train = perm[n_val:]

    X_train, y_train = X_rem[idx_train], y_rem[idx_train]
    X_val, y_val = X_rem[idx_val], y_rem[idx_val]

    X_train, X_val, X_test = _normalisasi_dari_latih(X_train, X_val, X_test)
    return X_train, y_train, X_val, y_val, X_test, y_test
