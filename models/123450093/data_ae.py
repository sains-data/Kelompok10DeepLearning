"""Pemuat data dan pemotong jendela untuk jalur Autoencoder (123450093).

Mengikuti protokol tim S1 di ``src/protokol/PROTOKOL.md``:
- Sesi primer: ``data/sesi-20261117-074827`` (``imu == 'k'`` dipakai sebagai
  fallback karena kanal ``imu == 'pompa'`` bernilai 0 baris pada sesi ini).
- Baris non-numerik pada ``imu.csv`` dibersihkan, detik pertama setiap kondisi
  dibuang (``BUANG_AWAL_DETIK = 1.0``), jendela 1 detik tanpa tumpang-tindih.
- Audio di-resample ke 16 kHz lalu diekstrak menjadi spektrogram Log-Mel 32x32.
- Split S1 (lintas-ulangan-blok): ``blok == 3`` ditahan sebagai uji (tidak
  disentuh pada Sprint 2), ``ulangan_blok == 1`` sebagai latih, dan
  ``ulangan_blok == 2`` sebagai validasi, diverifikasi ``cek_anti_irisan_blok``.
- Mendukung split diagnostik S0, pemilihan modalitas (``gabung|imu|audio``),
  filter daya (``D0|D1``), dan opsi buang offset DC per jendela.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common import split as common_split  # noqa: E402
from src.protokol.data import (  # noqa: E402
    BUANG_AWAL_DETIK,
    DURASI_JENDELA_DETIK,
    FS_AUDIO,
    FS_IMU,
    KANAL_IMU,
    PETA_LABEL,
    _baca_wav_mono,
    cek_anti_irisan_blok,
)

NAMA_SESI = "sesi-20261117-074827"
KANDIDAT_SESI = [AKAR / "data" / NAMA_SESI, AKAR / "data" / "sesi" / NAMA_SESI]
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
VERSI_CACHE = "ae_v1"
N_MELS = 32
N_FRAMES = 32
N_FFT = 512


def folder_sesi() -> Path:
    """Temukan folder sesi primer Tim 10."""
    for p in KANDIDAT_SESI:
        if (p / "label.csv").exists():
            return p
    raise FileNotFoundError(
        f"Sesi {NAMA_SESI} belum ditemukan; ekstrak arsip sesi ke data/{NAMA_SESI}/."
    )


def _buat_filterbank_mel(sr: int = FS_AUDIO, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """Bangun filterbank Mel segitiga dengan pure NumPy."""
    f_min, f_max = 50.0, sr / 2.0
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        k_l, k_c, k_r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(k_l, k_c):
            if k_c > k_l:
                fb[m - 1, k] = (k - k_l) / (k_c - k_l)
        for k in range(k_c, k_r):
            if k_r > k_c:
                fb[m - 1, k] = (k_r - k) / (k_r - k_c)
    return fb


def _muat_segmen_audio(sesi_dir: Path) -> list[tuple[float, float, np.ndarray]]:
    """Muat semua berkas WAV dari audio_index.csv dan resample ke 16 kHz."""
    idx_path = sesi_dir / "audio_index.csv"
    df_idx = pd.read_csv(idx_path).sort_values("t_mulai_host").reset_index(drop=True)
    segmen: list[tuple[float, float, np.ndarray]] = []
    for _, row in df_idx.iterrows():
        nama = str(row["berkas"])
        p = sesi_dir / nama
        if not p.is_file():
            p = sesi_dir / "audio" / Path(nama).name
        if not p.is_file():
            continue
        x, sr_asli = _baca_wav_mono(p)
        sr = int(row["sample_rate"]) if "sample_rate" in row and pd.notna(row["sample_rate"]) else sr_asli
        if sr != FS_AUDIO:
            g = int(np.gcd(sr, FS_AUDIO))
            x = resample_poly(x, FS_AUDIO // g, sr // g).astype(np.float32)
        t0 = float(row["t_mulai_host"])
        t1 = t0 + len(x) / float(FS_AUDIO)
        segmen.append((t0, t1, x))
    if not segmen:
        raise FileNotFoundError(f"Tidak ada berkas audio valid pada {idx_path}")
    return segmen


def _potong_audio(segmen: list[tuple[float, float, np.ndarray]], t_win: float, n_target: int) -> np.ndarray | None:
    """Ambil potongan audio 16 kHz sepanjang ``n_target`` sampel mulai dari ``t_win``."""
    for t0, t1, x in segmen:
        if t1 <= t_win:
            continue
        if t0 > t_win:
            break
        s0 = int(round((t_win - t0) * FS_AUDIO))
        if 0 <= s0 and s0 + n_target <= len(x):
            return x[s0 : s0 + n_target]
    return None


def _ekstrak_log_mel(aud_win: np.ndarray, fb: np.ndarray, hann: np.ndarray) -> np.ndarray:
    """Hitung spektrogram Log-Mel [N_MELS, N_FRAMES] dari audio 1 detik."""
    step = len(aud_win) // N_FRAMES  # 16000 // 32 = 500 sampel/frame
    frames = aud_win[: N_FRAMES * step].reshape(N_FRAMES, step) * hann[None, :]
    spec_pow = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel = np.log1p(spec_pow @ fb.T).T  # [N_MELS, N_FRAMES]
    return mel.astype(np.float32)


def _bangun_jendela(sesi_dir: Path) -> dict[str, np.ndarray]:
    """Potong seluruh jendela 1 detik dari sesi primer dengan cache lokal."""
    kunci = hashlib.sha256(
        f"{VERSI_CACHE}:{(sesi_dir / 'imu.csv').stat().st_size}:{(sesi_dir / 'label.csv').stat().st_size}".encode()
    ).hexdigest()[:12]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"jendela_{kunci}.npz"
    if cache_file.exists():
        with np.load(cache_file) as z:
            return {k: z[k] for k in z.files}

    df_label = pd.read_csv(sesi_dir / "label.csv")
    df_imu = pd.read_csv(sesi_dir / "imu.csv", low_memory=False)
    if "imu" in df_imu.columns:
        df_pompa = df_imu[df_imu["imu"].astype(str).str.strip() == "pompa"].copy()
        if df_pompa.empty:
            df_pompa = df_imu.copy()
    else:
        df_pompa = df_imu.copy()

    for col in ["t_host"] + KANAL_IMU:
        df_pompa[col] = pd.to_numeric(df_pompa[col], errors="coerce")
    df_pompa = df_pompa.dropna(subset=["t_host"] + KANAL_IMU).sort_values("t_host").reset_index(drop=True)

    t_imu = df_pompa["t_host"].to_numpy(dtype=np.float64)
    val_imu = df_pompa[KANAL_IMU].to_numpy(dtype=np.float32)
    segmen_audio = _muat_segmen_audio(sesi_dir)

    fb = _buat_filterbank_mel()
    step_aud = FS_AUDIO // N_FRAMES
    hann = np.hanning(step_aud).astype(np.float32)
    grid_imu = np.arange(FS_IMU, dtype=np.float64) / FS_IMU

    out: dict[str, list] = {k: [] for k in ("imu", "mel", "y", "blok", "ub", "daya", "no")}
    for _, row in df_label.iterrows():
        sumbatan = str(row["sumbatan"]).strip()
        if sumbatan not in PETA_LABEL:
            continue
        y_cls = PETA_LABEL[sumbatan]
        t_awal = float(row["t_mulai_host"]) + BUANG_AWAL_DETIK
        t_akhir = float(row["t_selesai_host"])
        if t_akhir - t_awal < DURASI_JENDELA_DETIK:
            continue

        t_win = t_awal
        while t_win + DURASI_JENDELA_DETIK <= t_akhir + 1e-6:
            t_end = t_win + DURASI_JENDELA_DETIK
            i0 = int(np.searchsorted(t_imu, t_win, side="left"))
            i1 = int(np.searchsorted(t_imu, t_end, side="left"))
            if (i1 - i0) >= 10:
                aud_win = _potong_audio(segmen_audio, t_win, FS_AUDIO)
                if aud_win is not None:
                    imu_win = np.column_stack(
                        [np.interp(t_win + grid_imu, t_imu[i0:i1], val_imu[i0:i1, c]) for c in range(len(KANAL_IMU))]
                    ).astype(np.float32)
                    mel_win = _ekstrak_log_mel(aud_win, fb, hann)
                    out["imu"].append(imu_win)
                    out["mel"].append(mel_win)
                    out["y"].append(y_cls)
                    out["blok"].append(int(row["blok"]))
                    out["ub"].append(int(row.get("ulangan_blok", 1)))
                    out["daya"].append(int(row.get("pompa", 0)))
                    out["no"].append(int(row.get("no", 0)))
            t_win += DURASI_JENDELA_DETIK

    if not out["y"]:
        raise ValueError("Tidak ada jendela valid yang berhasil diekstrak.")

    hasil = {
        "imu": np.asarray(out["imu"], dtype=np.float32),
        "mel": np.asarray(out["mel"], dtype=np.float32),
        "y": np.asarray(out["y"], dtype=np.int64),
        "blok": np.asarray(out["blok"], dtype=np.int64),
        "ub": np.asarray(out["ub"], dtype=np.int64),
        "daya": np.asarray(out["daya"], dtype=np.int64),
        "no": np.asarray(out["no"], dtype=np.int64),
    }
    np.savez_compressed(cache_file, **hasil)
    return hasil


def _normalisasi(x_tr: np.ndarray, x_va: np.ndarray, x_te: np.ndarray, axes: tuple[int, ...]):
    mu = x_tr.mean(axis=axes, keepdims=True)
    sd = x_tr.std(axis=axes, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (
        ((x_tr - mu) / sd).astype(np.float32),
        ((x_va - mu) / sd).astype(np.float32),
        ((x_te - mu) / sd).astype(np.float32),
    )


def siapkan_data(
    split_skema: str = "S1",
    daya: str = "D0",
    buang_dc_imu: bool = True,
    buang_dc_audio: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Kembalikan dict split ``{"latih", "val", "uji"}`` sesuai protokol tim."""
    d = _bangun_jendela(folder_sesi())
    if daya == "D1":
        m_daya = d["daya"] == 255
        d = {k: v[m_daya] for k, v in d.items()}
    elif daya != "D0":
        raise ValueError(f"Filter daya tidak dikenal: {daya}")

    mask_uji = d["blok"] == 3
    mask_dev = ~mask_uji
    cek_anti_irisan_blok(d["blok"][mask_dev], d["blok"][mask_uji])

    dev = {k: v[mask_dev] for k, v in d.items()}
    uji = {k: v[mask_uji] for k, v in d.items()}

    if split_skema == "S1":
        m_tr = dev["ub"] == 1
        m_va = dev["ub"] == 2
        cek_anti_irisan_blok(
            [f"{b}_{u}" for b, u in zip(dev["blok"][m_tr], dev["ub"][m_tr])],
            [f"{b}_{u}" for b, u in zip(dev["blok"][m_va], dev["ub"][m_va])],
        )
        latih = {k: v[m_tr] for k, v in dev.items()}
        val = {k: v[m_va] for k, v in dev.items()}
    elif split_skema == "S0":
        idx_tr, idx_va = common_split.indeks(len(dev["y"]), porsi_val=0.2)
        latih = {k: v[idx_tr] for k, v in dev.items()}
        val = {k: v[idx_va] for k, v in dev.items()}
    else:
        raise ValueError(f"Skema split tidak dikenal: {split_skema}")

    imu_tr, imu_va, imu_te = latih["imu"].copy(), val["imu"].copy(), uji["imu"].copy()
    if buang_dc_imu:
        imu_tr = imu_tr - imu_tr.mean(axis=1, keepdims=True)
        imu_va = imu_va - imu_va.mean(axis=1, keepdims=True)
        imu_te = imu_te - imu_te.mean(axis=1, keepdims=True)
    # Transpose ke [N, 6, 400] agar selaras dengan Conv1d PyTorch
    imu_tr, imu_va, imu_te = _normalisasi(
        imu_tr.transpose(0, 2, 1),
        imu_va.transpose(0, 2, 1),
        imu_te.transpose(0, 2, 1),
        axes=(0, 2),
    )

    mel_tr, mel_va, mel_te = latih["mel"].copy(), val["mel"].copy(), uji["mel"].copy()
    if buang_dc_audio:
        mel_tr = mel_tr - mel_tr.mean(axis=(1, 2), keepdims=True)
        mel_va = mel_va - mel_va.mean(axis=(1, 2), keepdims=True)
        mel_te = mel_te - mel_te.mean(axis=(1, 2), keepdims=True)
    mel_tr, mel_va, mel_te = _normalisasi(mel_tr, mel_va, mel_te, axes=(0, 2))

    latih["imu"], val["imu"], uji["imu"] = imu_tr, imu_va, imu_te
    latih["mel"], val["mel"], uji["mel"] = mel_tr, mel_va, mel_te
    return {"latih": latih, "val": val, "uji": uji}


if __name__ == "__main__":
    s = siapkan_data()
    for nama, bag in s.items():
        print(
            f"{nama}: n={len(bag['y'])}, imu={bag['imu'].shape}, mel={bag['mel'].shape}, "
            f"kelas={np.bincount(bag['y'], minlength=3).tolist()}"
        )
