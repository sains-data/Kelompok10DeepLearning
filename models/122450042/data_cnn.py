"""Pemotong jendela untuk jalur CNN (122450042), mengikuti protokol tim S1 di src/protokol/PROTOKOL.md.

- Jendela 1 detik tanpa tumpang-tindih, detik pertama tiap kondisi dibuang.
- Waktu IMU memakai jam ESP32 (``t_esp_ms``) yang digeser ke jam komputer meja (median selisih),
  karena ``t_host`` ikut tertunda saat Wi-Fi tersendat. Jendela dibuang bila sampel IMU < 90 %
  dari 400 atau berisi nilai rusak (> 5000 hitungan dari median).
- Audio 48 kHz diturunkan ke 16 kHz (resample_poly).
- Split S1 tim: ``blok == 3`` ditahan sebagai uji (tidak disentuh di Sprint 2),
  latih = ``ulangan_blok == 1``, validasi = ``ulangan_blok == 2``; dicek dengan
  ``cek_anti_irisan_blok`` dari protokol tim.

Hasil pemotongan di-cache di ``models/122450042/.cache/`` (diabaikan git).
"""
from __future__ import annotations

import hashlib
import sys
import wave
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol.data import FS_AUDIO, FS_IMU, KANAL_IMU, PETA_LABEL, cek_anti_irisan_blok  # noqa: E402

NAMA_SESI = "sesi-20261117-074827"
KANDIDAT_SESI = [AKAR / "data" / NAMA_SESI, AKAR / "data" / "sesi" / NAMA_SESI]
BUANG_AWAL = 1.0
MIN_ISI_IMU = 0.9
VERSI = "v2"
CACHE = Path(__file__).resolve().parent / ".cache"


def folder_sesi() -> Path:
    for p in KANDIDAT_SESI:
        if (p / "label.csv").exists():
            return p
    raise FileNotFoundError(f"Sesi {NAMA_SESI} tidak ditemukan; ekstrak arsip sesi ke salah satu: "
                            + ", ".join(str(p.relative_to(AKAR)) for p in KANDIDAT_SESI))


def _baca_wav(p: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(p), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    dt = {2: np.int16, 4: np.int32}[sw]
    x = np.frombuffer(raw, dtype=dt).astype(np.float32) / float(np.iinfo(dt).max)
    return (x.reshape(-1, ch).mean(1) if ch > 1 else x), sr


def _audio_16k(S: Path) -> list[tuple[float, np.ndarray]]:
    import pandas as pd
    from scipy.signal import resample_poly

    out = []
    for _, r in pd.read_csv(S / "audio_index.csv").sort_values("t_mulai_host").iterrows():
        p = S / str(r["berkas"])
        x, sr = _baca_wav(p if p.is_file() else S / "audio" / Path(str(r["berkas"])).name)
        if sr != FS_AUDIO:
            g = np.gcd(sr, FS_AUDIO)
            x = resample_poly(x, FS_AUDIO // g, sr // g).astype(np.float32)
        out.append((float(r["t_mulai_host"]), x))
    return out


def _potong_audio(segmen, t0: float) -> np.ndarray | None:
    for ts, x in segmen:
        i = int(round((t0 - ts) * FS_AUDIO))
        if 0 <= i and i + FS_AUDIO <= len(x):
            return x[i:i + FS_AUDIO]
    return None


def _potong(S: Path) -> dict[str, np.ndarray]:
    import pandas as pd

    lab = pd.read_csv(S / "label.csv")
    imu = pd.read_csv(S / "imu.csv", low_memory=False)
    imu = imu[imu["imu"].astype(str).str.strip().isin(["k", "pompa"])]   # sesi ini: "k" = MPU6050 di pompa
    for c in KANAL_IMU:
        imu[c] = pd.to_numeric(imu[c], errors="coerce")
    imu = imu.dropna(subset=KANAL_IMU)
    t_esp = imu["t_esp_ms"].to_numpy(np.float64) / 1000.0
    t_imu = t_esp + float(np.median(imu["t_host"].to_numpy() - t_esp))
    v = imu[KANAL_IMU].to_numpy(np.float32)
    rusak = (np.abs(v - np.median(v, 0)) > 5000).any(1)
    audio = _audio_16k(S)

    d = {k: [] for k in ("imu", "audio", "y", "no", "pompa", "ub", "blok")}
    grid = np.arange(FS_IMU) / FS_IMU
    for _, r in lab.iterrows():
        t = float(r["t_mulai_host"]) + BUANG_AWAL
        while t + 1.0 <= float(r["t_selesai_host"]) + 1e-6:
            a, b = np.searchsorted(t_imu, [t, t + 1.0])
            if b - a >= MIN_ISI_IMU * FS_IMU and not rusak[a:b].any():
                au = _potong_audio(audio, t)
                if au is not None:
                    d["imu"].append(np.column_stack([np.interp(t + grid, t_imu[a:b], v[a:b, c])
                                                     for c in range(6)]).astype(np.float32))
                    d["audio"].append(au)
                    d["y"].append(PETA_LABEL[str(r["sumbatan"]).strip()])
                    for k, kol in (("no", "no"), ("pompa", "pompa"), ("ub", "ulangan_blok"), ("blok", "blok")):
                        d[k].append(int(r[kol]))
            t += 1.0
    return {k: np.asarray(x) for k, x in d.items()}


def jendela() -> dict[str, np.ndarray]:
    S = folder_sesi()
    kunci = hashlib.sha256(f"{VERSI}{(S / 'imu.csv').stat().st_size}{(S / 'label.csv').stat().st_size}".encode())
    f = CACHE / f"jendela_{kunci.hexdigest()[:12]}.npz"
    if f.exists():
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    d = _potong(S)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, **d)
    return d


def muat_s1() -> dict[str, dict[str, np.ndarray]]:
    """Split S1 tim: {"latih", "val", "uji"} masing-masing berisi imu, audio, y, no, pompa, ub, blok."""
    d = jendela()
    uji = d["blok"] == 3
    cek_anti_irisan_blok(d["blok"][~uji], d["blok"][uji])
    topeng = {"latih": ~uji & (d["ub"] == 1), "val": ~uji & (d["ub"] == 2), "uji": uji}
    cek_anti_irisan_blok([f"{b}_{u}" for b, u in zip(d["blok"][topeng["latih"]], d["ub"][topeng["latih"]])],
                         [f"{b}_{u}" for b, u in zip(d["blok"][topeng["val"]], d["ub"][topeng["val"]])])
    return {n: {k: v[m] for k, v in d.items()} for n, m in topeng.items()}


def normalisasi(X_latih: np.ndarray, *lain: np.ndarray, sumbu=(0, 1)):
    """Standarisasi per kanal dengan rerata/simpangan dari data latih saja."""
    mu = X_latih.mean(axis=sumbu, keepdims=True)
    sd = X_latih.std(axis=sumbu, keepdims=True) + 1e-6
    return tuple((X - mu) / sd for X in (X_latih, *lain))


if __name__ == "__main__":
    for n, s in muat_s1().items():
        print(n, len(s["y"]), "jendela,", len(set(s["no"])), "kondisi, per kelas", np.bincount(s["y"], minlength=3).tolist())
