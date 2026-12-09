"""Pembanding non-deep learning: Fitur statistik + FFT (RMS, puncak, kurtosis, energi pita) + Random Forest.

Contoh penggunaan:
    python -m src.protokol.baseline_rf --sesi data/sesi-20261117-074827 --seed 2026
    python -m src.protokol.baseline_rf --sesi data/sesi-primer --seed 2026 --final
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common.evaluate import metrik_klasifikasi  # noqa: E402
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

PITA_IMU_HZ = [(0.0, 25.0), (25.0, 50.0), (50.0, 100.0), (100.0, 200.0)]
PITA_AUDIO_HZ = [
    (0.0, 250.0),
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 4000.0),
    (4000.0, 8000.0),
]


def _statistik_dan_fft(sinyal: np.ndarray, fs: float, pita_hz: list[tuple[float, float]]) -> list[float]:
    """Ekstrak mean, std, RMS, puncak, kurtosis, frekuensi puncak, dan energi pita FFT dari sinyal 1D."""
    x = np.asarray(sinyal, dtype=np.float64)
    mu = float(x.mean())
    sd = float(x.std())
    rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    puncak = float(np.max(np.abs(x)))
    if sd > 1e-12:
        z = (x - mu) / sd
        kurtosis = float(np.mean(z**4) - 3.0)
    else:
        kurtosis = 0.0

    # FFT tanpa komponen DC agar energi pita mencerminkan osilasi/getaran
    x_ac = x - mu
    spec = np.abs(np.fft.rfft(x_ac)) ** 2
    freqs = np.fft.rfftfreq(len(x_ac), d=1.0 / fs)
    idx_max = int(np.argmax(spec[1:]) + 1) if len(spec) > 1 else 0
    freq_puncak = float(freqs[idx_max]) if len(freqs) > 0 else 0.0

    fitur = [mu, sd, rms, puncak, kurtosis, freq_puncak]
    for f_lo, f_hi in pita_hz:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        energi = float(np.log1p(spec[mask].sum())) if np.any(mask) else 0.0
        fitur.append(energi)
    return fitur


def _ekstrak_fitur_jendela(imu_win: np.ndarray, aud_win: np.ndarray) -> np.ndarray:
    """Gabungkan fitur statistik + FFT dari 6 kanal IMU dan 1 kanal audio."""
    fitur: list[float] = []
    for c in range(imu_win.shape[1]):
        fitur.extend(_statistik_dan_fft(imu_win[:, c], FS_IMU, PITA_IMU_HZ))
    fitur.extend(_statistik_dan_fft(aud_win, FS_AUDIO, PITA_AUDIO_HZ))
    return np.asarray(fitur, dtype=np.float32)


def _muat_segmen_audio(folder_sesi: Path) -> list[tuple[float, float, int, np.ndarray]]:
    """Muat daftar segmen WAV dari audio_index.csv."""
    idx_path = folder_sesi / "audio_index.csv"
    if not idx_path.exists():
        raise FileNotFoundError(f"audio_index.csv tidak ditemukan di {folder_sesi}")

    df_idx = pd.read_csv(idx_path).sort_values("t_mulai_host").reset_index(drop=True)
    segmen: list[tuple[float, float, int, np.ndarray]] = []
    for _, row in df_idx.iterrows():
        nama_berkas = str(row["berkas"])
        path_wav = folder_sesi / nama_berkas
        if not path_wav.exists():
            path_wav = folder_sesi / "audio" / Path(nama_berkas).name
        if not path_wav.exists():
            continue
        sinyal, sr_asli = _baca_wav_mono(path_wav)
        sr = int(row["sample_rate"]) if "sample_rate" in row and pd.notna(row["sample_rate"]) else sr_asli
        t0 = float(row["t_mulai_host"])
        t1 = t0 + len(sinyal) / float(sr)
        segmen.append((t0, t1, sr, sinyal))
    if not segmen:
        raise FileNotFoundError(f"Tidak ada berkas audio valid terbaca dari {idx_path}")
    return segmen


def _potong_audio(
    segmen: list[tuple[float, float, int, np.ndarray]],
    t_win: float,
    t_end: float,
    n_target: int,
) -> np.ndarray | None:
    """Ambil potongan audio pada [t_win, t_end] dengan jumlah sampel n_target."""
    for t0, t1, sr, sinyal in segmen:
        if t1 <= t_win:
            continue
        if t0 >= t_end:
            break
        if t0 <= t_win and t1 >= t_end:
            s0 = int(round((t_win - t0) * sr))
            s1 = int(round((t_end - t0) * sr))
            potongan = sinyal[s0:s1]
            if len(potongan) < 100:
                return None
            if len(potongan) == n_target:
                return potongan
            idx = np.linspace(0, len(potongan) - 1, n_target, dtype=np.int64)
            return potongan[idx]
    return None


def muat_fitur_sesi(folder_sesi: Path, izinkan_fallback_kipas: bool = True) -> dict[str, np.ndarray]:
    """Ekstrak fitur statistik + FFT untuk seluruh jendela 1 detik pada sesi."""
    label_path = folder_sesi / "label.csv"
    imu_path = folder_sesi / "imu.csv"
    if not label_path.exists() or not imu_path.exists():
        raise FileNotFoundError(f"label.csv atau imu.csv tidak ditemukan di {folder_sesi}")

    df_label = pd.read_csv(label_path)
    df_imu = pd.read_csv(imu_path, low_memory=False)

    if "imu" in df_imu.columns:
        df_pompa = df_imu[df_imu["imu"].astype(str).str.strip() == "pompa"].copy()
        if df_pompa.empty:
            if izinkan_fallback_kipas:
                df_pompa = df_imu.copy()
            else:
                raise ValueError("Tidak ada baris imu == 'pompa' pada imu.csv.")
    else:
        df_pompa = df_imu.copy()

    for col in ["t_host"] + KANAL_IMU:
        df_pompa[col] = pd.to_numeric(df_pompa[col], errors="coerce")
    df_pompa = df_pompa.dropna(subset=["t_host"] + KANAL_IMU).sort_values("t_host").reset_index(drop=True)

    t_imu = df_pompa["t_host"].to_numpy(dtype=np.float64)
    val_imu = df_pompa[KANAL_IMU].to_numpy(dtype=np.float32)
    segmen_audio = _muat_segmen_audio(folder_sesi)

    n_sampel_imu = int(round(DURASI_JENDELA_DETIK * FS_IMU))
    n_sampel_aud = int(round(DURASI_JENDELA_DETIK * FS_AUDIO))

    list_x, list_y, list_blok, list_ub = [], [], [], []
    for _, baris in df_label.iterrows():
        sumbatan_str = str(baris["sumbatan"]).strip()
        if sumbatan_str not in PETA_LABEL:
            continue
        y_cls = PETA_LABEL[sumbatan_str]
        blok_id = int(baris["blok"])
        ub_id = int(baris.get("ulangan_blok", 1))

        t_awal = float(baris["t_mulai_host"]) + BUANG_AWAL_DETIK
        t_akhir = float(baris["t_selesai_host"])
        if t_akhir - t_awal < DURASI_JENDELA_DETIK:
            continue

        t_win = t_awal
        while t_win + DURASI_JENDELA_DETIK <= t_akhir + 1e-9:
            t_end = t_win + DURASI_JENDELA_DETIK
            i0 = int(np.searchsorted(t_imu, t_win, side="left"))
            i1 = int(np.searchsorted(t_imu, t_end, side="left"))
            if (i1 - i0) >= 10:
                aud_win = _potong_audio(segmen_audio, t_win, t_end, n_sampel_aud)
                if aud_win is not None:
                    t_grid_i = np.linspace(t_win, t_end, n_sampel_imu, endpoint=False)
                    imu_win = np.column_stack(
                        [np.interp(t_grid_i, t_imu[i0:i1], val_imu[i0:i1, c]) for c in range(len(KANAL_IMU))]
                    ).astype(np.float32)
                    list_x.append(_ekstrak_fitur_jendela(imu_win, aud_win))
                    list_y.append(y_cls)
                    list_blok.append(blok_id)
                    list_ub.append(ub_id)
            t_win += DURASI_JENDELA_DETIK

    if not list_x:
        raise ValueError("Tidak ada jendela 1 detik valid yang berhasil dibentuk.")

    return {
        "X": np.asarray(list_x, dtype=np.float32),
        "y": np.asarray(list_y, dtype=np.int64),
        "blok": np.asarray(list_blok, dtype=np.int64),
        "ulangan_blok": np.asarray(list_ub, dtype=np.int64),
    }


def bagi_split_protokol(d: dict[str, np.ndarray], skema_split: str = "S1", seed: int = 2026):
    """Terapkan pemisahan uji hold-out blok == 3 dan split S1 (lintas-ulangan-blok) atau S0."""
    X, y, blok, ub = d["X"], d["y"], d["blok"], d["ulangan_blok"]

    mask_test = blok == 3
    mask_dev = ~mask_test
    cek_anti_irisan_blok(blok[mask_dev], blok[mask_test])

    X_test, y_test = X[mask_test], y[mask_test]
    X_dev, y_dev, ub_dev = X[mask_dev], y[mask_dev], ub[mask_dev]

    if skema_split == "S1":
        m_tr = ub_dev == 1
        m_va = ub_dev == 2
        X_train, y_train = X_dev[m_tr], y_dev[m_tr]
        X_val, y_val = X_dev[m_va], y_dev[m_va]
    elif skema_split == "S0":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X_dev))
        n_val = max(1, int(round(0.2 * len(X_dev))))
        idx_val, idx_train = perm[:n_val], perm[n_val:]
        X_train, y_train = X_dev[idx_train], y_dev[idx_train]
        X_val, y_val = X_dev[idx_val], y_dev[idx_val]
    else:
        raise ValueError(f"Skema split tidak dikenal: {skema_split}")

    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (
        ((X_train - mean) / std).astype(np.float32),
        y_train,
        ((X_val - mean) / std).astype(np.float32),
        y_val,
        ((X_test - mean) / std).astype(np.float32),
        y_test,
    )


def main() -> None:
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as exc:
        raise SystemExit("scikit-learn belum terpasang. Pasang dengan: pip install scikit-learn") from exc

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sesi", type=Path, default=AKAR / "data" / "sesi-20261117-074827", help="Folder sesi data")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--split", choices=["S0", "S1"], default="S1")
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--final", action="store_true", help="Evaluasi juga data uji hold-out (hanya sprint terakhir)")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    out_dir = AKAR / "results" / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def catat(teks: str) -> None:
        print(teks, flush=True)
        log_lines.append(teks)

    t0 = time.time()
    catat(f"=== Pembanding Non-DL (Random Forest + Statistik & FFT) ===")
    catat(f"Waktu mulai : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    catat(f"Folder sesi : {a.sesi}")
    catat(f"Split / Seed: {a.split} / {a.seed} (n_estimators={a.n_estimators}, final={a.final})")

    d = muat_fitur_sesi(a.sesi)
    X_train, y_train, X_val, y_val, X_test, y_test = bagi_split_protokol(d, skema_split=a.split, seed=a.seed)
    catat(f"Ukuran data : train={len(X_train)}, val={len(X_val)}, test_holdout={len(X_test)}, n_fitur={X_train.shape[1]}")

    clf = RandomForestClassifier(
        n_estimators=a.n_estimators,
        random_state=a.seed,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    pred_val = clf.predict(X_val).astype(np.int64)
    metrik = {f"val_{k}": round(float(v), 6) for k, v in metrik_klasifikasi(y_val, pred_val).items()}

    np.save(out_dir / "pred_val.npy", pred_val)

    n_test = 0
    if a.final and len(y_test) > 0:
        pred_test = clf.predict(X_test).astype(np.int64)
        np.save(out_dir / "pred_test.npy", pred_test)
        metrik.update({f"test_{k}": round(float(v), 6) for k, v in metrik_klasifikasi(y_test, pred_test).items()})
        n_test = int(len(y_test))

    durasi = time.time() - t0
    manifest_path = AKAR / "data" / "MANIFEST.json"
    data_hash = json.loads(manifest_path.read_text(encoding="utf-8")).get("data_hash", "") if manifest_path.exists() else ""

    hasil = {
        "metrik": metrik,
        "seed": int(a.seed),
        "data_hash": data_hash,
        "perangkat": a.perangkat,
        "model": "random_forest_fft",
        "split": a.split,
        "n_fitur": int(X_train.shape[1]),
        "n_val": int(len(y_val)),
        "n_test": n_test,
        "durasi_detik": round(float(durasi), 2),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    catat(f"[{a.split} | seed={a.seed}] Random Forest acc={metrik['val_acc']:.4f}, F1-makro={metrik['val_macro_f1']:.4f} | durasi={durasi:.2f}s -> {metrics_path.relative_to(AKAR)}")
    if n_test > 0:
        catat(f"[FINAL TEST] acc={metrik['test_acc']:.4f}, F1-makro={metrik['test_macro_f1']:.4f} (n_test={n_test})")

    log_path = out_dir / "bukti_log.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
