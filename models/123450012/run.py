"""Jalur RNN (BiGRU) - Sprint 2 Tim 10 (NIM 123450012).

Mendukung eksperimen ablation sesuai DoD A Sprint 2:
    python models/123450012/run.py --seed 42 --split S0 --modalitas X0
    python models/123450012/run.py --seed 42 --split S1 --modalitas X0
    python models/123450012/run.py --seed 42 --split S1 --modalitas X1
    python models/123450012/run.py --seed 42 --split S1 --modalitas X2
    python models/123450012/run.py --seed 42 --split S1 --modalitas X0 --daya D1
    python models/123450012/run.py --seed 1 --split S1 --modalitas X0  # seed 1, 2, 3 untuk final config
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[2]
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

NIM = Path(__file__).resolve().parent.name
JALUR = "rnn"
N_LANGKAH = 20          # 20 langkah x 50 ms = 1.0 detik per jendela
N_MEL = 16              # 16 pita frekuensi log-mel untuk cabang audio
FOLDER_SESI = AKAR / "data" / "sesi-20261117-074827"
CACHE_DIR = AKAR / "models" / NIM / ".cache_fitur"


def _buat_filterbank_mel(sr: int = FS_AUDIO, n_fft: int = 512, n_mel: int = N_MEL) -> np.ndarray:
    """Bangun matriks filterbank Mel segitiga tanpa ketergantungan librosa."""
    f_min, f_max = 50.0, sr / 2.0
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mels = np.linspace(mel_min, mel_max, n_mel + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)

    fb = np.zeros((n_mel, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mel + 1):
        f_kiri, f_tengah, f_kanan = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_kiri, f_tengah):
            if f_tengah > f_kiri:
                fb[m - 1, k] = (k - f_kiri) / (f_tengah - f_kiri)
        for k in range(f_tengah, f_kanan):
            if f_kanan > f_tengah:
                fb[m - 1, k] = (f_kanan - k) / (f_kanan - f_tengah)
    return fb


def _muat_segmen_audio_cepat(folder_sesi: Path) -> list[tuple[float, float, int, np.ndarray]]:
    """Muat daftar segmen WAV tanpa menggabungkan array puluhan juta sampel."""
    df_idx = pd.read_csv(folder_sesi / "audio_index.csv").sort_values("t_mulai_host").reset_index(drop=True)
    segmen = []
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
    return segmen


def _potong_audio_jendela(
    segmen: list[tuple[float, float, int, np.ndarray]],
    t_win: float,
    t_end: float,
    n_target: int,
) -> np.ndarray | None:
    """Ambil potongan audio [t_win, t_end] langsung lewat indeks integer (sangat cepat)."""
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


def muat_dataset_sekuensial(folder_sesi: Path = FOLDER_SESI) -> dict[str, np.ndarray]:
    """Ekstrak fitur sekuensial [N, 20, 22] (6 IMU + 16 Log-Mel) dengan caching lokal."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "fitur_seq_v1.npz"
    if cache_file.exists():
        d = np.load(cache_file, allow_pickle=True)
        return {k: d[k] for k in d.files}

    print("[INFO] Mengekstrak fitur sekuensial cepat...", flush=True)
    df_label = pd.read_csv(folder_sesi / "label.csv")
    df_imu = pd.read_csv(folder_sesi / "imu.csv", low_memory=False)

    # Catatan diagnostik: pada sesi ini kolom 'imu' hanya berisi 'k' (tidak ada 'pompa')
    if "imu" in df_imu.columns:
        df_pompa = df_imu[df_imu["imu"].astype(str).str.strip() == "pompa"].copy()
        if df_pompa.empty:
            df_pompa = df_imu.copy()
    else:
        df_pompa = df_imu.copy()

    # Bersihkan baris kotor '# antrean perintah penuh' dan nilai NaN
    for col in ["t_host"] + KANAL_IMU:
        df_pompa[col] = pd.to_numeric(df_pompa[col], errors="coerce")
    df_pompa = df_pompa.dropna(subset=["t_host"] + KANAL_IMU).sort_values("t_host").reset_index(drop=True)

    t_imu = df_pompa["t_host"].to_numpy(dtype=np.float64)
    val_imu = df_pompa[KANAL_IMU].to_numpy(dtype=np.float32)

    segmen_audio = _muat_segmen_audio_cepat(folder_sesi)
    fb_mel = _buat_filterbank_mel(sr=FS_AUDIO, n_fft=512, n_mel=N_MEL)

    n_sampel_imu = int(round(DURASI_JENDELA_DETIK * FS_IMU))       # 400
    n_sampel_aud = int(round(DURASI_JENDELA_DETIK * FS_AUDIO))     # 16000
    step_imu = n_sampel_imu // N_LANGKAH                           # 20 sampel/langkah
    step_aud = n_sampel_aud // N_LANGKAH                           # 800 sampel/langkah
    hann = np.hanning(step_aud).astype(np.float32)

    list_x, list_y, list_blok, list_ub, list_daya = [], [], [], [], []

    for _, baris in df_label.iterrows():
        sumbatan_str = str(baris["sumbatan"]).strip()
        if sumbatan_str not in PETA_LABEL:
            continue
        y_cls = PETA_LABEL[sumbatan_str]
        daya_val = int(baris.get("pompa", 0))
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
                aud_win = _potong_audio_jendela(segmen_audio, t_win, t_end, n_sampel_aud)
                if aud_win is not None:
                    t_grid_i = np.linspace(t_win, t_end, n_sampel_imu, endpoint=False)
                    imu_win = np.column_stack(
                        [np.interp(t_grid_i, t_imu[i0:i1], val_imu[i0:i1, c]) for c in range(6)]
                    ).astype(np.float32)

                    # Bentuk [20 langkah, 6 kanal IMU]
                    imu_seq = imu_win.reshape(N_LANGKAH, step_imu, 6).mean(axis=1)

                    # Bentuk [20 langkah, 16 pita Log-Mel]
                    aud_frames = aud_win.reshape(N_LANGKAH, step_aud) * hann[None, :]
                    spec_pow = np.abs(np.fft.rfft(aud_frames, n=512, axis=1)) ** 2
                    log_mel = np.log1p(spec_pow @ fb_mel.T).astype(np.float32)

                    fitur_seq = np.concatenate([imu_seq, log_mel], axis=1)  # [20, 22]
                    list_x.append(fitur_seq)
                    list_y.append(y_cls)
                    list_blok.append(blok_id)
                    list_ub.append(ub_id)
                    list_daya.append(daya_val)

            t_win += DURASI_JENDELA_DETIK

    data_dict = {
        "X": np.asarray(list_x, dtype=np.float32),
        "y": np.asarray(list_y, dtype=np.int64),
        "blok": np.asarray(list_blok, dtype=np.int64),
        "ulangan_blok": np.asarray(list_ub, dtype=np.int64),
        "daya": np.asarray(list_daya, dtype=np.int64),
    }
    np.savez_compressed(cache_file, **data_dict)
    print(f"[INFO] Ekstraksi selesai: {len(list_x)} jendela tersimpan ke cache.", flush=True)
    return data_dict


def siapkan_split_dan_modalitas(
    skema_split: str,
    modalitas: str,
    filter_daya: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Terapkan filter daya (D0/D1), split S0 (dalam-blok) vs S1 (lintas-blok), dan modalitas X0/X1/X2."""
    d = muat_dataset_sekuensial()
    X, y, blok, ub, daya = d["X"].copy(), d["y"], d["blok"], d["ulangan_blok"], d["daya"]

    # Filter daya: D1 hanya ambil pompa == 255
    if filter_daya == "D1":
        m_daya = daya == 255
        X, y, blok, ub = X[m_daya], y[m_daya], blok[m_daya], ub[m_daya]

    # Tahan blok == 3 sebagai hold-out uji (tidak disentuh selama Sprint 2)
    mask_test = blok == 3
    mask_dev = ~mask_test
    cek_anti_irisan_blok(blok[mask_dev], blok[mask_test])

    X_test, y_test = X[mask_test], y[mask_test]
    X_dev, y_dev, blok_dev, ub_dev = X[mask_dev], y[mask_dev], blok[mask_dev], ub[mask_dev]

    if skema_split == "S0":
        # S0: Validasi dalam-blok (ulangan dan blok yang sama tercampur di train & val)
        rng = np.random.default_rng(2026)
        perm = rng.permutation(len(X_dev))
        n_val = max(1, int(round(0.2 * len(X_dev))))
        idx_val, idx_train = perm[:n_val], perm[n_val:]
        X_train, y_train = X_dev[idx_train], y_dev[idx_train]
        X_val, y_val = X_dev[idx_val], y_dev[idx_val]
    elif skema_split == "S1":
        # S1: Validasi lintas-ulangan-blok (latih ulangan_blok==1 -> val ulangan_blok==2)
        m_tr = ub_dev == 1
        m_va = ub_dev == 2
        X_train, y_train = X_dev[m_tr], y_dev[m_tr]
        X_val, y_val = X_dev[m_va], y_dev[m_va]
    else:
        raise ValueError(f"Skema split tidak dikenal: {skema_split}")

    # Normalisasi Z-score HANYA dari data latih
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # Ablation modalitas: X0 (keduanya), X1 (getaran 6 kanal saja), X2 (suara log-mel saja)
    if modalitas == "X1":
        X_train[:, :, 6:] = 0.0
        X_val[:, :, 6:] = 0.0
        X_test[:, :, 6:] = 0.0
    elif modalitas == "X2":
        X_train[:, :, :6] = 0.0
        X_val[:, :, :6] = 0.0
        X_test[:, :, :6] = 0.0
    elif modalitas != "X0":
        raise ValueError(f"Modalitas tidak dikenal: {modalitas}")

    return X_train, y_train, X_val, y_val, X_test, y_test


class PompaBiGRU(nn.Module):
    """Arsitektur RNN (Bidirectional GRU + LayerNorm + Dropout) untuk klasifikasi sumbatan."""

    def __init__(self, input_dim: int = 22, hidden_dim: int = 48, num_classes: int = 3, dropout: float = 0.35):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        out, _ = self.gru(h)
        # Gabungkan mean pooling dan max pooling sepanjang langkah waktu
        pooled = 0.5 * (out.mean(dim=1) + out.max(dim=1).values)
        return self.head(pooled)


def evaluasi_nondl_pembanding(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> float:
    """Pembanding Non-DL (1-NN jarak Euclidean) untuk Ablation 1."""
    tr_flat = X_train.reshape(len(X_train), -1)
    va_flat = X_val.reshape(len(X_val), -1)
    dists = np.linalg.norm(va_flat[:, None, :] - tr_flat[None, :, :], axis=2)
    nn_idx = np.argmin(dists, axis=1)
    pred = y_train[nn_idx]
    return metrik_klasifikasi(y_val, pred)["macro_f1"]


def latih_dan_prediksi(
    seed: int,
    final: bool,
    skema_split: str,
    modalitas: str,
    filter_daya: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, y_train, X_val, y_val, X_test, _ = siapkan_split_dan_modalitas(skema_split, modalitas, filter_daya)
    f1_nondl = evaluasi_nondl_pembanding(X_train, y_train, X_val, y_val)

    ds_tr = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    loader_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)

    model = PompaBiGRU(input_dim=X_train.shape[-1], hidden_dim=48, num_classes=3, dropout=0.35)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    epochs = 35
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_f1 = -1.0
    best_pred_val = None
    best_state = None

    x_va_t = torch.tensor(X_val, dtype=torch.float32)

    for _ in range(epochs):
        model.train()
        for bx, by in loader_tr:
            opt.zero_grad()
            logits = model(bx)
            loss = nn.functional.cross_entropy(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            p_val = model(x_va_t).argmax(dim=1).numpy()
        f1_now = metrik_klasifikasi(y_val, p_val)["macro_f1"]
        if f1_now >= best_f1:
            best_f1 = f1_now
            best_pred_val = p_val.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    pred_test = None
    if final and best_state is not None:
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred_test = model(torch.tensor(X_test, dtype=torch.float32)).argmax(dim=1).numpy()

    return y_val, best_pred_val, pred_test, f1_nondl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="JANGAN dijalankan di Sprint 2")
    ap.add_argument("--split", choices=["S0", "S1"], default="S1", help="S0=dalam-blok, S1=lintas-blok")
    ap.add_argument("--modalitas", choices=["X0", "X1", "X2"], default="X0", help="X0=semua, X1=getaran, X2=suara")
    ap.add_argument("--daya", choices=["D0", "D1"], default="D0", help="D0=semua daya, D1=hanya daya 255")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    if a.final:
        raise SystemExit("DILARANG menjalankan --final pada Sprint 2! Jalankan tanpa flag --final.")

    t0 = time.time()
    y_val, pred_val, _, f1_nondl = latih_dan_prediksi(a.seed, a.final, a.split, a.modalitas, a.daya)
    durasi = time.time() - t0

    metrik_rnn = metrik_klasifikasi(y_val, pred_val)
    manifest_tim = json.loads((AKAR / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    data_hash = manifest_tim.get("data_hash", "")

    out_dir = AKAR / "results" / NIM
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "pred_val.npy", pred_val)

    hasil = {
        "metrik": {
            "val_acc": round(float(metrik_rnn["acc"]), 6),
            "val_macro_f1": round(float(metrik_rnn["macro_f1"]), 6),
        },
        "eksperimen": {
            "split": a.split,
            "modalitas": a.modalitas,
            "daya": a.daya,
            "val_macro_f1_nondl_1nn": round(float(f1_nondl), 6),
        },
        "seed": int(a.seed),
        "data_hash": data_hash,
        "perangkat": a.perangkat,
        "model": JALUR,
        "n_val": int(len(y_val)),
        "n_test": 0,
        "durasi_detik": round(float(durasi), 2),
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{a.split} | {a.modalitas} | {a.daya} | seed={a.seed}] "
        f"RNN F1-makro={hasil['metrik']['val_macro_f1']:.4f} (Acc={hasil['metrik']['val_acc']:.4f}) | "
        f"Non-DL 1-NN F1-makro={f1_nondl:.4f} | durasi={durasi:.1f}s -> {metrics_path.relative_to(AKAR)}"
    )


if __name__ == "__main__":
    main()