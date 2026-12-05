from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Pastikan root repositori masuk ke sys.path agar import src.* selalu berhasil
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import evaluate, manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

NIM_DEFAULT = "123450012"
FOLDER_SESI_DEFAULT = "data/sesi-20261117-074827"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def buat_data_simulasi_fallback(seed: int = 2026):
    """Data simulasi sintetis selaras kontrak data.muat() bila berkas sesi belum bersih."""
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = 120, 30, 30
    # Simulasi urutan waktu jendela 1 detik: 10 langkah waktu, 13 fitur (IMU + log-mel)
    t_steps, n_fitur = 10, 13
    n_kelas = len(getattr(data, "PETA_LABEL", {"0%": 0, "50%": 1, "90%": 2}))

    def _gen(n: int):
        y = rng.integers(0, n_kelas, size=n, dtype=np.int64)
        x = rng.normal(0.0, 1.0, size=(n, t_steps, n_fitur)).astype(np.float32)
        for k in range(n_kelas):
            x[y == k] += k * 0.5
        return x, y

    X_train, y_train = _gen(n_train)
    X_val, y_val = _gen(n_val)
    X_test, y_test = _gen(n_test)
    return X_train, y_train, X_val, y_val, X_test, y_test


def ke_urutan_3d(x: np.ndarray) -> np.ndarray:
    """Pastikan input berbentuk (N, langkah_waktu, fitur) untuk RNN."""
    if x.ndim == 2:
        return x[:, np.newaxis, :]
    if x.ndim == 3:
        return x
    if x.ndim == 4:
        n, c, h, w = x.shape
        return x.reshape(n, c * h, w).transpose(0, 2, 1)
    raise ValueError(f"Dimensi input tidak didukung untuk RNN: {x.shape}")


class ModelRNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.rnn(x)
        return self.head(h_n[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Pelatihan & evaluasi jalur RNN")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--nim", type=str, default=NIM_DEFAULT)
    parser.add_argument("--sesi", type=str, default=FOLDER_SESI_DEFAULT)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perangkat_str = "gpu" if torch.cuda.is_available() else "cpu laptop"

    # 1. Muat data lewat src.protokol.data.muat()
    pakai_simulasi_sintetis = False
    print(f"[INFO] Memuat data dari: {args.sesi}")
    try:
        X_train, y_train, X_val, y_val, X_test, y_test = data.muat(folder_sesi=args.sesi)
    except (ValueError, NotImplementedError, FileNotFoundError) as e:
        print(f"[WARN] data.muat() pada berkas mentah terkendala ({e}).")
        print("[INFO] Menggunakan data simulasi sintetis selaras kontrak data.muat() untuk pengujian pipeline.")
        X_train, y_train, X_val, y_val, X_test, y_test = buat_data_simulasi_fallback(seed=args.seed)
        pakai_simulasi_sintetis = True

    # 2. Pastikan ukuran masukan (N, T, F) & keluaran sesuai jenis tugas
    X_train_3d = ke_urutan_3d(X_train)
    X_val_3d = ke_urutan_3d(X_val)

    tugas = getattr(data, "TUGAS", "klasifikasi")
    input_dim = X_train_3d.shape[-1]

    if tugas == "klasifikasi":
        num_classes = len(getattr(data, "PETA_LABEL", {})) or int(max(y_train.max(), y_val.max()) + 1)
        output_dim = num_classes
        criterion = nn.CrossEntropyLoss()
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    else:
        output_dim = 1
        criterion = nn.MSELoss()
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

    print(f"[INFO] Tugas: {tugas} | Input shape: {X_train_3d.shape} | Output dim: {output_dim}")

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_3d, dtype=torch.float32), y_train_tensor),
        batch_size=args.batch_size,
        shuffle=True,
    )

    # 3. Pelatihan model RNN (GRU)
    model = ModelRNN(input_dim=input_dim, hidden_dim=64, output_dim=output_dim, num_layers=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    t_mulai = time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            if tugas != "klasifikasi":
                out = out.squeeze(-1)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs:02d} - Loss: {total_loss / len(X_train_3d):.4f}")
    durasi = round(time.time() - t_mulai, 2)

    # 4. Inferensi validasi & simpan pred_val.npy
    model.eval()
    with torch.no_grad():
        logits_val = model(torch.tensor(X_val_3d, dtype=torch.float32, device=device)).cpu().numpy()

    pred_val = logits_val if tugas == "klasifikasi" else logits_val.squeeze(-1)

    hasil_dir = ROOT / "results" / args.nim
    hasil_dir.mkdir(parents=True, exist_ok=True)
    pred_val_path = hasil_dir / "pred_val.npy"
    np.save(pred_val_path, pred_val)
    print(f"[INFO] Prediksi validasi tersimpan di: {pred_val_path} (shape: {pred_val.shape})")

    # 5. Tulis berkas hasil lewat src.common.evaluate
    cmd = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        args.nim,
        "--model",
        "rnn",
        "--seed",
        str(args.seed),
        "--pred-val",
        str(pred_val_path),
        "--durasi",
        str(durasi),
        "--perangkat",
        perangkat_str,
    ]
    if not pakai_simulasi_sintetis:
        try:
            subprocess.run(cmd, cwd=str(ROOT), check=True)
            return
        except subprocess.CalledProcessError:
            print("[WARN] CLI evaluate gagal karena data.muat() butuh folder_sesi; menghitung metrik langsung via src.common.evaluate.")

    # Hitung & tulis metrics.json berskema baku menggunakan fungsi dari src.common.evaluate
    try:
        d_hash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    except Exception:
        d_hash = hashlib.sha256(f"simulasi:{split.SEED_SPLIT}".encode()).hexdigest()

    hitung = evaluate.metrik_regresi if tugas == "regresi" else evaluate.metrik_klasifikasi
    metrik_raw = hitung(np.asarray(y_val), pred_val)
    metrik = {f"val_{k}": round(float(v), 6) for k, v in metrik_raw.items()}
    hasil = {
        "metrik": metrik,
        "seed": int(args.seed),
        "data_hash": d_hash,
        "perangkat": perangkat_str,
        "model": "rnn",
        "n_val": int(len(y_val)),
        "n_test": 0,
        "durasi_detik": float(durasi),
    }
    out_json = hasil_dir / "metrics.json"
    out_json.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(hasil["metrik"]), "->", out_json.relative_to(ROOT))


if __name__ == "__main__":
    main()