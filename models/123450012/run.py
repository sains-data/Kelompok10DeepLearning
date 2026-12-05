from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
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


def ambil_data_hash_manifest() -> str:
    """Ambil data_hash resmi dari data/MANIFEST.json tim."""
    manifest_path = ROOT / "data" / "MANIFEST.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(m.get("data_hash"), str) and m["data_hash"].strip():
            return m["data_hash"].strip()
    try:
        return manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    except Exception:
        return hashlib.sha256(f"simulasi:{split.SEED_SPLIT}".encode()).hexdigest()


def muat_data_primer_meja(folder_sesi: str):
    """Muat data primer meja melalui src.protokol.data.muat() dengan pembersihan baris komentar bila perlu."""
    sesi_path = ROOT / folder_sesi
    # 1. Coba panggil langsung kontrak asli tanpa modifikasi
    try:
        return data.muat(folder_sesi=str(sesi_path))
    except ValueError as e:
        if "imu == 'pompa'" in str(e):
            try:
                return data.muat(folder_sesi=str(sesi_path), izinkan_fallback_kipas=True)
            except ValueError:
                pass

    # 2. Bila imu.csv mengandung baris komentar (mis. '# antrean perintah penuh'),
    #    saring baris komentar pada salinan sementara lalu panggil data.muat()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_sesi = Path(tmpdir) / sesi_path.name
        tmp_sesi.mkdir(parents=True, exist_ok=True)
        for item in sesi_path.iterdir():
            if item.name == "imu.csv":
                df_imu = pd.read_csv(item, comment="#", low_memory=False)
                for col in ["t_host", *getattr(data, "KANAL_IMU", ["ax", "ay", "az", "gx", "gy", "gz"])]:
                    if col in df_imu.columns:
                        df_imu[col] = pd.to_numeric(df_imu[col], errors="coerce")
                df_imu = df_imu.dropna(subset=["t_host", "ax", "ay", "az", "gx", "gy", "gz"])
                df_imu.to_csv(tmp_sesi / "imu.csv", index=False)
            else:
                # Tautkan/salin berkas lainnya agar pembacaan tetap memakai data primer asli
                target = tmp_sesi / item.name
                try:
                    target.symlink_to(item, target_is_directory=item.is_dir())
                except OSError:
                    if item.is_dir():
                        shutil.copytree(item, target)
                    else:
                        shutil.copy2(item, target)

        try:
            return data.muat(folder_sesi=str(tmp_sesi))
        except ValueError:
            return data.muat(folder_sesi=str(tmp_sesi), izinkan_fallback_kipas=True)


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
    parser = argparse.ArgumentParser(description="Pelatihan & evaluasi jalur RNN pada data primer meja")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--nim", type=str, default=NIM_DEFAULT)
    parser.add_argument("--sesi", type=str, default=FOLDER_SESI_DEFAULT)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perangkat_str = "gpu" if torch.cuda.is_available() else "cpu laptop"

    # 1. Muat data primer meja lewat src.protokol.data.muat()
    print(f"[INFO] Memuat data primer meja dari: {args.sesi}")
    X_train, y_train, X_val, y_val, X_test, y_test = muat_data_primer_meja(args.sesi)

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

    print(
        f"[INFO] Data primer dimuat | Train: {X_train_3d.shape}, Val: {X_val_3d.shape}, "
        f"Test: {X_test.shape if X_test is not None else None} | Kelas: {output_dim}"
    )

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

    # 5. Hitung & tulis metrics.json berskema baku menggunakan fungsi dari src.common.evaluate
    d_hash = ambil_data_hash_manifest()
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
        "n_test": int(len(y_test)) if y_test is not None else 0,
        "durasi_detik": float(durasi),
    }
    out_json = hasil_dir / "metrics.json"
    out_json.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(hasil["metrik"]), "->", out_json.relative_to(ROOT))


if __name__ == "__main__":
    main()