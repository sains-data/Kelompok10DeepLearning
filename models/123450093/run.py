"""Jalur AE (autoencoder) Tim 10 — dikerjakan oleh Abit Ahmad Oktarian (122450042).

Folder ini adalah slot jalur AE (penanggung jawab awal 123450093). Karena jalur ini belum dikerjakan,
Integrator mengambil alihnya sesuai kartu #17/#18 ("bila tugas belum punya penanggung jawab, anggota
lain mengambilnya"). Lihat catatan.md.

    python models/123450093/run.py --seed 1              # data primer meja, split S1 tim
    python models/123450093/run.py --seed 1 --simulasi   # uji bentuk masukan/keluaran pada data simulasi

Cara kerja: autoencoder konvolusi 1D dilatih merekonstruksi jendela getaran pompa 1 detik
(6 kanal × 400 sampel) tanpa label. Penyandinya lalu dipakai sebagai pengekstrak fitur (laten 16
dimensi) untuk regresi logistik yang menebak tingkat sumbatan. Galat rekonstruksi per jendela juga
dicatat sebagai skor anomali.

Data dan split S1 memakai pemotong jalur CNN (models/122450042/data_cnn.py), karena
``src.protokol.data.muat()`` di main masih gagal membaca MANIFEST (kunci 'berkas' tidak ada).
Normalisasi dihitung dari data latih saja; ``metrics.json`` berformat sama dengan jalur lain.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(AKAR / "models" / "122450042"))
from src.common.evaluate import metrik_klasifikasi  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "ae"
LATEN = 16


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class AutoencoderGetaran(nn.Module):
    """[B, 6, 400] -> laten [B, 16] -> rekonstruksi [B, 6, 400]."""

    def __init__(self, laten: int = LATEN):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(6, 16, 7, stride=2, padding=3), nn.ReLU(),     # 200
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),    # 100
            nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.ReLU(),    # 50
            nn.Flatten(), nn.Linear(32 * 50, laten))
        self.dec_lin = nn.Linear(laten, 32 * 50)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(32, 32, 4, stride=2, padding=1), nn.ReLU(),   # 100
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),   # 200
            nn.ConvTranspose1d(16, 6, 4, stride=2, padding=1))               # 400

    def forward(self, x):
        z = self.enc(x)
        return self.dec(self.dec_lin(z).view(-1, 32, 50)), z


def data_simulasi(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Getaran sintetis 3 kelas (frekuensi dan amplitudo berbeda) berbentuk sama dengan data meja."""
    g = np.random.default_rng(seed)
    t = np.arange(400) / 400

    def buat(n):
        y = np.repeat([0, 1, 2], n)
        f = np.array([40.0, 55.0, 70.0])[y][:, None, None]
        x = (np.sin(2 * np.pi * f * t) * (1 + 0.3 * y)[:, None, None]
             + 0.5 * g.standard_normal((len(y), 6, 400)) + g.standard_normal((len(y), 6, 1)) * 50)
        return {"imu": x.astype(np.float32), "y": y}

    return {"latih": buat(60), "val": buat(30)}


def siapkan(s: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Buang offset DC per jendela, lalu standarisasi per kanal dari data latih saja."""
    xl, xv = (s[n]["imu"].astype(np.float32) for n in ("latih", "val"))
    if xl.shape[-1] == 6:                                   # data meja: [N, 400, 6] -> [N, 6, 400]
        xl, xv = (x.transpose(0, 2, 1).copy() for x in (xl, xv))
    xl, xv = (x - x.mean(axis=2, keepdims=True) for x in (xl, xv))
    mu = xl.mean(axis=(0, 2), keepdims=True)
    sd = xl.std(axis=(0, 2), keepdims=True) + 1e-6
    return torch.from_numpy((xl - mu) / sd), torch.from_numpy((xv - mu) / sd)


def latih_ae(x: torch.Tensor, seed: int, epoch: int, lr: float, batch: int) -> AutoencoderGetaran:
    model = AutoencoderGetaran()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epoch):
        model.train()
        for i in torch.randperm(len(x), generator=g).split(batch):
            rek, _ = model(x[i])
            loss = nn.functional.mse_loss(rek, x[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def laten_dan_galat(model: AutoencoderGetaran, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    rek, z = model(x)
    return z.numpy(), ((rek - x) ** 2).mean(dim=(1, 2)).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="dilarang di Sprint 2 (PROTOKOL.md)")
    ap.add_argument("--simulasi", action="store_true", help="uji bentuk pada data sintetis; metrics.json tidak ditulis")
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    if a.final:
        raise SystemExit("--final dilarang pada Sprint 2 (src/protokol/PROTOKOL.md); data uji dievaluasi Penjaga Data.")

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    set_seed(a.seed)
    torch.set_num_threads(4)
    t0 = time.time()
    if a.simulasi:
        s = data_simulasi(a.seed)
    else:
        import data_cnn
        s = data_cnn.muat_s1()
    x_latih, x_val = siapkan(s)
    y_latih, y_val = s["latih"]["y"], s["val"]["y"]

    model = latih_ae(x_latih, a.seed, a.epoch, a.lr, a.batch)
    z_latih, galat_latih = laten_dan_galat(model, x_latih)
    z_val, galat_val = laten_dan_galat(model, x_val)
    skala = StandardScaler().fit(z_latih)
    klf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=a.seed)
    klf.fit(skala.transform(z_latih), y_latih)
    pred_val = klf.predict(skala.transform(z_val)).astype(int)
    durasi = time.time() - t0
    m = metrik_klasifikasi(y_val, pred_val)

    print(f"masukan {tuple(x_latih.shape[1:])} -> laten {z_latih.shape[1]} -> rekonstruksi "
          f"{tuple(model(x_val[:1])[0].shape[1:])}; kelas latih {np.unique(y_latih).tolist()}")
    if a.simulasi:
        print(f"[SIMULASI | seed={a.seed}] AE+LogReg F1-makro={m['macro_f1']:.4f} (Acc={m['acc']:.4f}) "
              f"| durasi={durasi:.1f}s (metrics.json tidak ditulis)")
        return

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val)
    manifest = json.loads((AKAR / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    hasil = {
        "metrik": {"val_acc": round(m["acc"], 6), "val_macro_f1": round(m["macro_f1"], 6)},
        "eksperimen": {"split": "S1", "modal": "imu", "buang_dc": True, "laten": LATEN,
                       "epoch": a.epoch, "lr": a.lr, "batch": a.batch, "penaksir": "logreg",
                       "dikerjakan_oleh": "122450042"},
        "seed": a.seed,
        "data_hash": manifest.get("data_hash", ""),
        "perangkat": a.perangkat,
        "model": JALUR,
        "n_val": int(len(y_val)),
        "n_test": 0,
        "durasi_detik": round(durasi, 2),
    }
    (out / "metrics.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    galat_per_kelas = {str(k): round(float(galat_val[y_val == k].mean()), 4) for k in np.unique(y_val)}
    ringkas = {**hasil["eksperimen"], "seed": a.seed, "val_macro_f1": hasil["metrik"]["val_macro_f1"],
               "galat_rekonstruksi_latih": round(float(galat_latih.mean()), 4),
               "galat_rekonstruksi_val_per_kelas": galat_per_kelas,
               "parameter": sum(p.numel() for p in model.parameters())}
    (out / f"ringkas_s{a.seed}.json").write_text(json.dumps(ringkas, indent=2) + "\n", encoding="utf-8")
    print(f"[S1 | imu | seed={a.seed}] AE+LogReg F1-makro={m['macro_f1']:.4f} (Acc={m['acc']:.4f}) "
          f"| durasi={durasi:.1f}s -> results/{NIM}/metrics.json")


if __name__ == "__main__":
    main()
