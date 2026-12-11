"""Jalur CNN (122450042): getaran pompa (CNN-1D) + log-mel suara (CNN-2D), digabung.

    python models/122450042/run.py --seed 1                   # bawaan: getaran (IMU) saja
    python models/122450042/run.py --seed 1 --modal gabung    # ablation: getaran + suara
    python models/122450042/run.py --seed 1 --modal audio     # ablation: suara saja
    python models/122450042/run.py --seed 1 --dengan-dc       # ablation: offset DC tidak dibuang

Data dan split S1 tim lewat ``data_cnn.py`` (blok 3 ditahan sebagai uji, latih ulangan_blok 1,
validasi ulangan_blok 2). Normalisasi dihitung dari data latih saja. ``metrics.json`` memakai
``metrik_klasifikasi`` penilai dosen dan ``data_hash`` dari data/MANIFEST.json, sama seperti
jalur anggota lain. Skrip juga menulis ``results/122450042/ringkas_<modal>_s<seed>.json``
berisi latensi CPU dan ukuran ONNX.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.common.evaluate import metrik_klasifikasi  # noqa: E402
import data_cnn as data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def log_mel(audio: np.ndarray) -> np.ndarray:
    import torchaudio

    mel = torchaudio.transforms.MelSpectrogram(sample_rate=data.FS_AUDIO, n_fft=512, hop_length=256, n_mels=64)
    with torch.no_grad():
        return torch.log(mel(torch.from_numpy(audio)) + 1e-6).numpy()[:, None]   # [N, 1, 64, 63]


class CabangIMU(nn.Module):
    def __init__(self):
        super().__init__()
        blok = lambda i, o, k, p: [nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(p)]
        self.net = nn.Sequential(*blok(6, 16, 7, 4), *blok(16, 32, 5, 4), *blok(32, 64, 3, 1),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten())

    def forward(self, x):                      # x: [B, 6, 400]
        return self.net(x)


class CabangAudio(nn.Module):
    def __init__(self):
        super().__init__()
        blok = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        self.net = nn.Sequential(*blok(1, 16), *blok(16, 32), *blok(32, 64),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):                      # x: [B, 1, 64, 63]
        return self.net(x)


class CNNPompa(nn.Module):
    def __init__(self, modal: str, n_kelas: int = 3, dropout: float = 0.3):
        super().__init__()
        self.modal = modal
        self.imu = CabangIMU() if modal in ("imu", "gabung") else None
        self.audio = CabangAudio() if modal in ("audio", "gabung") else None
        dim = 64 * ((self.imu is not None) + (self.audio is not None))
        self.kepala = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_kelas))

    def forward(self, imu, mel):
        z = []
        if self.imu is not None:
            z.append(self.imu(imu))
        if self.audio is not None:
            z.append(self.audio(mel))
        return self.kepala(torch.cat(z, 1))


def siapkan(s: dict, buang_dc: bool = True) -> dict[str, tuple[torch.Tensor, torch.Tensor, np.ndarray]]:
    """Tensor (imu [N,6,400], mel [N,1,64,63], y) per split; normalisasi dari latih saja.

    ``buang_dc``: kurangi rerata tiap jendela per kanal. Offset gravitasi/posisi tempel sensor
    berubah antar-blok dan berimpit dengan kelas, jadi tanpa ini model menghafal blok.
    """
    imu_mentah = [s[k]["imu"] for k in ("latih", "val", "uji")]
    if buang_dc:
        imu_mentah = [x - x.mean(1, keepdims=True) for x in imu_mentah]
    imu = data.normalisasi(*imu_mentah, sumbu=(0, 1))
    mel_mentah = [log_mel(s[k]["audio"]) for k in ("latih", "val", "uji")]
    if buang_dc:   # samakan penguatan: kurangi rerata log-mel tiap jendela
        mel_mentah = [m - m.mean((1, 2, 3), keepdims=True) for m in mel_mentah]
    mel = data.normalisasi(*mel_mentah, sumbu=(0, 2, 3))
    return {k: (torch.from_numpy(np.ascontiguousarray(i.transpose(0, 2, 1), dtype=np.float32)),
                torch.from_numpy(m.astype(np.float32)), s[k]["y"])
            for k, i, m in zip(("latih", "val", "uji"), imu, mel)}


def latih(model, imu, mel, y, seed, epoch, lr, batch, wd=1e-4):
    g = torch.Generator().manual_seed(seed)
    yt = torch.from_numpy(y).long()
    bobot = torch.tensor(len(y) / (3 * np.bincount(y, minlength=3).clip(1)), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch)
    loss_fn = nn.CrossEntropyLoss(weight=bobot)
    for _ in range(epoch):
        model.train()
        for i in torch.randperm(len(y), generator=g).split(batch):
            opt.zero_grad()
            loss_fn(model(imu[i], mel[i]), yt[i]).backward()
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def prediksi(model, imu, mel, kelas_latih: np.ndarray | None = None) -> np.ndarray:
    """Argmax logit; bila ``kelas_latih`` diberikan, hanya kelas yang muncul di data latih yang boleh
    dipilih (pada S1 kelas 90 % seluruhnya ada di blok uji, jadi kepalanya tidak pernah dilatih)."""
    model.eval()
    logit = model(imu, mel)
    if kelas_latih is not None:
        topeng = torch.full((logit.shape[1],), float("-inf"))
        topeng[torch.as_tensor(kelas_latih)] = 0.0
        logit = logit + topeng
    return logit.argmax(1).numpy()


def matriks_kebingungan(y: np.ndarray, p: np.ndarray, k: int = 3) -> list[list[int]]:
    """Baris = label benar (0 %, 50 %, 90 %), kolom = prediksi."""
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (y, p), 1)
    return m.tolist()


def ukur_ekspor(model, imu, mel, out: Path) -> dict:
    model.eval()
    contoh = (imu[:1], mel[:1])
    with torch.no_grad():
        for _ in range(10):
            model(*contoh)
        t0 = time.perf_counter()
        for _ in range(100):
            model(*contoh)
    hasil = {"latensi_ms_cpu_b1": round((time.perf_counter() - t0) * 10, 3),
             "parameter": int(sum(p.numel() for p in model.parameters()))}
    try:
        f = out / f"cnn_{model.modal}.onnx"
        torch.onnx.export(model, contoh, str(f), input_names=["imu", "mel"], output_names=["logit"], opset_version=17)
        hasil["onnx_kb"] = round(f.stat().st_size / 1024, 1)
    except Exception as e:                                   # paket onnx belum terpasang, dsb.
        hasil["onnx_kb"] = None
        hasil["onnx_galat"] = f"{type(e).__name__}: {e}"[:200]
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="dilarang di Sprint 2 (PROTOKOL.md)")
    ap.add_argument("--modal", choices=["gabung", "imu", "audio"], default="imu")
    ap.add_argument("--epoch", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1e-4, help="weight decay AdamW")
    ap.add_argument("--dengan-dc", action="store_true", help="ablation: jangan buang rerata jendela IMU")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    if a.final:
        raise SystemExit("--final dilarang pada Sprint 2 (src/protokol/PROTOKOL.md); data uji dievaluasi Penjaga Data.")

    set_seed(a.seed)
    torch.set_num_threads(4)
    t0 = time.time()
    d = siapkan(data.muat_s1(), buang_dc=not a.dengan_dc)
    model = latih(CNNPompa(a.modal, dropout=a.dropout), *d["latih"], a.seed, a.epoch, a.lr, a.batch, a.wd)
    y_val = d["val"][2]
    pred_val = prediksi(model, *d["val"][:2], kelas_latih=np.unique(d["latih"][2]))
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val)
    m = metrik_klasifikasi(y_val, pred_val)
    manifest = json.loads((AKAR / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    hasil = {
        "metrik": {"val_acc": round(m["acc"], 6), "val_macro_f1": round(m["macro_f1"], 6)},
        "eksperimen": {"split": "S1", "modal": a.modal, "buang_dc": not a.dengan_dc,
                       "epoch": a.epoch, "lr": a.lr, "batch": a.batch, "dropout": a.dropout, "wd": a.wd},
        "seed": a.seed,
        "data_hash": manifest.get("data_hash", ""),
        "perangkat": a.perangkat,
        "model": JALUR,
        "n_val": int(len(y_val)),
        "n_test": 0,
        "durasi_detik": round(durasi, 2),
    }
    (out / "metrics.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ringkas = {**hasil["eksperimen"], "seed": a.seed, "val_macro_f1": hasil["metrik"]["val_macro_f1"],
               "durasi_detik": hasil["durasi_detik"], "matriks_kebingungan_val": matriks_kebingungan(y_val, pred_val),
               **ukur_ekspor(model, *d["val"][:2], out)}
    (out / f"ringkas_{a.modal}_s{a.seed}.json").write_text(json.dumps(ringkas, indent=2) + "\n", encoding="utf-8")
    print(f"[S1 | {a.modal} | seed={a.seed}] CNN F1-makro={m['macro_f1']:.4f} (Acc={m['acc']:.4f}) "
          f"| durasi={durasi:.1f}s -> results/{NIM}/metrics.json")


if __name__ == "__main__":
    main()
