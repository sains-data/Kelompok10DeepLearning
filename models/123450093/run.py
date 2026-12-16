"""Jalur Autoencoder (123450093): representasi laten + galat rekonstruksi untuk diagnosis sumbatan pompa.

Mendukung konfigurasi standar (konfigurasi akhir S1) maupun eksperimen ablation/tuning:
    python models/123450093/run.py --seed 1
    python models/123450093/run.py --seed 1 --split S0 --modal gabung
    python models/123450093/run.py --seed 1 --modal imu
    python models/123450093/run.py --seed 1 --modal audio
    python models/123450093/run.py --seed 1 --daya D1

Prinsip evaluasi mengikuti ``src/protokol/PROTOKOL.md`` (split S1 lintas-ulangan-blok,
``blok == 3`` ditahan sebagai uji dan tidak disentuh pada Sprint 2).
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
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_ae  # noqa: E402
from src.common.evaluate import metrik_klasifikasi  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "ae"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CabangAEIMU(nn.Module):
    """Denoising Conv1D Autoencoder untuk jendela getaran IMU [B, 6, 400]."""

    def __init__(self, latent_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(6, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(48 * 4, latent_dim),
        )
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim, 48 * 25),
            nn.ReLU(),
        )
        self.dec_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv1d(48, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv1d(32, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode="nearest"),
            nn.Conv1d(16, 6, kernel_size=5, padding=2),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(z.size(0), 48, 25)
        return self.dec_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return z, x_hat


class CabangAEAudio(nn.Module):
    """Denoising Conv1D Autoencoder untuk spektrogram Log-Mel [B, 32, 32]."""

    def __init__(self, latent_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(data_ae.N_MELS, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(48 * 4, latent_dim),
        )
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim, 48 * 8),
            nn.ReLU(),
        )
        self.dec_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv1d(48, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv1d(32, data_ae.N_MELS, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(z.size(0), 48, 8)
        return self.dec_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return z, x_hat


class ModelKlasifikasiAE(nn.Module):
    """Pembungkus inferensi end-to-end: encoder AE + fitur galat rekonstruksi -> logit 3 kelas."""

    def __init__(
        self,
        modal: str,
        latent_dim: int = 24,
        dropout: float = 0.25,
        pakai_error_rek: bool = True,
        hidden_cls: int = 32,
        n_kelas: int = 3,
    ):
        super().__init__()
        self.modal = modal
        self.pakai_error_rek = pakai_error_rek
        if modal == "gabung":
            dim_cabang = max(4, latent_dim // 2)
            self.ae_imu = CabangAEIMU(latent_dim=dim_cabang, dropout=dropout)
            self.ae_audio = CabangAEAudio(latent_dim=dim_cabang, dropout=dropout)
            n_cabang = 2
            total_latent = dim_cabang * 2
        elif modal == "imu":
            self.ae_imu = CabangAEIMU(latent_dim=latent_dim, dropout=dropout)
            self.ae_audio = None
            n_cabang = 1
            total_latent = latent_dim
        elif modal == "audio":
            self.ae_imu = None
            self.ae_audio = CabangAEAudio(latent_dim=latent_dim, dropout=dropout)
            n_cabang = 1
            total_latent = latent_dim
        else:
            raise ValueError(f"Modal tidak dikenal: {modal}")

        feat_dim = total_latent + (n_cabang if pakai_error_rek else 0)
        self.kepala = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden_cls),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_cls, n_kelas),
        )

    def ekstrak_fitur(self, imu: torch.Tensor, mel: torch.Tensor) -> torch.Tensor:
        bagian: list[torch.Tensor] = []
        if self.ae_imu is not None:
            z_i, hat_i = self.ae_imu(imu)
            bagian.append(z_i)
            if self.pakai_error_rek:
                err_i = torch.log1p(((hat_i - imu) ** 2).mean(dim=(1, 2), keepdim=False)).unsqueeze(1)
                bagian.append(err_i)
        if self.ae_audio is not None:
            z_a, hat_a = self.ae_audio(mel)
            bagian.append(z_a)
            if self.pakai_error_rek:
                err_a = torch.log1p(((hat_a - mel) ** 2).mean(dim=(1, 2), keepdim=False)).unsqueeze(1)
                bagian.append(err_a)
        return torch.cat(bagian, dim=1)

    def forward(self, imu: torch.Tensor, mel: torch.Tensor) -> torch.Tensor:
        fitur = self.ekstrak_fitur(imu, mel)
        return self.kepala(fitur)


def _rugi_rekonstruksi(model: ModelKlasifikasiAE, imu: torch.Tensor, mel: torch.Tensor, noise_std: float) -> torch.Tensor:
    loss = torch.tensor(0.0, dtype=torch.float32)
    if model.ae_imu is not None:
        x_in = imu + noise_std * torch.randn_like(imu) if noise_std > 0 else imu
        _, x_hat = model.ae_imu(x_in)
        loss = loss + nn.functional.mse_loss(x_hat, imu)
    if model.ae_audio is not None:
        m_in = mel + noise_std * torch.randn_like(mel) if noise_std > 0 else mel
        _, m_hat = model.ae_audio(m_in)
        loss = loss + nn.functional.mse_loss(m_hat, mel)
    return loss


def latih_ae_dan_prediksi(
    split_data: dict[str, dict[str, np.ndarray]],
    modal: str = "audio",
    seed: int = 1,
    latent_dim: int = 24,
    dropout: float = 0.25,
    noise_std: float = 0.05,
    lr_ae: float = 2e-3,
    lr_cls: float = 3e-3,
    wd: float = 1e-4,
    epoch_ae: int = 35,
    epoch_cls: int = 60,
    batch_size: int = 32,
    pakai_error_rek: bool = True,
    finetune_encoder: bool = False,
) -> tuple[ModelKlasifikasiAE, np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Latih Autoencoder (tahap 1 rekonstruksi, tahap 2 klasifikasi representasi)."""
    set_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    tr = split_data["latih"]
    va = split_data["val"]
    te = split_data["uji"]

    imu_tr = torch.from_numpy(tr["imu"])
    mel_tr = torch.from_numpy(tr["mel"])
    y_tr = torch.from_numpy(tr["y"]).long()

    imu_va = torch.from_numpy(va["imu"])
    mel_va = torch.from_numpy(va["mel"])
    y_va = va["y"]

    model = ModelKlasifikasiAE(
        modal=modal,
        latent_dim=latent_dim,
        dropout=dropout,
        pakai_error_rek=pakai_error_rek,
    )

    # Tahap 1: Pelatihan Denoising Autoencoder tanpa supervisi (MSE rekonstruksi)
    param_ae = []
    if model.ae_imu is not None:
        param_ae += list(model.ae_imu.parameters())
    if model.ae_audio is not None:
        param_ae += list(model.ae_audio.parameters())
    opt_ae = torch.optim.AdamW(param_ae, lr=lr_ae, weight_decay=wd)
    sched_ae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ae, T_max=max(1, epoch_ae))
    g = torch.Generator().manual_seed(seed)

    loss_rek_akhir = 0.0
    for _ in range(epoch_ae):
        model.train()
        total_loss = 0.0
        n_batch = 0
        for idx in torch.randperm(len(y_tr), generator=g).split(batch_size):
            opt_ae.zero_grad()
            loss = _rugi_rekonstruksi(model, imu_tr[idx], mel_tr[idx], noise_std)
            loss.backward()
            opt_ae.step()
            total_loss += float(loss.item())
            n_batch += 1
        sched_ae.step()
        loss_rek_akhir = total_loss / max(1, n_batch)

    # Tahap 2: Klasifikasi pada ruang laten + galat rekonstruksi
    counts = np.bincount(tr["y"], minlength=3).clip(1)
    bobot_kelas = torch.tensor(len(tr["y"]) / (len(np.unique(tr["y"])) * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=bobot_kelas)

    if not finetune_encoder:
        for p in param_ae:
            p.requires_grad = False
        opt_cls = torch.optim.AdamW(model.kepala.parameters(), lr=lr_cls, weight_decay=wd)
    else:
        opt_cls = torch.optim.AdamW(
            [
                {"params": param_ae, "lr": lr_ae * 0.25},
                {"params": model.kepala.parameters(), "lr": lr_cls},
            ],
            weight_decay=wd,
        )
    sched_cls = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cls, T_max=max(1, epoch_cls))

    if not finetune_encoder:
        model.eval()
        with torch.no_grad():
            fitur_tr = model.ekstrak_fitur(imu_tr, mel_tr)
            fitur_va = model.ekstrak_fitur(imu_va, mel_va)

    kelas_latih = np.unique(tr["y"])
    topeng_kelas = torch.full((3,), float("-inf"))
    topeng_kelas[torch.as_tensor(kelas_latih)] = 0.0

    for _ in range(epoch_cls):
        if finetune_encoder:
            model.train()
            for idx in torch.randperm(len(y_tr), generator=g).split(batch_size):
                opt_cls.zero_grad()
                logit = model(imu_tr[idx], mel_tr[idx])
                loss = loss_fn(logit, y_tr[idx])
                loss.backward()
                opt_cls.step()
        else:
            model.kepala.train()
            for idx in torch.randperm(len(y_tr), generator=g).split(batch_size):
                opt_cls.zero_grad()
                logit = model.kepala(fitur_tr[idx])
                loss = loss_fn(logit, y_tr[idx])
                loss.backward()
                opt_cls.step()
        sched_cls.step()

    model.eval()
    with torch.no_grad():
        logit_va = model(imu_va, mel_va) if finetune_encoder else model.kepala(fitur_va)
        pred_val = (logit_va + topeng_kelas).argmax(dim=1).numpy().astype(np.int64)

    return model, y_va, pred_val, None, loss_rek_akhir


def ekspor_dan_ukur_onnx(model: ModelKlasifikasiAE, imu_sample: torch.Tensor, mel_sample: torch.Tensor, out_dir: Path) -> dict:
    """Ekspor model AE ke ONNX dan ukur ukuran berkas serta latensi CPU batch=1."""
    model.eval()
    contoh = (imu_sample[:1], mel_sample[:1])
    with torch.no_grad():
        for _ in range(10):
            model(*contoh)
        t0 = time.perf_counter()
        for _ in range(100):
            model(*contoh)
    lat_pt_ms = (time.perf_counter() - t0) * 10.0

    info = {
        "parameter": int(sum(p.numel() for p in model.parameters())),
        "latensi_pytorch_ms": round(lat_pt_ms, 3),
    }
    onnx_path = out_dir / f"ae_{model.modal}.onnx"
    try:
        torch.onnx.export(
            model,
            contoh,
            str(onnx_path),
            input_names=["imu", "mel"],
            output_names=["logit"],
            external_data=False,
        )
        info["onnx_kb"] = round(onnx_path.stat().st_size / 1024.0, 1)
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            feed = {"imu": contoh[0].numpy(), "mel": contoh[1].numpy()}
            for _ in range(10):
                sess.run(None, feed)
            t1 = time.perf_counter()
            for _ in range(100):
                sess.run(None, feed)
            info["latensi_onnx_ms"] = round((time.perf_counter() - t1) * 10.0, 3)
        except Exception:
            info["latensi_onnx_ms"] = None
    except Exception as exc:
        info["onnx_kb"] = None
        info["onnx_galat"] = f"{type(exc).__name__}: {exc}"[:160]
    return info


def matriks_kebingungan(y: np.ndarray, p: np.ndarray, k: int = 3) -> list[list[int]]:
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (y, p), 1)
    return m.tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="Dilarang pada Sprint 2 (PROTOKOL.md)")
    ap.add_argument("--split", choices=["S0", "S1"], default="S1")
    ap.add_argument("--modal", choices=["gabung", "imu", "audio"], default="imu")
    ap.add_argument("--daya", choices=["D0", "D1"], default="D0")
    ap.add_argument("--latent", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--lr-ae", type=float, default=2e-3)
    ap.add_argument("--lr-cls", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--epoch-ae", type=int, default=35)
    ap.add_argument("--epoch-cls", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dengan-dc-imu", action="store_true", help="Jangan buang rerata jendela IMU")
    ap.add_argument("--buang-dc-audio", action="store_true", help="Buang rerata jendela Log-Mel audio")
    ap.add_argument("--tanpa-error-rek", action="store_true", help="Jangan sertakan galat rekonstruksi ke classifier")
    ap.add_argument("--finetune-encoder", action="store_true", help="Fine-tune encoder saat klasifikasi")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    if a.final:
        raise SystemExit("--final dilarang pada Sprint 2 (src/protokol/PROTOKOL.md); data uji dievaluasi Penjaga Data.")

    t0 = time.perf_counter()
    split_data = data_ae.siapkan_data(
        split_skema=a.split,
        daya=a.daya,
        buang_dc_imu=not a.dengan_dc_imu,
        buang_dc_audio=a.buang_dc_audio,
    )
    model, y_val, pred_val, _, loss_rek = latih_ae_dan_prediksi(
        split_data,
        modal=a.modal,
        seed=a.seed,
        latent_dim=a.latent,
        dropout=a.dropout,
        noise_std=a.noise,
        lr_ae=a.lr_ae,
        lr_cls=a.lr_cls,
        wd=a.wd,
        epoch_ae=a.epoch_ae,
        epoch_cls=a.epoch_cls,
        batch_size=a.batch,
        pakai_error_rek=not a.tanpa_error_rek,
        finetune_encoder=a.finetune_encoder,
    )
    durasi = time.perf_counter() - t0

    out_dir = AKAR / "results" / NIM
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "pred_val.npy", pred_val)

    m = metrik_klasifikasi(y_val, pred_val)
    manifest = json.loads((AKAR / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    hasil = {
        "metrik": {"val_acc": round(m["acc"], 6), "val_macro_f1": round(m["macro_f1"], 6)},
        "eksperimen": {
            "split": a.split,
            "modal": a.modal,
            "daya": a.daya,
            "buang_dc_imu": not a.dengan_dc_imu,
            "buang_dc_audio": a.buang_dc_audio,
            "latent": a.latent,
            "dropout": a.dropout,
            "noise": a.noise,
            "pakai_error_rek": not a.tanpa_error_rek,
            "finetune": a.finetune_encoder,
            "loss_rek_akhir": round(loss_rek, 5),
        },
        "seed": int(a.seed),
        "data_hash": manifest.get("data_hash", ""),
        "perangkat": a.perangkat,
        "model": JALUR,
        "n_val": int(len(y_val)),
        "n_test": 0,
        "durasi_detik": round(durasi, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    onnx_info = ekspor_dan_ukur_onnx(
        model,
        torch.from_numpy(split_data["val"]["imu"]),
        torch.from_numpy(split_data["val"]["mel"]),
        out_dir,
    )
    ringkas = {
        **hasil["eksperimen"],
        "seed": int(a.seed),
        "val_acc": hasil["metrik"]["val_acc"],
        "val_macro_f1": hasil["metrik"]["val_macro_f1"],
        "durasi_detik": hasil["durasi_detik"],
        "matriks_kebingungan_val": matriks_kebingungan(y_val, pred_val),
        **onnx_info,
    }
    (out_dir / f"ringkas_{a.modal}_s{a.seed}.json").write_text(json.dumps(ringkas, indent=2) + "\n", encoding="utf-8")

    print(
        f"[{a.split} | {a.modal} | {a.daya} | seed={a.seed}] "
        f"AE F1-makro={m['macro_f1']:.4f} (Acc={m['acc']:.4f}) | "
        f"rek_loss={loss_rek:.4f} | durasi={durasi:.1f}s -> results/{NIM}/metrics.json"
    )


if __name__ == "__main__":
    main()
