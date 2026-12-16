"""Skrip tuning hyperparameter dan ablation jalur Autoencoder (123450093) — Sprint 2.

Menjalankan seluruh eksperimen secara nyata pada sesi primer dan menyimpan ringkasan ke
``results/123450093/ablation_summary.json`` tanpa menyentuh data uji (``blok == 3``).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_ae  # noqa: E402
import run as ae_run  # noqa: E402
from src.common.evaluate import metrik_klasifikasi  # noqa: E402


def jalankan_satu(
    cache_split: dict,
    *,
    nama: str,
    split_skema: str = "S1",
    modal: str = "audio",
    daya: str = "D0",
    buang_dc_imu: bool = True,
    buang_dc_audio: bool = False,
    seed: int = 1,
    latent: int = 24,
    dropout: float = 0.25,
    noise: float = 0.05,
    lr_ae: float = 2e-3,
    lr_cls: float = 3e-3,
    epoch_ae: int = 35,
    epoch_cls: int = 60,
    pakai_error_rek: bool = True,
    finetune_encoder: bool = False,
) -> dict:
    kunci = (split_skema, daya, buang_dc_imu, buang_dc_audio)
    if kunci not in cache_split:
        cache_split[kunci] = data_ae.siapkan_data(
            split_skema=split_skema,
            daya=daya,
            buang_dc_imu=buang_dc_imu,
            buang_dc_audio=buang_dc_audio,
        )
    sp = cache_split[kunci]
    t0 = time.perf_counter()
    _, y_val, pred_val, _, loss_rek = ae_run.latih_ae_dan_prediksi(
        sp,
        modal=modal,
        seed=seed,
        latent_dim=latent,
        dropout=dropout,
        noise_std=noise,
        lr_ae=lr_ae,
        lr_cls=lr_cls,
        epoch_ae=epoch_ae,
        epoch_cls=epoch_cls,
        pakai_error_rek=pakai_error_rek,
        finetune_encoder=finetune_encoder,
    )
    durasi = time.perf_counter() - t0
    m = metrik_klasifikasi(y_val, pred_val)
    baris = {
        "nama": nama,
        "split": split_skema,
        "modal": modal,
        "daya": daya,
        "buang_dc_imu": buang_dc_imu,
        "buang_dc_audio": buang_dc_audio,
        "seed": seed,
        "latent": latent,
        "dropout": dropout,
        "noise": noise,
        "lr_ae": lr_ae,
        "lr_cls": lr_cls,
        "epoch_ae": epoch_ae,
        "epoch_cls": epoch_cls,
        "pakai_error_rek": pakai_error_rek,
        "finetune": finetune_encoder,
        "n_val": int(len(y_val)),
        "val_acc": round(float(m["acc"]), 6),
        "val_macro_f1": round(float(m["macro_f1"]), 6),
        "loss_rek": round(float(loss_rek), 5),
        "durasi_s": round(float(durasi), 2),
        "cm": ae_run.matriks_kebingungan(y_val, pred_val),
    }
    print(
        f"[{nama}] {split_skema} | {modal} | {daya} | F1={baris['val_macro_f1']:.4f} "
        f"| Acc={baris['val_acc']:.4f} | {durasi:.1f}s",
        flush=True,
    )
    return baris


def main() -> None:
    cache: dict = {}

    # 1. Ablation S0 vs S1 (deteksi sidik blok) pada X0/X1/X2 (seed 1)
    ablation_split = []
    for sp in ("S0", "S1"):
        for mod in ("gabung", "imu", "audio"):
            ablation_split.append(
                jalankan_satu(cache, nama=f"split_{sp}_{mod}", split_skema=sp, modal=mod, seed=1)
            )

    # 2. Tuning hyperparameter terarah pada S1 (uji imu & audio + titik acuan gabung)
    tuning = []
    for mod in ("imu", "audio"):
        for latent in (16, 24):
            for dropout in (0.15, 0.30):
                for noise in (0.0, 0.05):
                    tuning.append(
                        jalankan_satu(
                            cache,
                            nama=f"tune_{mod}_z{latent}_d{dropout}_n{noise}",
                            split_skema="S1",
                            modal=mod,
                            seed=1,
                            latent=latent,
                            dropout=dropout,
                            noise=noise,
                        )
                    )
    for latent in (16, 24):
        tuning.append(
            jalankan_satu(
                cache,
                nama=f"tune_gabung_z{latent}_d0.25_n0.05",
                split_skema="S1",
                modal="gabung",
                seed=1,
                latent=latent,
                dropout=0.25,
                noise=0.05,
            )
        )

    # Pilih kandidat terbaik per modalitas lalu uji dengan variasi arsitektur & lr
    terbaik_audio = max([r for r in tuning if r["modal"] == "audio"], key=lambda r: r["val_macro_f1"])
    terbaik_imu = max([r for r in tuning if r["modal"] == "imu"], key=lambda r: r["val_macro_f1"])
    terbaik_all = max(tuning, key=lambda r: r["val_macro_f1"])

    # 3. Ablation lanjutan: Daya D0 vs D1, buang DC, galat rekonstruksi, dan finetune encoder (seed 1)
    mod_ref = terbaik_all["modal"]
    z_ref = terbaik_all["latent"]
    d_ref = terbaik_all["dropout"]
    n_ref = terbaik_all["noise"]

    ablation_desain = [
        jalankan_satu(
            cache, nama="ref_D0", split_skema="S1", modal=mod_ref, daya="D0",
            latent=z_ref, dropout=d_ref, noise=n_ref, seed=1,
        ),
        jalankan_satu(
            cache, nama="daya_D1_255", split_skema="S1", modal=mod_ref, daya="D1",
            latent=z_ref, dropout=d_ref, noise=n_ref, seed=1,
        ),
        jalankan_satu(
            cache, nama="tanpa_error_rek", split_skema="S1", modal=mod_ref, daya="D0",
            latent=z_ref, dropout=d_ref, noise=n_ref, pakai_error_rek=False, seed=1,
        ),
        jalankan_satu(
            cache, nama="finetune_encoder", split_skema="S1", modal=mod_ref, daya="D0",
            latent=z_ref, dropout=d_ref, noise=n_ref, finetune_encoder=True, seed=1,
        ),
        jalankan_satu(
            cache, nama="buang_dc_audio_true", split_skema="S1", modal="audio", daya="D0",
            buang_dc_audio=True, latent=terbaik_audio["latent"],
            dropout=terbaik_audio["dropout"], noise=terbaik_audio["noise"], seed=1,
        ),
        jalankan_satu(
            cache, nama="imu_tanpa_buang_dc", split_skema="S1", modal="imu", daya="D0",
            buang_dc_imu=False, latent=terbaik_imu["latent"],
            dropout=terbaik_imu["dropout"], noise=terbaik_imu["noise"], seed=1,
        ),
    ]

    # Uji 3 seed untuk top-3 kandidat guna memilih yang stabil (bukan hanya 1 seed tinggi)
    kandidat_top3 = sorted(
        [r for r in tuning if r["modal"] == mod_ref],
        key=lambda r: r["val_macro_f1"],
        reverse=True,
    )[:3]
    kandidat_3seed = []
    for k in kandidat_top3:
        per_seed = []
        for s in (1, 2, 3):
            per_seed.append(
                jalankan_satu(
                    cache,
                    nama=f"top_{k['modal']}_z{k['latent']}_d{k['dropout']}_n{k['noise']}_s{s}",
                    split_skema="S1",
                    modal=k["modal"],
                    latent=k["latent"],
                    dropout=k["dropout"],
                    noise=k["noise"],
                    seed=s,
                )
            )
        f1s = np.array([x["val_macro_f1"] for x in per_seed])
        accs = np.array([x["val_acc"] for x in per_seed])
        kandidat_3seed.append(
            {
                "konfig": {
                    "modal": k["modal"],
                    "latent": k["latent"],
                    "dropout": k["dropout"],
                    "noise": k["noise"],
                },
                "mean_f1": round(float(f1s.mean()), 6),
                "std_f1": round(float(f1s.std(ddof=1)), 6),
                "mean_acc": round(float(accs.mean()), 6),
                "std_acc": round(float(accs.std(ddof=1)), 6),
                "runs": per_seed,
            }
        )

    out_path = AKAR / "results" / "123450093" / "ablation_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ringkas = {
        "ablation_split": ablation_split,
        "tuning": tuning,
        "ablation_desain": ablation_desain,
        "kandidat_3seed": kandidat_3seed,
    }
    out_path.write_text(json.dumps(ringkas, indent=2) + "\n", encoding="utf-8")
    print(f"\nRingkasan tersimpan di {out_path.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
