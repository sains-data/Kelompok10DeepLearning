"""Pencarian hyperparameter dan ablation jalur CNN (122450042) pada split S1.

    python models/122450042/eksperimen.py            # ±10 menit CPU

Tidak menulis metrics.json (itu tugas run.py untuk konfigurasi akhir). Hasil:
``results/122450042/eksperimen.csv`` dan tabel ringkas di ``results/122450042/eksperimen.md``.

1. Pencarian: lr × dropout × epoch pada cabang IMU, seed 1.
2. Ablation (3 seed masing-masing): modal imu/audio/gabung dan buang DC ya/tidak.
"""
from __future__ import annotations

import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R  # noqa: E402

OUT = R.AKAR / "results" / R.NIM
SEEDS = (1, 2, 3)


def satu(d, kelas_latih, seed, modal="imu", epoch=30, lr=1e-3, dropout=0.3, batch=32) -> dict:
    R.set_seed(seed)
    t0 = time.time()
    model = R.latih(R.CNNPompa(modal, dropout=dropout), *d["latih"], seed, epoch, lr, batch)
    p = R.prediksi(model, *d["val"][:2], kelas_latih=kelas_latih)
    m = R.metrik_klasifikasi(d["val"][2], p)
    return {"modal": modal, "epoch": epoch, "lr": lr, "dropout": dropout, "seed": seed,
            "val_acc": round(m["acc"], 4), "val_macro_f1": round(m["macro_f1"], 4),
            "detik": round(time.time() - t0, 1)}


def main() -> None:
    torch.set_num_threads(4)
    s = R.data.muat_s1()
    d_dc = R.siapkan(s, buang_dc=True)
    d_mentah = R.siapkan(s, buang_dc=False)
    kelas = np.unique(d_dc["latih"][2])
    baris = []

    for lr, dropout, epoch in itertools.product((3e-4, 1e-3, 3e-3), (0.0, 0.3, 0.5), (15, 30, 60)):
        r = satu(d_dc, kelas, 1, lr=lr, dropout=dropout, epoch=epoch)
        baris.append({"kelompok": "pencarian", "buang_dc": True, **r})
        print(baris[-1], flush=True)

    for (nama, d, buang), modal in itertools.product(
            (("dc", d_dc, True), ("mentah", d_mentah, False)), ("imu", "audio", "gabung")):
        for seed in SEEDS:
            r = satu(d, kelas, seed, modal=modal)
            baris.append({"kelompok": "ablation", "buang_dc": buang, **r})
            print(baris[-1], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "eksperimen.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0]))
        w.writeheader()
        w.writerows(baris)
    tulis_md(baris)


def tulis_md(baris: list[dict]) -> None:
    cari = sorted((b for b in baris if b["kelompok"] == "pencarian"), key=lambda b: -b["val_macro_f1"])
    t = ["# Eksperimen CNN 122450042 (split S1, F1-makro validasi)", "",
         "## Pencarian hyperparameter (IMU, buang DC, seed 1) — 5 teratas dan 3 terbawah", "",
         "| lr | dropout | epoch | val F1 | val acc |", "|---|---|---|---|---|"]
    for b in cari[:5] + cari[-3:]:
        t.append(f"| {b['lr']:g} | {b['dropout']} | {b['epoch']} | {b['val_macro_f1']:.3f} | {b['val_acc']:.3f} |")
    t += ["", "## Ablation (3 seed, rerata ± sd)", "",
          "| Modal | Buang DC | val F1 | val acc |", "|---|---|---|---|"]
    abl = [b for b in baris if b["kelompok"] == "ablation"]
    for kunci in dict.fromkeys((b["modal"], b["buang_dc"]) for b in abl):
        g = [b for b in abl if (b["modal"], b["buang_dc"]) == kunci]
        f1 = np.array([b["val_macro_f1"] for b in g]); acc = np.array([b["val_acc"] for b in g])
        t.append(f"| {kunci[0]} | {'ya' if kunci[1] else 'tidak'} | {f1.mean():.3f} ± {f1.std(ddof=1):.3f} | "
                 f"{acc.mean():.3f} ± {acc.std(ddof=1):.3f} |")
    (OUT / "eksperimen.md").write_text("\n".join(t) + "\n", encoding="utf-8")
    print("\n".join(t))


if __name__ == "__main__":
    main()
