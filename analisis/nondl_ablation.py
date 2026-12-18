"""Ablation pembanding non-DL (kartu #23) — dikerjakan oleh Abit Ahmad Oktarian (122450042).

    python analisis/nondl_ablation.py

Memakai fitur dan split dari ``src/protokol/baseline_rf.py`` (Random Forest + fitur statistik & FFT,
milik Analis Utama 123450121) TANPA mengubah berkas itu. Fitur diekstrak sekali lalu di-cache di
``analisis/.cache/`` (diabaikan git). Setiap varian memakai normalisasi dari data latih saja dan
Random Forest 200 pohon yang sama dengan pembanding resmi.

Susunan 72 fitur per jendela (dari ``_ekstrak_fitur_jendela``): untuk tiap kanal IMU (6 kanal) dan
audio (1 kanal) berturut-turut ``mean, std, rms, puncak, kurtosis, frek_puncak`` lalu energi pita
FFT (4 pita IMU, 6 pita audio). Jadi IMU = kolom 0–59, audio = kolom 60–71.

Hasil: ``results/nondl_ablation/ablation.csv`` dan ``ablation.md``. Data uji (blok 3) tidak disentuh.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from src.common.evaluate import metrik_klasifikasi  # noqa: E402
from src.protokol import baseline_rf as rf  # noqa: E402

SESI = AKAR / "data" / "sesi-20261117-074827"
CACHE = Path(__file__).resolve().parent / ".cache" / "fitur_rf.npz"
KELUAR = AKAR / "results" / "nondl_ablation"

KOLOM_IMU = np.arange(0, 60)
KOLOM_AUDIO = np.arange(60, 72)
KOLOM_MEAN = np.r_[np.arange(0, 60, 10), 60]          # rerata tiap kanal (offset DC)
KOLOM_STAT = np.r_[[c * 10 + i for c in range(6) for i in range(6)], 60 + np.arange(6)]
KOLOM_FFT = np.setdiff1d(np.arange(72), KOLOM_STAT)


def fitur() -> dict[str, np.ndarray]:
    if CACHE.exists():
        with np.load(CACHE) as z:
            return {k: z[k] for k in z.files}
    d = rf.muat_fitur_sesi(SESI)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **d)
    return d


def jalankan(d: dict, split: str, kolom: np.ndarray, seed: int, bobot: str | None = "balanced_subsample",
             acak_label: bool = False) -> dict:
    from sklearn.ensemble import RandomForestClassifier

    sub = {**d, "X": d["X"][:, kolom]}
    X_tr, y_tr, X_va, y_va, _, _ = rf.bagi_split_protokol(sub, skema_split=split, seed=2026)
    if acak_label:
        y_tr = np.random.default_rng(seed).permutation(y_tr)
    clf = RandomForestClassifier(n_estimators=200, random_state=seed, class_weight=bobot, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    m = metrik_klasifikasi(y_va, clf.predict(X_va))
    return {"f1": m["macro_f1"], "acc": m["acc"], "n_latih": len(y_tr), "n_val": len(y_va), "n_fitur": len(kolom)}


def main() -> None:
    d = fitur()
    semua = np.arange(72)
    varian = [
        # (kelompok, nama, split, kolom, bobot, acak_label, seed)
        ("A split", "S0 dalam-blok (acak 80/20)", "S0", semua, "balanced_subsample", False, [1]),
        ("A split", "S1 lintas-blok (resmi)", "S1", semua, "balanced_subsample", False, [1, 2, 3]),
        ("A split", "S1, label latih diacak (patokan acak)", "S1", semua, "balanced_subsample", True, [1, 2, 3]),
        ("B modalitas", "X0 getaran + suara (resmi)", "S1", semua, "balanced_subsample", False, [1]),
        ("B modalitas", "X1 getaran saja", "S1", KOLOM_IMU, "balanced_subsample", False, [1]),
        ("B modalitas", "X2 suara saja", "S1", KOLOM_AUDIO, "balanced_subsample", False, [1]),
        ("C fitur", "tanpa fitur rerata (offset DC)", "S1", np.setdiff1d(semua, KOLOM_MEAN), "balanced_subsample", False, [1, 2, 3]),
        ("C fitur", "statistik saja", "S1", KOLOM_STAT, "balanced_subsample", False, [1]),
        ("C fitur", "energi pita FFT saja", "S1", KOLOM_FFT, "balanced_subsample", False, [1, 2, 3]),
        ("C fitur", "energi pita FFT saja, S0", "S0", KOLOM_FFT, "balanced_subsample", False, [1]),
        ("D bobot kelas", "tanpa bobot kelas", "S1", semua, None, False, [1]),
        ("A split", "S0 tanpa fitur rerata", "S0", np.setdiff1d(semua, KOLOM_MEAN), "balanced_subsample", False, [1]),
    ]
    baris = []
    for kel, nama, split, kolom, bobot, acak, seeds in varian:
        hs = [jalankan(d, split, kolom, s, bobot, acak) for s in seeds]
        f1 = np.array([h["f1"] for h in hs])
        baris.append({"kelompok": kel, "varian": nama, "split": split, "n_fitur": hs[0]["n_fitur"],
                      "n_latih": hs[0]["n_latih"], "n_val": hs[0]["n_val"], "seed": " ".join(map(str, seeds)),
                      "f1_rerata": round(float(f1.mean()), 4),
                      "f1_sd": round(float(f1.std(ddof=1)), 4) if len(f1) > 1 else "",
                      "acc_rerata": round(float(np.mean([h["acc"] for h in hs])), 4)})
        print(f"{kel:14s} {nama:40s} F1={f1.mean():.4f}" + (f" ± {f1.std(ddof=1):.4f}" if len(f1) > 1 else ""))

    KELUAR.mkdir(parents=True, exist_ok=True)
    with open(KELUAR / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0]))
        w.writeheader()
        w.writerows(baris)
    md = ["# Ablation pembanding non-DL (Random Forest + statistik & FFT)", "",
          "Dibangkitkan `python analisis/nondl_ablation.py`. Metrik: F1-makro validasi. Blok uji 3 tidak disentuh.", "",
          "| Kelompok | Varian | Split | n fitur | n latih / val | seed | val F1-makro | val acc |",
          "|---|---|---|---|---|---|---|---|"]
    for b in baris:
        f1 = f"{b['f1_rerata']:.4f}" + (f" ± {b['f1_sd']:.4f}" if b["f1_sd"] != "" else "")
        md.append(f"| {b['kelompok']} | {b['varian']} | {b['split']} | {b['n_fitur']} | {b['n_latih']} / {b['n_val']} "
                  f"| {b['seed']} | {f1} | {b['acc_rerata']:.4f} |")
    (KELUAR / "ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {(KELUAR / 'ablation.md').relative_to(AKAR)}")


if __name__ == "__main__":
    main()
