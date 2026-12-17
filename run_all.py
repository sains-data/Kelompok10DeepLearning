"""Satu perintah reproduksi tim 10.

    python run_all.py [--seeds 1 2 3] [--hanya <nim> ...] [--tanpa-pembanding]

Prasyarat: arsip sesi meja diekstrak ke ``data/sesi-20261117-074827/`` (lihat README).
Menjalankan pembanding non-DL (``src/protokol/baseline_rf.py``, Random Forest statistik + FFT)
dan ``models/<nim>/run.py --seed s`` setiap anggota untuk tiap seed. Setelah tiap run,
``results/<nim>/metrics.json`` dibaca dan disalin ke ``results/run_all/<nim>_s<seed>.json``,
lalu ``reports/hasil_komparasi.md`` dirakit: satu baris per run dan ringkasan rerata ± simpangan
baku F1-makro per jalur. Jalur yang gagal dicatat di tabel dan tidak menghentikan jalur lain.
``--final`` sengaja tidak disediakan: pada Sprint 2 data uji tidak boleh disentuh (PROTOKOL.md).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent
SESI = AKAR / "data" / "sesi-20261117-074827"


def jalankan(perintah: list[str]) -> tuple[bool, str]:
    print("$", " ".join(perintah), flush=True)
    r = subprocess.run(perintah, cwd=AKAR, capture_output=True, text=True, encoding="utf-8", errors="replace")
    keluaran = (r.stdout + r.stderr).strip()
    print(keluaran[-1500:], flush=True)
    galat = keluaran.splitlines()[-1] if keluaran else f"kode keluar {r.returncode}"
    return r.returncode == 0, galat


def baca_metrik(nim: str) -> dict | None:
    p = AKAR / "results" / nim / "metrics.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-pembanding", action="store_true", help="lewati pembanding non-DL Random Forest")
    a = ap.parse_args()

    if not (SESI / "label.csv").exists():
        raise SystemExit(f"Data sesi belum ada di {SESI.relative_to(AKAR)}/ — unduh dan ekstrak arsip sesi (README).")

    anggota = sorted(p.name for p in (AKAR / "models").iterdir()
                     if p.is_dir() and (p / "run.py").exists() and p.name != "TEMPLATE"
                     and (a.hanya is None or p.name in a.hanya))
    jalur = [] if a.tanpa_pembanding else [("baseline", [sys.executable, "-m", "src.protokol.baseline_rf"])]
    jalur += [(nim, [sys.executable, str(AKAR / "models" / nim / "run.py")]) for nim in anggota]
    simpan = AKAR / "results" / "run_all"
    simpan.mkdir(parents=True, exist_ok=True)
    baris: list[dict] = []
    for nim, perintah in jalur:
        for s in a.seeds:
            t0 = time.time()
            ok, galat = jalankan(perintah + ["--seed", str(s)])
            hasil = baca_metrik(nim) if ok else None
            if hasil is not None and hasil.get("seed") != s:      # metrics.json basi dari run lain
                ok, galat, hasil = False, "metrics.json tidak diperbarui oleh run ini", None
            if hasil is not None:
                shutil.copy(AKAR / "results" / nim / "metrics.json", simpan / f"{nim}_s{s}.json")
            baris.append({"nim": nim, "seed": s, "ok": ok, "galat": galat, "hasil": hasil,
                          "durasi": time.time() - t0})

    tulis_laporan(baris, a.seeds)


def tulis_laporan(baris: list[dict], seeds: list[int]) -> None:
    t = ["# Hasil komparasi tim 10 (dibangkitkan `run_all.py`)", "",
         f"Seed: {', '.join(map(str, seeds))}. Metrik: F1-makro validasi pada split S1 (PROTOKOL.md). "
         "Data uji (blok 3) belum disentuh. Baris `baseline` (Random Forest statistik + FFT) adalah batas bawah: "
         "jalur DL dianggap berguna hanya bila F1-nya di atas baris ini. Ablation non-DL: "
         "`results/nondl_ablation/ablation.md`.", "",
         "## Ringkasan per jalur", "",
         "| NIM | Model | n seed | val F1-makro (rerata ± sd) | val acc (rerata) | data_hash |",
         "|---|---|---|---|---|---|"]
    for nim in dict.fromkeys(b["nim"] for b in baris):
        hs = [b["hasil"] for b in baris if b["nim"] == nim and b["hasil"]]
        if not hs:
            t.append(f"| {nim} | — | 0 | gagal | — | — |")
            continue
        f1 = np.array([h["metrik"]["val_macro_f1"] for h in hs])
        acc = np.array([h["metrik"]["val_acc"] for h in hs])
        sd = f"{f1.std(ddof=1):.4f}" if len(f1) > 1 else "—"
        nama = "baseline (batas bawah non-DL)" if nim == "baseline" else nim
        t.append(f"| {nama} | {hs[0].get('model', '')} | {len(hs)} | {f1.mean():.4f} ± {sd} | {acc.mean():.4f} | "
                 f"`{hs[0].get('data_hash', '')}` |")
    t += ["", "## Semua run", "", "| NIM | seed | status | val F1-makro | val acc | n_val | durasi (s) | eksperimen |",
          "|---|---|---|---|---|---|---|---|"]
    for b in baris:
        h = b["hasil"]
        if h:
            eks = ", ".join(f"{k}={v}" for k, v in h.get("eksperimen", {}).items())
            t.append(f"| {b['nim']} | {b['seed']} | ok | {h['metrik']['val_macro_f1']:.4f} | {h['metrik']['val_acc']:.4f} | "
                     f"{h.get('n_val', '')} | {h.get('durasi_detik', 0):.1f} | {eks} |")
        else:
            t.append(f"| {b['nim']} | {b['seed']} | gagal | — | — | — | — | {b['galat'][:120].replace('|', '/')} |")
    hashes = {b["hasil"].get("data_hash") for b in baris if b["hasil"]}
    t += ["", f"`data_hash` seragam: {'ya' if len(hashes) <= 1 else 'TIDAK — ' + ', '.join(map(str, hashes))}"]
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(t) + "\n", encoding="utf-8")
    print("tabel komparasi →", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
