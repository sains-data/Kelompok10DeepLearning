"""Purwarupa B-min Tim 10 (kartu #26): inferensi ringan ONNX pada CPU untuk 1 jendela (1 detik).

Pemilihan jalur:
- Mengacu protokol S1 (lintas-ulangan-blok), ``cnn_imu.onnx`` (jalur CNN getaran 122450042)
  dipilih sebagai artefak inferensi utama karena mencapai F1-makro lintas-blok tertinggi pada
  skrip reproduksi standar ``run_all.py`` (0,6059 ± 0,0019 vs AE 0,5528 ± 0,0122, RNN X0
  0,4031 ± 0,0139, dan RF non-DL 0,3961 ± 0,0066), sekaligus berukuran sangat kecil (~40 KB)
  dan berlatensi < 1 ms per jendela di CPU.
- Jalur AE (``ae_imu.onnx``, 123450093) turut diukur ukuran dan latensi CPU-nya sebagai
  pembanding. Catatan: pada catatan 123450012, RNN cabang suara saja (X2) mencapai 0,7029 ± 0,0107,
  namun belum memiliki artefak ekspor ONNX di repositori.

Status L3 / Disclaimer:
- Validasi S1 hanya memuat kelas 0% dan 50% karena kelas 90% berada di blok uji 3 (belum
  dievaluasi sesuai PROTOKOL.md). Selain itu, ``imu.csv`` sesi 17 Nov 2026 hanya merekam
  sensor pada posisi kipas (``imu == 'k'``), sehingga purwarupa ini berstatus diagnostik
  B-min dan belum layak menggantikan sensor pompa terkalibrasi di lapangan.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

AKAR = Path(__file__).resolve().parent
NAMA_KELAS = {0: "0%", 1: "50%", 2: "90%"}


def _pastikan_onnx() -> tuple[Path, Path]:
    purwarupa_dir = AKAR / "results" / "purwarupa"
    purwarupa_dir.mkdir(parents=True, exist_ok=True)
    cnn_onnx = purwarupa_dir / "cnn_imu.onnx"
    if not cnn_onnx.exists():
        import torch

        sys.path.insert(0, str(AKAR / "models" / "122450042"))
        import data_cnn  # noqa: E402
        import run as run_cnn  # noqa: E402

        run_cnn.set_seed(3)
        torch.set_num_threads(4)
        d = run_cnn.siapkan(data_cnn.muat_s1(), buang_dc=True)
        model = run_cnn.latih(run_cnn.CNNPompa("imu", dropout=0.3), *d["latih"], 3, 60, 3e-4, 32, 1e-4)
        model.eval()
        contoh = (d["val"][0][:1], d["val"][1][:1])
        torch.onnx.export(
            model,
            contoh,
            str(cnn_onnx),
            input_names=["imu", "mel"],
            output_names=["logit"],
            external_data=False,
        )
    ae_onnx = AKAR / "results" / "123450093" / "ae_imu.onnx"
    if not ae_onnx.exists():
        subprocess.run([sys.executable, "models/123450093/run.py", "--seed", "3"], check=True, cwd=AKAR)
    return cnn_onnx, ae_onnx


def _ukuran_total_kb(path_onnx: Path) -> float:
    total = path_onnx.stat().st_size
    sidecar = Path(str(path_onnx) + ".data")
    if sidecar.exists():
        total += sidecar.stat().st_size
    return round(total / 1024.0, 2)


def _ukur_onnx_cpu(path_onnx: Path, contoh_feed: dict[str, np.ndarray], n_uji: int = 100) -> dict:
    sess = ort.InferenceSession(str(path_onnx), providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in sess.get_inputs()}
    feed = {k: v for k, v in contoh_feed.items() if k in input_names}
    for _ in range(10):
        sess.run(None, feed)
    waktu_ms: list[float] = []
    for _ in range(n_uji):
        t0 = time.perf_counter()
        sess.run(None, feed)
        waktu_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(waktu_ms, dtype=np.float64)
    return {
        "berkas": str(path_onnx.relative_to(AKAR)).replace("\\", "/"),
        "ukuran_kb": _ukuran_total_kb(path_onnx),
        "latensi_mean_ms": round(float(arr.mean()), 3),
        "latensi_median_ms": round(float(np.median(arr)), 3),
        "sess": sess,
        "input_names": input_names,
    }


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def main() -> None:
    sys.path.insert(0, str(AKAR))
    sys.path.insert(0, str(AKAR / "models" / "122450042"))
    import data_cnn  # noqa: E402
    import run as run_cnn  # noqa: E402

    cnn_onnx, ae_onnx = _pastikan_onnx()

    s1 = data_cnn.muat_s1()
    siap = run_cnn.siapkan(s1, buang_dc=True)
    imu_va, mel_va, y_va = siap["val"]
    meta_va = s1["val"]
    kelas_latih = np.unique(siap["latih"][2])

    contoh_feed = {
        "imu": imu_va[:1].numpy(),
        "mel": np.zeros((1, 32, 32), dtype=np.float32),
    }
    info_cnn = _ukur_onnx_cpu(
        cnn_onnx,
        {"imu": imu_va[:1].numpy(), "mel": mel_va[:1].numpy()},
    )
    info_ae = _ukur_onnx_cpu(
        ae_onnx,
        contoh_feed,
    )

    # Pilih 5 jendela representatif dari data validasi S1 (ulangan_blok == 2, BUKAN blok uji 3)
    target_pasangan = [(0, 150), (0, 255), (1, 150), (1, 200), (1, 255)]
    indeks_terpilih: list[int] = []
    for y_t, pwm_t in target_pasangan:
        cocok = np.flatnonzero((y_va == y_t) & (meta_va["pompa"] == pwm_t))
        if len(cocok) > 0:
            indeks_terpilih.append(int(cocok[len(cocok) // 2]))
    if len(indeks_terpilih) < 5:
        indeks_terpilih = [0, 70, 140, 210, 270]

    sess = info_cnn["sess"]
    input_names = info_cnn["input_names"]

    contoh_rows: list[dict] = []
    for idx in indeks_terpilih:
        feed = {}
        if "imu" in input_names:
            feed["imu"] = imu_va[idx : idx + 1].numpy()
        if "mel" in input_names:
            feed["mel"] = mel_va[idx : idx + 1].numpy()
        logit = sess.run(None, feed)[0][0].copy()
        mask = np.full(3, -1e9, dtype=np.float32)
        mask[kelas_latih] = 0.0
        probs = _softmax(logit + mask)
        pred_id = int(np.argmax(probs))
        asli_id = int(y_va[idx])
        status_pompa = (
            "MATIKAN_POMPA (sumbatan berat)"
            if pred_id == 2
            else ("PERINGATAN_SEDANG (50%)" if pred_id == 1 else "NORMAL (0%)")
        )
        contoh_rows.append(
            {
                "indeks_val": idx,
                "kondisi_no": int(meta_va["no"][idx]),
                "blok": int(meta_va["blok"][idx]),
                "ulangan_blok": int(meta_va["ub"][idx]),
                "pwm": int(meta_va["pompa"][idx]),
                "label_asli": NAMA_KELAS[asli_id],
                "prediksi": NAMA_KELAS[pred_id],
                "prob_prediksi": round(float(probs[pred_id]), 4),
                "aksi_purwarupa": status_pompa,
                "benar": pred_id == asli_id,
            }
        )

    out_dir = AKAR / "results" / "purwarupa"
    out_dir.mkdir(parents=True, exist_ok=True)
    ringkas = {
        "model_terpilih": {
            "jalur": "cnn (122450042)",
            "alasan": (
                "F1-makro S1 tertinggi pada skrip reproduksi standar run_all.py "
                "(0,6059 ± 0,0019 vs AE 0,5528 ± 0,0122) sekaligus ukuran ONNX paling "
                "ringkas dan latensi CPU < 1 ms per jendela."
            ),
            "berkas": info_cnn["berkas"],
            "ukuran_kb": info_cnn["ukuran_kb"],
            "latensi_mean_ms": info_cnn["latensi_mean_ms"],
            "latensi_median_ms": info_cnn["latensi_median_ms"],
        },
        "pembanding_ae": {
            "jalur": "ae (123450093)",
            "berkas": info_ae["berkas"],
            "ukuran_kb": info_ae["ukuran_kb"],
            "latensi_mean_ms": info_ae["latensi_mean_ms"],
            "latensi_median_ms": info_ae["latensi_median_ms"],
        },
        "contoh_inferensi_val_s1": contoh_rows,
        "catatan_l3": (
            "Sampel berasal dari split validasi S1 (ulangan_blok=2, kelas 0% dan 50%); "
            "blok 3 (kelas 90%) belum disentuh. Data IMU hanya memiliki kanal kipas (imu='k')."
        ),
    }
    (out_dir / "ringkas_bmin.json").write_text(json.dumps(ringkas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== Purwarupa B-min Tim 10 (ONNX CPU Runtime) ===")
    print(
        f"Terpilih : {info_cnn['berkas']} | {info_cnn['ukuran_kb']} KB | "
        f"latensi CPU mean={info_cnn['latensi_mean_ms']} ms (median={info_cnn['latensi_median_ms']} ms)"
    )
    print(
        f"Pembanding AE : {info_ae['berkas']} | {info_ae['ukuran_kb']} KB | "
        f"latensi CPU mean={info_ae['latensi_mean_ms']} ms (median={info_ae['latensi_median_ms']} ms)\n"
    )
    print("| Indeks Val | Kondisi | Blok/UB | PWM | Label Asli | Prediksi | Prob | Aksi Purwarupa |")
    print("|---:|---:|---|---:|---|---|---:|---|")
    for r in contoh_rows:
        print(
            f"| {r['indeks_val']} | #{r['kondisi_no']} | b{r['blok']}/ub{r['ulangan_blok']} | "
            f"{r['pwm']} | {r['label_asli']} | {r['prediksi']} | {r['prob_prediksi']:.4f} | {r['aksi_purwarupa']} |"
        )


if __name__ == "__main__":
    main()
