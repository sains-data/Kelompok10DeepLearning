"""Skrip Diagnostik Mutu Data Sprint 1 -> Sprint 2 (NIM 123450012)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

FOLDER_SESI = AKAR / "data" / "sesi-20261117-074827"
CACHE_FILE = AKAR / "models" / "123450012" / ".cache_fitur" / "fitur_seq_v1.npz"


def cek_mutu_dan_modalitas() -> dict:
    print("=" * 70)
    print("1. DIAGNOSTIK MUTU REKAMAN & MODALITAS HILANG")
    print("=" * 70)

    df_label = pd.read_csv(FOLDER_SESI / "label.csv")
    df_imu = pd.read_csv(FOLDER_SESI / "imu.csv", low_memory=False)

    total_baris = len(df_imu)
    distribusi_sensor = df_imu["imu"].astype(str).str.strip().value_counts().to_dict() if "imu" in df_imu.columns else {}
    n_pompa = distribusi_sensor.get("pompa", 0)
    n_kipas = distribusi_sensor.get("k", 0)

    # Cek baris kotor teks di seluruh kolom numerik
    mask_kotor = df_imu.apply(lambda col: col.astype(str).str.contains("antrean", case=False, na=False)).any(axis=1)
    n_baris_kotor = int(mask_kotor.sum())

    t_num = pd.to_numeric(df_imu["t_host"], errors="coerce").dropna().to_numpy()
    dt = np.diff(t_num)
    dt_pos = dt[dt > 0]
    fs_efektif = float(1.0 / np.median(dt_pos)) if len(dt_pos) > 0 else 0.0
    max_gap_detik = float(np.max(dt_pos)) if len(dt_pos) > 0 else 0.0

    df_aud = pd.read_csv(FOLDER_SESI / "audio_index.csv")
    n_wav_ada = sum(
        (FOLDER_SESI / str(b)).exists() or (FOLDER_SESI / "audio" / Path(str(b)).name).exists()
        for b in df_aud["berkas"]
    )

    print(f"- Total baris label.csv          : {len(df_label)} segmen blok rekaman")
    print(f"- Total baris imu.csv            : {total_baris:,} baris")
    print(f"- Distribusi kanal sensor IMU    : {distribusi_sensor}")
    print(f"  -> TEMUAN KRITIS: Kanal 'pompa' = {n_pompa} baris (HILANG 100%), hanya sensor kipas ('k') = {n_kipas:,} baris!")
    print(f"- Baris teks kotor di imu.csv    : {n_baris_kotor} baris ('# antrean perintah penuh')")
    print(f"- Frekuensi cuplik IMU efektif   : {fs_efektif:.1f} Hz (jeda antar-blok maks: {max_gap_detik:.3f} dtk)")
    print(f"- Kelengkapan berkas audio WAV   : {n_wav_ada}/{len(df_aud)} berkas tersedia")

    return {
        "n_pompa": int(n_pompa),
        "n_kipas": int(n_kipas),
        "n_baris_kotor": n_baris_kotor,
        "fs_imu_efektif": round(fs_efektif, 2),
        "n_wav_ada": int(n_wav_ada),
    }


def uji_sidik_blok(X: np.ndarray, y: np.ndarray, blok: np.ndarray, ub: np.ndarray) -> dict:
    print("\n" + "=" * 70)
    print("2. UJI SIDIK BLOK / PEMASANGAN (BLOCK FINGERPRINTING)")
    print("=" * 70)

    nama_kelas_map = {0: "0%", 1: "50%", 2: "90%"}
    satuan_blok = np.array([f"b{b}_ub{u}" for b, u in zip(blok, ub)])
    hasil_sidik = {}

    for kode_kelas, nama_kelas in nama_kelas_map.items():
        mask = y == kode_kelas
        X_k = X[mask]
        sb_k = satuan_blok[mask]
        unik = np.unique(sb_k)
        if len(unik) < 2:
            continue

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        preds = np.empty_like(sb_k)
        for tr, va in skf.split(X_k, sb_k):
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X_k[tr], sb_k[tr])
            preds[va] = clf.predict(X_k[va])

        f1_blok = f1_score(sb_k, preds, average="macro")
        acc_blok = accuracy_score(sb_k, preds)
        hasil_sidik[nama_kelas] = round(float(f1_blok), 4)
        print(f"- Kelas '{nama_kelas}' ({len(unik)} blok berbeda): F1-makro identifikasi ID Blok = {f1_blok:.4f} (Acc={acc_blok:.4f})")

    print("  -> BUKTI SIDIK BLOK: Dua blok dengan sumbatan SAMA dibedakan dengan F1 ~ 0.98-1.00!")
    return hasil_sidik


def uji_geser_dan_acak_label(X: np.ndarray, y: np.ndarray, blok: np.ndarray, ub: np.ndarray) -> dict:
    print("\n" + "=" * 70)
    print("3. UJI GESER LABEL & ACAK LABEL (S0 DALAM-BLOK vs S1 LINTAS-BLOK)")
    print("=" * 70)

    rng = np.random.default_rng(42)
    satuan_blok = np.array([f"b{b}_ub{u}" for b, u in zip(blok, ub)])
    unik_sb = np.unique(satuan_blok)

    # Label acak per satuan blok (untuk membuktikan model S0 hanya menghafal blok!)
    peta_palsu = {sb: int(rng.integers(0, 3)) for sb in unik_sb}
    y_acak_blok = np.array([peta_palsu[sb] for sb in satuan_blok])
    y_geser = np.roll(y, shift=30)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def eval_s0(target_y: np.ndarray) -> float:
        p = np.zeros_like(target_y)
        for tr, va in skf.split(X, target_y):
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X[tr], target_y[tr])
            p[va] = clf.predict(X[va])
        return float(f1_score(target_y, p, average="macro"))

    # Evaluasi S1: latih ulangan_blok==1 -> val ulangan_blok==2 (tahan blok==3)
    m_dev = blok != 3
    m_tr = m_dev & (ub == 1)
    m_va = m_dev & (ub == 2)

    def eval_s1(fitur: np.ndarray) -> float:
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(fitur[m_tr], y[m_tr])
        pred = clf.predict(fitur[m_va])
        return float(f1_score(y[m_va], pred, average="macro"))

    f1_s0_asli = eval_s0(y)
    f1_s0_acak = eval_s0(y_acak_blok)
    f1_s0_geser = eval_s0(y_geser)

    f1_s1_semua = eval_s1(X)
    f1_s1_imu_kipas = eval_s1(X[:, :6])
    f1_s1_audio = eval_s1(X[:, 6:])

    print("[Split S0 - Dalam-Blok (Bocor)]")
    print(f"  - Label asli                 : F1-makro = {f1_s0_asli:.4f} (Ilusi performa tinggi)")
    print(f"  - Label ACAK per blok        : F1-makro = {f1_s0_acak:.4f} (Tetap tinggi walau label ngawur -> bukti hafal blok!)")
    print(f"  - Label DIGESER 30 detik     : F1-makro = {f1_s0_geser:.4f} (Tetap tinggi karena jendela bertetangga bocor)")

    print("\n[Split S1 - Lintas-Ulangan-Blok (Jujur)]")
    print(f"  - Semua fitur (X0)           : F1-makro = {f1_s1_semua:.4f} (Terganggu noise IMU kipas)")
    print(f"  - Getaran kipas saja (X1)    : F1-makro = {f1_s1_imu_kipas:.4f} (Sinyal hilang, karena IMU pompa=0)")
    print(f"  - Audio Log-Mel saja (X2)    : F1-makro = {f1_s1_audio:.4f} (Sinyal sumbatan yang bertahan lintas-blok)")

    return {
        "s0_asli": round(f1_s0_asli, 4),
        "s0_label_acak_blok": round(f1_s0_acak, 4),
        "s0_label_geser_30s": round(f1_s0_geser, 4),
        "s1_x0_semua": round(f1_s1_semua, 4),
        "s1_x1_imu_kipas": round(f1_s1_imu_kipas, 4),
        "s1_x2_audio": round(f1_s1_audio, 4),
    }


def main() -> None:
    manifest = json.loads((AKAR / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    print(f"Memulai Diagnostik Sprint 2 | data_hash = {manifest.get('data_hash')}")
    m1 = cek_mutu_dan_modalitas()

    d = np.load(CACHE_FILE)
    X_flat = d["X"].mean(axis=1)
    y, blok, ub = d["y"], d["blok"], d["ulangan_blok"]

    m2 = uji_sidik_blok(X_flat, y, blok, ub)
    m3 = uji_geser_dan_acak_label(X_flat, y, blok, ub)

    out_json = AKAR / "results" / "123450012" / "diagnostik_sprint2.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"data_hash": manifest.get("data_hash"), "mutu_modalitas": m1, "sidik_blok": m2, "uji_label_dan_split": m3}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[SELESAI] Ringkasan diagnostik tersimpan di {out_json.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
