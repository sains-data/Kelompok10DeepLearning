from __future__ import annotations

import sys
from pathlib import Path
import wave
import numpy as np
import pandas as pd
import pytest

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.protokol.data import cek_anti_irisan_blok, muat  # noqa: E402


def _tulis_wav_sintetis(path_wav: Path, sample_rate: int = 48000, durasi_detik: float = 20.0) -> None:
    n_samples = int(sample_rate * durasi_detik)
    t = np.linspace(0.0, durasi_detik, n_samples, endpoint=False)
    gelombang = (0.1 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(gelombang.tobytes())


def _buat_sesi_simulasi(tmp_path: Path) -> Path:
    sesi_dir = tmp_path / "sesi_simulasi"
    audio_dir = sesi_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    t0 = 1794876850.0
    _tulis_wav_sintetis(audio_dir / "audio-0001.wav", sample_rate=48000, durasi_detik=20.0)

    pd.DataFrame(
        [
            {
                "berkas": "audio/audio-0001.wav",
                "t_mulai_host": t0,
                "sample_rate": 48000,
                "jumlah_sampel": 48000 * 20,
            }
        ]
    ).to_csv(sesi_dir / "audio_index.csv", index=False)

    rows_label = [
        {"no": 1, "ulangan_blok": 1, "blok": 1, "ulangan": 1, "pompa": 200, "sumbatan": "0%", "t_mulai_host": t0 + 0.0, "t_selesai_host": t0 + 4.0},
        {"no": 2, "ulangan_blok": 1, "blok": 2, "ulangan": 1, "pompa": 200, "sumbatan": "50%", "t_mulai_host": t0 + 5.0, "t_selesai_host": t0 + 9.0},
        {"no": 3, "ulangan_blok": 2, "blok": 3, "ulangan": 1, "pompa": 200, "sumbatan": "90%", "t_mulai_host": t0 + 10.0, "t_selesai_host": t0 + 14.0},
    ]
    pd.DataFrame(rows_label).to_csv(sesi_dir / "label.csv", index=False)

    t_imu = np.arange(t0, t0 + 15.0, 1.0 / 400.0)
    df_imu = pd.DataFrame(
        {
            "t_host": t_imu,
            "t_esp_ms": np.arange(len(t_imu), dtype=np.int64) * 2,
            "imu": ["pompa"] * len(t_imu),
            "ax": np.sin(2.0 * np.pi * 10.0 * t_imu),
            "ay": np.cos(2.0 * np.pi * 10.0 * t_imu),
            "az": np.ones_like(t_imu),
            "gx": np.zeros_like(t_imu),
            "gy": np.zeros_like(t_imu),
            "gz": np.zeros_like(t_imu),
        }
    )
    df_imu.to_csv(sesi_dir / "imu.csv", index=False)
    return sesi_dir


def test_cek_anti_irisan_blok_aman():
    cek_anti_irisan_blok(["blok_1_ub_1", "blok_2_ub_1"], ["blok_3_ub_2"])


def test_cek_anti_irisan_blok_bocor_memicu_error():
    with pytest.raises(ValueError, match="Kebocoran blok terdeteksi"):
        cek_anti_irisan_blok(["blok_1_ub_1", "blok_2_ub_1"], ["blok_2_ub_1", "blok_3_ub_2"])


def test_split_s1_lintas_ulangan_blok_tanpa_irisan():
    satuan = np.array(["b1_ub1", "b2_ub1", "b1_ub2", "b2_ub2", "b3_ub1"])
    mask_test = np.array([False, False, False, False, True])
    mask_train = np.array([True, True, False, False, False])
    mask_val = np.array([False, False, True, True, False])

    cek_anti_irisan_blok(satuan[mask_train], satuan[mask_val])
    cek_anti_irisan_blok(satuan[mask_train | mask_val], satuan[mask_test])


def test_muat_sesi_simulasi_tanpa_irisan_blok(tmp_path: Path, monkeypatch):
    sesi_dir = _buat_sesi_simulasi(tmp_path)
    blok_uji_set: set[str] = set()
    blok_non_uji_set: set[str] = set()

    from src.protokol import data as modul_data

    asli_ambil = modul_data._ambil_jendela_sesi

    def _bungkus_ambil(folder_sesi, izinkan_fallback_kipas=False):
        X, y, blok = asli_ambil(folder_sesi, izinkan_fallback_kipas=izinkan_fallback_kipas)
        blok_unik = sorted(set(blok), key=str)
        uji = {blok_unik[0]}
        non_uji = set(blok_unik) - uji
        blok_uji_set.update(uji)
        blok_non_uji_set.update(non_uji)
        cek_anti_irisan_blok(non_uji, uji)
        return X, y, blok

    monkeypatch.setattr(modul_data, "_ambil_jendela_sesi", _bungkus_ambil)

    X_train, y_train, X_val, y_val, X_test, y_test = muat(
        folder_sesi=sesi_dir, porsi_uji=0.34, porsi_val=0.2, seed=2026
    )

    assert isinstance(X_train, np.ndarray) and X_train.ndim == 2
    assert isinstance(X_val, np.ndarray) and X_val.ndim == 2
    assert isinstance(X_test, np.ndarray) and X_test.ndim == 2
    assert len(X_train) == len(y_train) and len(X_train) > 0
    assert len(X_val) == len(y_val) and len(X_val) > 0
    assert len(X_test) == len(y_test) and len(X_test) > 0
    assert blok_non_uji_set.isdisjoint(blok_uji_set)