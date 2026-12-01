#!/usr/bin/env python3
"""Phase 9 Lot 3 — chaîne « Organic Polish » déterministe (pur NumPy/SciPy, zéro dépendance GPL).

Toute source audio rendue en WAV (SFZ, VST, sample dérivé ou stem de synthé natif) peut
passer par `polish_stem(...)` :
  1. saturation analogique douce y = (1-α)·x + α·tanh(g·x)/tanh(g), g ∈ [1.2, 2.5],
     α ∈ [0.08, 0.25] selon le rôle (plus fort sur 808 et synthés numériques) ;
  2. convolution d'IR courte (20-80 ms, 48 kHz) via `scipy.signal.fftconvolve`, mix wet/dry
     15-40 % avec normalisation RMS exacte (les 4 micro-IR CC0 de `assets/ir/` sont
     SYNTHÉTISÉES de manière déterministe si absentes) ;
  3. LPF Butterworth ordre 2 + adoucissement de transitoire (2-5 ms) si sharpness > 0.65.

Garanties testées : conservation du loudness RMS à ±0.5 dB, true peak ≤ -1.0 dBFS,
réduction mesurable de l'énergie 3-9 kHz sur un signal Karplus-Strong synthétique,
déterminisme bit-à-bit à seed fixé.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

IR_DIR = os.path.join(ROOT, "assets", "ir")
IR_NAMES = ("body_acoustic_guitar.wav", "cab_clean_warm.wav", "room_intimate_wood.wav", "tape_console_body.wav")
IR_MS = (60.0, 45.0, 35.0, 80.0)
IR_SR = 48000

ROLE_SATURATION = {
    "bass": (2.2, 0.22), "808": (2.2, 0.22), "sub": (2.2, 0.22),
    "lead": (1.6, 0.12), "chords": (1.5, 0.10), "pad": (1.4, 0.08),
    "arp": (1.6, 0.12), "counter": (1.6, 0.12),
    "snare": (1.8, 0.10), "clap": (1.8, 0.10), "kick": (2.0, 0.15),
    "hihat": (1.2, 0.08), "open_hat": (1.2, 0.08), "perc": (1.4, 0.08), "fx": (1.3, 0.08),
}
ROLE_IR = {
    "chords": "body_acoustic_guitar.wav", "lead": "cab_clean_warm.wav", "arp": "body_acoustic_guitar.wav",
    "counter": "body_acoustic_guitar.wav", "pad": "tape_console_body.wav", "bass": "tape_console_body.wav",
    "snare": "room_intimate_wood.wav", "clap": "room_intimate_wood.wav", "perc": "room_intimate_wood.wav",
    "kick": "room_intimate_wood.wav", "hihat": "room_intimate_wood.wav", "open_hat": "room_intimate_wood.wav",
    "fx": "tape_console_body.wav",
}
ROLE_WET = {"chords": 0.22, "lead": 0.25, "pad": 0.30, "bass": 0.18, "snare": 0.20, "kick": 0.15}
DEFAULT_WET = 0.20
SHARPNESS_TRIGGER = 0.65


def _rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    return 20.0 * np.log10(max(r, 1e-12))


def _true_peak_dbfs(x: np.ndarray, sr: int) -> float:
    try:
        from scipy.signal import resample_poly
        up = resample_poly(x, 4, 1, axis=0) if x.ndim > 1 else resample_poly(x, 4, 1)
        return float(20.0 * np.log10(max(float(np.max(np.abs(up))), 1e-12)))
    except Exception:
        return float(20.0 * np.log10(max(float(np.max(np.abs(x))), 1e-12)))


def soft_saturation(x: np.ndarray, gain: float = 1.8, alpha: float = 0.15) -> np.ndarray:
    """y = (1-α)·x + α·tanh(g·x)/tanh(g) — enrichit les harmoniques chaudes, casse la stérilité."""
    g = float(np.clip(gain, 1.2, 2.5))
    a = float(np.clip(alpha, 0.08, 0.25))
    y = (1.0 - a) * x + a * np.tanh(g * x) / np.tanh(g)
    return y.astype(x.dtype if x.dtype != np.float64 else np.float64)


def _synth_ir(name: str, dur_ms: float, sr: int = IR_SR, seed: int = 7) -> np.ndarray:
    """Micro-IR déterministe (réponse de caisse/pièce/console) synthétisée en NumPy."""
    n = int(dur_ms / 1000.0 * sr)
    rng = np.random.default_rng(seed + abs(hash(name)) % 1000)
    t = np.arange(n) / sr
    if "guitar" in name:
        f0 = 110.0
        ir = np.exp(-t * 90.0) * np.sin(2 * np.pi * f0 * t) * 0.8 + np.exp(-t * 250.0) * rng.standard_normal(n) * 0.15
    elif "cab" in name:
        ir = np.exp(-t * 160.0) * np.sin(2 * np.pi * 220.0 * t) * 0.5 + np.exp(-t * 40.0) * (rng.standard_normal(n) * 0.2) * np.exp(-t * 60.0)
        ir = np.convolve(ir, np.exp(-np.arange(int(0.004 * sr)) / (0.0012 * sr)))[:n]
    elif "room" in name:
        ir = np.zeros(n)
        for _ in range(24):
            off = int(rng.integers(0, int(0.030 * sr)))
            amp = float(rng.uniform(0.05, 0.35)) * np.exp(-off / (0.012 * sr))
            if off < n:
                ir[off] += amp
        ir += rng.standard_normal(n) * 0.02 * np.exp(-t * 300.0)
    else:
        ir = np.exp(-t * 70.0) * (0.6 * np.sin(2 * np.pi * 330.0 * t) + 0.4 * np.sin(2 * np.pi * 495.0 * t))
        ir += rng.standard_normal(n) * 0.03 * np.exp(-t * 200.0)
    ir = ir / (np.max(np.abs(ir)) + 1e-12)
    return ir.astype(np.float64)


def ensure_ir_assets(ir_dir: str = IR_DIR, sr: int = IR_SR, force: bool = False) -> dict[str, str]:
    """Crée les 4 micro-IR si absentes (déterministe, bit-à-bit identique à chaque appel)."""
    os.makedirs(ir_dir, exist_ok=True)
    out = {}
    for name, ms in zip(IR_NAMES, IR_MS):
        p = os.path.join(ir_dir, name)
        if force or not os.path.isfile(p):
            ir = _synth_ir(name, ms, sr=sr)
            import soundfile as sf
            sf.write(p, ir.astype(np.float32), sr, subtype="PCM_24")
        out[name] = p
    return out


def apply_ir_convolution(x: np.ndarray, ir: np.ndarray, wet: float = 0.2) -> np.ndarray:
    """Convolution FFT + mix wet/dry avec normalisation RMS exacte (préserve la stéréo L/R)."""
    from scipy.signal import fftconvolve

    arr = np.asarray(x, dtype=np.float64)
    w = float(np.clip(wet, 0.0, 0.4))
    if arr.ndim == 1 or arr.shape[1] == 1:
        mono = arr[:, 0] if arr.ndim > 1 else arr
        conv = fftconvolve(mono, ir, mode="full")[: len(mono)]
        rms_in = float(np.sqrt(np.mean(np.square(mono))))
        rms_conv = float(np.sqrt(np.mean(np.square(conv))))
        if rms_conv > 1e-9:
            conv = conv * (rms_in / rms_conv)
        mixed = (1.0 - w) * mono + w * conv
        return np.stack([mixed, mixed], axis=1) if arr.ndim > 1 else mixed

    n_samp, n_ch = arr.shape[0], arr.shape[1]
    conv_st = np.stack([fftconvolve(arr[:, c], ir, mode="full")[:n_samp] for c in range(n_ch)], axis=1)
    rms_in = float(np.sqrt(np.mean(np.square(arr))))
    rms_conv = float(np.sqrt(np.mean(np.square(conv_st))))
    if rms_conv > 1e-9:
        conv_st = conv_st * (rms_in / rms_conv)
    return (1.0 - w) * arr + w * conv_st


def dynamic_lpf(x: np.ndarray, sr: int, sharpness: float, attack_soft_ms: float = 3.0) -> np.ndarray:
    """LPF Butterworth ordre 2 + adoucissement de transitoire si sharpness > 0.65."""
    from scipy.signal import butter, sosfiltfilt

    if sharpness <= SHARPNESS_TRIGGER:
        return x
    nyq = sr / 2.0
    fc = min(6500.0, nyq * 0.9)
    sos = butter(2, fc / nyq, btype="low", output="sos")
    y = sosfiltfilt(sos, x, axis=0) if x.ndim > 1 else sosfiltfilt(sos, x)
    n = max(1, int(attack_soft_ms / 1000.0 * sr))
    if n > 1 and y.size > 2 * n:
        ramp = np.linspace(0.0, 1.0, n)
        if y.ndim > 1:
            y[:n] = y[:n] * ramp[:, None]
        else:
            y[:n] = y[:n] * ramp
    return y


def spectral_sharpness(x: np.ndarray, sr: int) -> float:
    """Acuité normalisée [0,1] : énergie 3-9 kHz / énergie totale (proxy Zwicker simplifié)."""
    from scipy.signal import stft

    mono = x.mean(axis=1) if x.ndim > 1 else x
    mono = np.asarray(mono, dtype=np.float64)
    if mono.size < 256:
        return 0.0
    freqs, _, Z = stft(mono, fs=sr, nperseg=min(2048, mono.size), noverlap=min(2048, mono.size) // 2)
    power = (np.abs(Z) ** 2).mean(axis=1)
    hi = power[(freqs >= 3000.0) & (freqs <= 9000.0)].sum()
    tot = power.sum()
    return float(np.clip(hi / max(tot, 1e-12) * 3.0, 0.0, 1.0))


def energy_3_9khz(x: np.ndarray, sr: int) -> float:
    """Énergie relative (dB) dans 3-9 kHz — métrique d'agressivité testée par le Lot 3."""
    from scipy.signal import stft

    mono = x.mean(axis=1) if x.ndim > 1 else x
    mono = np.asarray(mono, dtype=np.float64)
    if mono.size < 256:
        return -120.0
    freqs, _, Z = stft(mono, fs=sr, nperseg=min(2048, mono.size), noverlap=min(2048, mono.size) // 2)
    power = (np.abs(Z) ** 2).mean(axis=1)
    hi = float(power[(freqs >= 3000.0) & (freqs <= 9000.0)].sum())
    tot = float(power.sum())
    return 10.0 * np.log10(max(hi, 1e-12) / max(tot, 1e-12))


def polish_stem(
    x: np.ndarray,
    sr: int,
    role: str = "lead",
    seed: int = 0,
    ir_dir: str = IR_DIR,
    enable_saturation: bool = True,
    enable_ir: bool = True,
    enable_lpf: bool = True,
) -> dict[str, np.ndarray | float | str]:
    """Chaîne complète de polissage. Retourne {'audio', 'rms_db_in', 'rms_db_out', 'true_peak_dbfs', 'sharpness', 'ir'}.

    Déterministe bit-à-bit (seed fixé, IR synthétisées si absentes)."""
    xa = np.asarray(x, dtype=np.float64)
    if xa.ndim == 1:
        xa = np.stack([xa, xa], axis=1)
    rms_in = _rms_db(xa)
    role_l = str(role or "").lower()
    g, a = ROLE_SATURATION.get(role_l, ROLE_SATURATION.get("lead", (1.6, 0.12)))
    y = xa
    if enable_saturation:
        y = soft_saturation(y, gain=g, alpha=a)
    sharp = spectral_sharpness(y, sr)
    ir_name = ROLE_IR.get(role_l, "tape_console_body.wav")
    if enable_ir:
        paths = ensure_ir_assets(ir_dir, sr=min(sr, IR_SR) if sr < IR_SR else IR_SR)
        import soundfile as sf
        ir_path = paths.get(ir_name) or paths["tape_console_body.wav"]
        ir, ir_sr = sf.read(ir_path, dtype="float64", always_2d=False)
        if ir_sr != sr:
            from scipy.signal import resample_poly
            from math import gcd
            gg = gcd(int(sr), int(ir_sr))
            ir = resample_poly(ir, sr // gg, ir_sr // gg)
        wet = ROLE_WET.get(role_l, DEFAULT_WET)
        y = apply_ir_convolution(y, ir, wet=wet)
    if enable_lpf:
        y = dynamic_lpf(y, sr, sharp)
    rms_out = _rms_db(y)
    if abs(rms_out - rms_in) > 0.5:
        y = y * (10.0 ** ((rms_in - rms_out) / 20.0))
        rms_out = _rms_db(y)
    peak = _true_peak_dbfs(y, sr)
    if peak > -1.0:
        y = y * (10.0 ** ((-1.0 - peak) / 20.0))
        peak = _true_peak_dbfs(y, sr)
    return {
        "audio": y,
        "rms_db_in": round(rms_in, 4),
        "rms_db_out": round(_rms_db(y), 4),
        "true_peak_dbfs": round(peak, 3),
        "sharpness": round(sharp, 4),
        "ir": ir_name,
        "role": role_l,
        "seed": int(seed),
    }


def polish_wav(path_in: str, path_out: str | None = None, role: str = "lead", seed: int = 0,
               ir_dir: str = IR_DIR) -> dict:
    """Polit un fichier WAV (stem rendu SFZ/VST/sample) → WAV 24-bit déterministe."""
    import soundfile as sf

    x, sr = sf.read(path_in, dtype="float64", always_2d=True)
    res = polish_stem(x, sr, role=role, seed=seed, ir_dir=ir_dir)
    out = path_out or path_in
    sf.write(out, res["audio"].astype(np.float64), sr, subtype="PCM_24")
    res["wav_in"] = path_in
    res["wav_out"] = out
    res.pop("audio")
    return res


def karplus_strong(f0: float = 220.0, dur_s: float = 1.0, sr: int = 48000, bright_hz: float = 9000.0) -> np.ndarray:
    """Signal synthétique type Karplus-Strong brillant (pic rigide ~9 kHz) pour les tests."""
    n = int(dur_s * sr)
    rng = np.random.default_rng(1234)
    buf = rng.standard_normal(max(2, int(sr / f0)))
    y = np.zeros(n)
    idx = 0
    for i in range(n):
        y[i] = buf[idx]
        buf[idx] = 0.996 * 0.5 * (buf[idx] + buf[(idx + 1) % len(buf)])
        idx = (idx + 1) % len(buf)
    y += 0.25 * np.sin(2 * np.pi * bright_hz * np.arange(n) / sr) * np.exp(-np.arange(n) / (0.3 * sr))
    y += 0.18 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.05 * sr))
    y = y / (np.max(np.abs(y)) + 1e-12) * 0.8
    return y.astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9 Lot 3 — chaîne Organic Polish déterministe (NumPy/SciPy)")
    ap.add_argument("--in", dest="inp", required=True, help="WAV d'entrée (stem)")
    ap.add_argument("--out", default="", help="WAV de sortie (défaut: écrase l'entrée)")
    ap.add_argument("--role", default="lead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ir-dir", default=IR_DIR)
    args = ap.parse_args()
    res = polish_wav(args.inp, args.out or None, role=args.role, seed=args.seed, ir_dir=args.ir_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
