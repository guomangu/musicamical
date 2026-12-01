#!/usr/bin/env python3
"""Extraction déterministe de vrais one-shots organiques (`mono_oneshot`) depuis les
banques SFZ locales (`headroom-piano`, `jRhodes3c`) et les boucles/pads du dossier `samples/`.

Chaque fichier extrait est normalisé à -18 LUFS (`audio_prep_pb.py`), poli (`timbre_polish.py`)
et validé par `audio_metrics.analyze_single_file(..., with_clap=False)` :
  - rôles tonals : `playable_chromatically == True` et `recommended_root_midi is not None` ;
  - rôles percussifs : `hard_reject == False`.

Usage :
  .venv/bin/python scripts/extract_oneshots_from_loops.py [--out-dir samples/oneshots]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
for _p in (SCRIPTS_DIR, INDEX_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audio_metrics import analyze_single_file  # noqa: E402
from audio_prep_pb import TARGET_LUFS, normalize_lufs  # noqa: E402
from timbre_polish import polish_stem  # noqa: E402


_NOTE_NAMES = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")


def _midi_label(midi: int) -> str:
    return f"{_NOTE_NAMES[int(midi) % 12]}{(int(midi) // 12) - 1}"


def _fade_edges(x: np.ndarray, sr: int, fade_in_ms: float = 4.0, fade_out_ms: float = 80.0) -> np.ndarray:
    y = x.copy()
    n = y.shape[0]
    fi = min(n // 4, max(1, int(round(fade_in_ms * sr / 1000.0))))
    fo = min(n // 2, max(1, int(round(fade_out_ms * sr / 1000.0))))
    if fi > 1:
        y[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float64)[:, None]
    if fo > 1:
        y[-fo:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float64))))[:, None]
    return y


def _save_and_verify(
    audio: np.ndarray,
    sr: int,
    out_path: str,
    *,
    role: str,
    require_chromatic: bool = True,
    seed: int = 17,
) -> dict[str, Any] | None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    x = x - x.mean(axis=0, keepdims=True)
    if float(np.max(np.abs(x))) < 1e-4:
        return None
    pol = polish_stem(x, sr, role=role, seed=seed)
    x = pol["audio"]
    try:
        x, _ = normalize_lufs(x.astype(np.float32), sr, TARGET_LUFS)
    except Exception:
        pk = float(np.max(np.abs(x)))
        if pk > 1e-6:
            x = x * (0.25 / pk)
    pk = float(np.max(np.abs(x)))
    if pk > 0.89:
        x = x * (0.89 / pk)
    sf.write(out_path, x.astype(np.float32), sr, subtype="PCM_24")
    entry, _ = analyze_single_file(out_path, with_clap=False)
    dsp = entry.get("dsp") or {}
    if entry.get("hard_reject"):
        os.remove(out_path)
        return None
    if require_chromatic:
        midi_root = dsp.get("midi_root")
        if (
            not dsp.get("playable_chromatically")
            or midi_root is None
            or int(midi_root) < 36
            or int(midi_root) > 84
            or str(dsp.get("sample_nature") or "") != "mono_oneshot"
        ):
            os.remove(out_path)
            return None
        # Vérification YIN indépendante pour bloquer les erreurs d'octave (+12/-12 st) d'indexation
        try:
            m_sig = x.mean(axis=1)
            n_win = min(len(m_sig), int(0.45 * sr))
            if n_win >= 512:
                f0_yin = librosa.yin(m_sig[:n_win], fmin=55.0, fmax=1200.0, sr=sr)
                f0_yin = f0_yin[np.isfinite(f0_yin) & (f0_yin > 55.0)]
                if len(f0_yin) >= 3:
                    yin_midi = 69.0 + 12.0 * float(np.log2(float(np.median(f0_yin)) / 440.0))
                    if abs(float(midi_root) - yin_midi) > 2.2:
                        os.remove(out_path)
                        return None
        except Exception:
            pass
        try:
            from stem_timbre_audit import audit_wav_naturalness
            ta = audit_wav_naturalness(out_path, role=role, require_stereo=False, source_name=os.path.basename(out_path))
            if not ta.get("passed"):
                os.remove(out_path)
                return None
        except Exception:
            pass
    return {
        "filepath": out_path,
        "role": role,
        "midi_root": dsp.get("midi_root"),
        "fine_tune_ct": dsp.get("recommended_fine_tune_ct", 0),
        "sample_nature": dsp.get("sample_nature"),
        "centroid_hz": dsp.get("spectral_centroid_hz"),
    }


def extract_sfz_notes(out_dir: str, sr: int = 44100) -> list[dict[str, Any]]:
    """Extrait des one-shots acoustiques multi-paliers depuis les banques SFZ headroom-piano.
    (Évite `_jRhodes-stereo-looped.sfz`, trop pauvre/orgue années 80 à 3 harmoniques.)"""
    from sfz_render import python_sfz_available, render_track_sfz_python

    specs = [
        ("piano", "headroom_piano", os.path.join(ROOT, "soundbanks/sfz/headroom-piano/Headroom Piano Clean.sfz"),
         (48, 52, 55, 57, 60, 64, 67, 72), 1.6, "chords"),
        ("piano", "intimate_piano", os.path.join(ROOT, "soundbanks/sfz/headroom-piano/Intimate Piano.sfz"),
         (48, 53, 57, 60, 64, 67), 1.6, "chords"),
    ]
    extracted: list[dict[str, Any]] = []
    for sub, prefix, sfz_path, midis, dur_beats, role in specs:
        if not python_sfz_available(sfz_path):
            continue
        for m in midis:
            dst = os.path.join(out_dir, sub, f"{prefix}_{_midi_label(m)}.wav")
            res = render_track_sfz_python(
                {"role": role, "notes": [{"grid_beat": 0.0, "duration_beats": dur_beats, "pitch": m, "velocity": 84}]},
                sfz_path,
                bpm=120.0,
                total_beats=dur_beats + 0.8,
                sample_rate=sr,
                tail_seconds=0.4,
                seed=m,
                apply_polish=False,
            )
            if not res.get("ok"):
                continue
            y, y_sr = sf.read(res["wav_path"], dtype="float64", always_2d=True)
            # Trim tail silence cleanly
            mono = np.max(np.abs(y), axis=1)
            nz = np.where(mono > 1e-4)[0]
            if len(nz) > int(0.3 * y_sr):
                y = y[nz[0]:min(len(y), nz[-1] + int(0.05 * y_sr))]
                y = _fade_edges(y, y_sr, fade_in_ms=2.0, fade_out_ms=120.0)
                meta = _save_and_verify(y, y_sr, dst, role=role, require_chromatic=True, seed=m)
                if meta and abs(int(meta.get("midi_root") or -999) - m) <= 1:
                    extracted.append(meta)
                elif meta and os.path.isfile(dst):
                    os.remove(dst)
    return extracted


def extract_loop_note_slices(
    src_paths: list[str],
    out_subdir: str,
    role: str,
    *,
    min_dur_s: float = 0.42,
    max_dur_s: float = 1.6,
    max_per_file: int = 3,
    lpf_hz: float | None = None,
) -> list[dict[str, Any]]:
    """Détecte les attaques isolées dans une boucle acoustique/piano et extrait des one-shots purs."""
    extracted: list[dict[str, Any]] = []
    for fp in sorted(src_paths):
        if not os.path.isfile(fp):
            continue
        y, sr = sf.read(fp, dtype="float64", always_2d=True)
        if y.shape[1] == 1:
            if str(role or "").lower() in ("guitar", "piano", "chords", "keys", "pluck", "pad"):
                continue
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        if str(role or "").lower() in ("guitar", "piano", "chords", "keys", "pluck", "pad"):
            _den_lr = float(np.sqrt(np.sum(y[:, 0] ** 2) * np.sum(y[:, 1] ** 2)))
            if _den_lr > 1e-12 and (float(np.sum(y[:, 0] * y[:, 1])) / _den_lr) > 0.992:
                continue
        mono = y.mean(axis=1)
        onsets = librosa.onset.onset_detect(y=mono, sr=sr, units="samples", backtrack=True, delta=0.075)
        if len(onsets) == 0:
            onsets = np.array([0])
        bounds = list(onsets) + [len(mono)]
        stem = os.path.splitext(os.path.basename(fp))[0]
        stem_clean = "".join(c if c.isalnum() else "_" for c in stem).strip("_")[:36]
        # Privilégier les notes tenues les plus longues (0.5..1.8 s) plutôt que les premiers micro-chops
        candidates: list[tuple[int, int, int]] = []
        for i in range(len(bounds) - 1):
            s0 = int(bounds[i])
            s1 = min(int(bounds[i + 1]) - int(0.015 * sr), s0 + int(max_dur_s * sr))
            if (s1 - s0) >= int(min_dur_s * sr):
                candidates.append((s1 - s0, i, s0))
        candidates.sort(key=lambda t: (-t[0], t[1]))
        kept = 0
        for dur_samp, i, s0 in candidates:
            if kept >= max_per_file:
                break
            s1 = s0 + dur_samp
            seg = y[s0:s1].copy()
            if lpf_hz and lpf_hz < sr * 0.45:
                sos = butter(2, float(lpf_hz) / (0.5 * sr), btype="low", output="sos")
                seg = sosfiltfilt(sos, seg, axis=0)
            seg = _fade_edges(seg, sr, fade_in_ms=3.0, fade_out_ms=110.0)
            dst = os.path.join(out_subdir, f"{stem_clean}_slice{i + 1}.wav")
            meta = _save_and_verify(seg, sr, dst, role=role, require_chromatic=True, seed=100 + i)
            if meta:
                extracted.append(meta)
                kept += 1
    return extracted


def extract_pad_segments(src_paths: list[str], out_subdir: str) -> list[dict[str, Any]]:
    """Extrait des nappes douces monophoniques ou convertit une note Rhodes soutenue en pad chaud."""
    extracted: list[dict[str, Any]] = []
    # 1) Essayer d'extraire des fenêtres stables depuis les pads existants (avec LPF 3.8 kHz)
    for fp in sorted(src_paths):
        if not os.path.isfile(fp):
            continue
        y, sr = sf.read(fp, dtype="float64", always_2d=True)
        if y.shape[1] == 1:
            if str(role or "").lower() in ("guitar", "piano", "chords", "keys", "pluck", "pad"):
                continue
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        if str(role or "").lower() in ("guitar", "piano", "chords", "keys", "pluck", "pad"):
            _den_lr = float(np.sqrt(np.sum(y[:, 0] ** 2) * np.sum(y[:, 1] ** 2)))
            if _den_lr > 1e-12 and (float(np.sum(y[:, 0] * y[:, 1])) / _den_lr) > 0.992:
                continue
        dur = y.shape[0] / sr
        if dur < 2.5:
            continue
        sos = butter(2, min(3800.0, sr * 0.42) / (0.5 * sr), btype="low", output="sos")
        stem = "".join(c if c.isalnum() else "_" for c in os.path.splitext(os.path.basename(fp))[0]).strip("_")[:34]
        win_n = int(min(3.2, max(2.2, dur * 0.4)) * sr)
        for off_frac in (0.15, 0.45):
            s0 = int(y.shape[0] * off_frac)
            if s0 + win_n > y.shape[0]:
                continue
            seg = sosfiltfilt(sos, y[s0:s0 + win_n].copy(), axis=0)
            seg = _fade_edges(seg, sr, fade_in_ms=180.0, fade_out_ms=420.0)
            dst = os.path.join(out_subdir, f"{stem}_pad{int(off_frac*100)}.wav")
            meta = _save_and_verify(seg, sr, dst, role="pad", require_chromatic=True, seed=300 + int(off_frac * 100))
            if meta:
                extracted.append(meta)
                break

    # 2) Créer aussi des pads atmosphériques organiques depuis Headroom Intimate Piano uniquement
    #    (attaque lente 260 ms + LPF 2.4 kHz + micro-IR console/bois -> zéro orgue 80s jRhodes !)
    from sfz_render import python_sfz_available, render_track_sfz_python
    pad_sources = [
        ("headroom_felt_pad", os.path.join(ROOT, "soundbanks/sfz/headroom-piano/Intimate Piano.sfz"), (48, 55, 60)),
    ]
    for prefix, sfz_p, midis in pad_sources:
        if not python_sfz_available(sfz_p):
            continue
        for m in midis:
            res = render_track_sfz_python(
                {"role": "pad", "notes": [{"grid_beat": 0.0, "duration_beats": 5.0, "pitch": m, "velocity": 68}]},
                sfz_p, bpm=120.0, total_beats=6.0, sample_rate=44100, tail_seconds=0.8, seed=m, apply_polish=False,
            )
            if not res.get("ok"):
                continue
            y, sr = sf.read(res["wav_path"], dtype="float64", always_2d=True)
            sos = butter(2, 2400.0 / (0.5 * sr), btype="low", output="sos")
            seg = sosfiltfilt(sos, y[:int(3.2 * sr)].copy(), axis=0)
            seg = _fade_edges(seg, sr, fade_in_ms=260.0, fade_out_ms=520.0)
            dst = os.path.join(out_subdir, f"{prefix}_{_midi_label(m)}.wav")
            meta = _save_and_verify(seg, sr, dst, role="pad", require_chromatic=True, seed=400 + m)
            if meta and abs(int(meta.get("midi_root") or -999) - m) <= 1:
                extracted.append(meta)
            elif meta and os.path.isfile(dst):
                os.remove(dst)
    return extracted


def extract_organic_perc(out_subdir: str) -> list[dict[str, Any]]:
    """Extrait / prépare des percussions courtes propres dans `samples/oneshots/perc/`."""
    extracted: list[dict[str, Any]] = []
    # 1) Polir MZ Perc [Plugg].wav avec micro-IR bois intime pour dépasser le plancher d'enveloppe 40 ms
    plugg = os.path.join(ROOT, "samples", "perc", "MZ Perc [Plugg].wav")
    if os.path.isfile(plugg):
        y, sr = sf.read(plugg, dtype="float64", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        pad = np.zeros((int(0.14 * sr), 2), dtype=np.float64)
        n_copy = min(y.shape[0], pad.shape[0])
        pad[:n_copy] = y[:n_copy]
        pad = _fade_edges(pad, sr, fade_in_ms=1.0, fade_out_ms=35.0)
        dst = os.path.join(out_subdir, "perc_wood_plugg.wav")
        meta = _save_and_verify(pad, sr, dst, role="perc", require_chromatic=False, seed=501)
        if meta:
            extracted.append(meta)
    # 2) Créer un rim/clap organique sec filtré depuis boring_clap + bois (évite hat/ sur perc)
    clap = os.path.join(ROOT, "samples", "clap", "nm_-_boring_clap_clean.wav")
    if os.path.isfile(clap):
        y, sr = sf.read(clap, dtype="float64", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        seg = y[:min(y.shape[0], int(0.16 * sr))].copy()
        sos = butter(2, [450.0 / (0.5 * sr), 5500.0 / (0.5 * sr)], btype="bandpass", output="sos")
        seg = sosfiltfilt(sos, seg, axis=0)
        seg = _fade_edges(seg, sr, fade_in_ms=1.0, fade_out_ms=45.0)
        dst = os.path.join(out_subdir, "rim_dry_snap.wav")
        meta = _save_and_verify(seg, sr, dst, role="perc", require_chromatic=False, seed=502)
        if meta:
            extracted.append(meta)
    return extracted


def run_extraction(out_dir: str) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    sfz_notes = extract_sfz_notes(out_dir)
    guitar_notes = extract_loop_note_slices(
        glob.glob(os.path.join(ROOT, "samples", "guitar", "*.wav")),
        os.path.join(out_dir, "guitar"),
        role="pluck",
        min_dur_s=0.22,
        max_dur_s=1.80,
        max_per_file=5,
    )
    piano_notes = extract_loop_note_slices(
        sorted(p for p in glob.glob(os.path.join(ROOT, "samples", "piano", "*.wav")) if "chord" not in os.path.basename(p).lower()),
        os.path.join(out_dir, "piano"),
        role="chords",
        min_dur_s=0.40,
        max_dur_s=1.80,
        max_per_file=4,
    )
    pad_notes = extract_pad_segments(
        glob.glob(os.path.join(ROOT, "samples", "synth", "*.wav"))
        + glob.glob(os.path.join(ROOT, "samples", "Pads (1 shot)", "*.wav")),
        os.path.join(out_dir, "pad"),
    )
    perc_notes = extract_organic_perc(os.path.join(out_dir, "perc"))
    all_items = sfz_notes + guitar_notes + piano_notes + pad_notes + perc_notes
    return {
        "out_dir": out_dir,
        "counts": {
            "sfz_oneshots": len(sfz_notes),
            "guitar_oneshots": len(guitar_notes),
            "piano_loop_oneshots": len(piano_notes),
            "pad_oneshots": len(pad_notes),
            "perc_oneshots": len(perc_notes),
            "total": len(all_items),
        },
        "items": all_items,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Extrait et valide des one-shots organiques depuis SFZ + samples/")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "samples", "oneshots"))
    args = ap.parse_args()
    rep = run_extraction(os.path.abspath(os.path.expanduser(args.out_dir)))
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
