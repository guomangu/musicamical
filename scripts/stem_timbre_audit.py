#!/usr/bin/env python3
"""
Objectif Audio Naturalness & Anti-80s Timbre Gate (`stem_timbre_audit.py`).

Détecte sur un one-shot ou un stem rendu (`probe_stems/*.wav`) les signatures physiques
des sons synthétiques / « jeux vidéo années 80 » qui passaient à travers les audits LUFS/tuning :
  1. `flat_80s_organ_timbre` / `chiptune_sparse_harmonics` : peu d'harmoniques (`<= 3` pics notables)
     combiné à un déclin plat (`decay < 3.0 dB` sur 500 ms) et une attaque molle (orgue FM / NES).
  2. `varispeed_short_blip` / `odd3_pinched_toy` : piano/guitare accéléré par varispeed (+12 st),
     corps court (`eff_dur < 0.50 s` sur lead/chords) et 3e harmonique pincée (`3*f0 / f0 > -4.5 dB`).
  3. `stereo_collapsed` : image stéréo écrasée en mono strict (`lr_corr > 0.992`) sur un rôle
     harmonique (`chords`, `pad`, `arp`, `counter`).
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import soundfile as sf

STEREO_ROLES = frozenset({"chords", "pad", "arp", "counter", "keys", "harmony", "strings"})
ORGAN_CHECK_ROLES = frozenset({"arp", "counter", "chords", "keys", "pluck", "lead", "melody"})
DECAY_BODY_ROLES = frozenset({"lead", "melody", "chords", "pad", "keys", "guitar"})


def _load_audio(wav_or_path: str | np.ndarray, sr: int | None = None) -> tuple[np.ndarray, int]:
    if isinstance(wav_or_path, str):
        y, file_sr = sf.read(wav_or_path, dtype="float64", always_2d=True)
        return y, int(file_sr)
    arr = np.asarray(wav_or_path, dtype="float64")
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    return arr, int(sr or 44100)


def _active_segment(mono: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    pk = float(np.max(np.abs(mono))) if mono.size else 0.0
    if pk < 1e-6:
        return mono, 0.0
    nz = np.where(np.abs(mono) > pk * 10.0 ** (-30.0 / 20.0))[0]
    if len(nz) < 64:
        return mono, 0.0
    i0, i1 = int(nz[0]), int(nz[-1]) + 1
    return mono[i0:i1], round((i1 - i0) / float(sr), 4)


def audit_wav_naturalness(
    wav_or_path: str | np.ndarray,
    sr: int | None = None,
    *,
    role: str = "lead",
    require_stereo: bool | None = None,
    source_name: str = "",
) -> dict[str, Any]:
    """Analyse la naturalité acoustique d'un WAV (one-shot ou stem rendu)."""
    y, eff_sr = _load_audio(wav_or_path, sr)
    rl = str(role or "lead").lower()
    is_drum = any(k in rl for k in ("kick", "snare", "clap", "hat", "perc", "rim", "drum"))
    is_bass = any(k in rl for k in ("bass", "808", "sub"))
    if is_drum or is_bass:
        return {
            "passed": True,
            "naturalness_score": 1.0,
            "issues": [],
            "metrics": {"role": rl, "skipped": True},
        }

    mono = y.mean(axis=1)
    seg, eff_dur_s = _active_segment(mono, eff_sr)
    if seg.size < 256:
        return {
            "passed": False,
            "naturalness_score": 0.0,
            "issues": ["silent_stem"],
            "metrics": {"eff_dur_s": 0.0},
        }

    # Corrélation stéréo L/R sur la partie active
    if y.shape[1] >= 2:
        l, r = y[:, 0], y[:, 1]
        denom = float(np.sqrt(np.sum(l * l) * np.sum(r * r)))
        lr_corr = float(np.sum(l * r) / denom) if denom > 1e-12 else 1.0
    else:
        lr_corr = 1.0

    # Temps d'attaque et déclin d'amplitude (dB) après attaque
    abs_seg = np.abs(seg)
    pk_idx = int(np.argmax(abs_seg))
    attack_ms = round(1000.0 * pk_idx / float(eff_sr), 2)
    n_120 = min(seg.size, int(0.12 * eff_sr))
    s_300 = min(seg.size, int(0.30 * eff_sr))
    s_800 = min(seg.size, int(0.80 * eff_sr))
    rms_head = 20.0 * float(np.log10(max(float(np.sqrt(np.mean(seg[:n_120] ** 2))), 1e-9)))
    decay_drop_db = 0.0
    if s_800 - s_300 > int(0.10 * eff_sr):
        rms_tail = 20.0 * float(np.log10(max(float(np.sqrt(np.mean(seg[s_300:s_800] ** 2))), 1e-9)))
        decay_drop_db = round(rms_head - rms_tail, 2)

    # Spectre sur la fenêtre d'attaque/corps (max 0.5 s)
    spec_n = min(seg.size, int(0.50 * eff_sr))
    win = np.hanning(spec_n)
    S = np.abs(np.fft.rfft(seg[:spec_n] * win))
    freqs = np.fft.rfftfreq(spec_n, 1.0 / eff_sr)
    pw = S * S + 1e-18
    tot_pw = float(pw.sum())
    centroid_hz = round(float(np.sum(freqs * pw) / max(tot_pw, 1e-18)), 1)
    hi_2k_ratio = round(float(pw[freqs >= 2000.0].sum() / max(tot_pw, 1e-18)), 4)

    # Pics harmoniques distincts dans [75 Hz, 6000 Hz] à -24 dB du max
    valid = (freqs >= 75.0) & (freqs <= 6000.0)
    S_max = float(S[valid].max()) if np.any(valid) else 1e-9
    order = np.argsort(S)[::-1]
    peaks_hz: list[tuple[float, float]] = []
    for k in order:
        f = float(freqs[k])
        if not (75.0 <= f <= 6000.0):
            continue
        db = 20.0 * float(np.log10(max(float(S[k]), 1e-12) / max(S_max, 1e-12)))
        if db < -24.0:
            break
        if all(abs(f - pf) > 35.0 for pf, _ in peaks_hz):
            peaks_hz.append((f, db))
        if len(peaks_hz) >= 12:
            break
    n_rich_partials = len(peaks_hz)

    # Détection d'harmonique impaire 3*f0 trop forte (« timbre pincé / varispeed jouet »)
    f0 = min((pf for pf, pdb in peaks_hz if pdb > -8.0), default=0.0)
    odd3_over_f0_db = -60.0
    if f0 >= 90.0:
        band_f0 = (freqs >= 0.92 * f0) & (freqs <= 1.08 * f0)
        band_3f0 = (freqs >= 2.85 * f0) & (freqs <= 3.15 * f0)
        if np.any(band_f0) and np.any(band_3f0):
            e_f0 = float(S[band_f0].max())
            e_3f0 = float(S[band_3f0].max())
            odd3_over_f0_db = round(20.0 * float(np.log10(max(e_3f0, 1e-12) / max(e_f0, 1e-12))), 2)

    issues: list[str] = []
    penalty = 0.0

    # Signature 1 : Orgue / cloche FM années 80 (peu d'harmoniques + déclin plat sans vrai transient)
    # Ou oscillateur chiptune/carré pauvre avec contenu aigu numérique disproportionné (jamais un son chaud grave)
    is_organ_role = any(k in rl for k in ORGAN_CHECK_ROLES) and "pad" not in rl
    if is_organ_role and n_rich_partials <= 3 and eff_dur_s >= 0.70 and decay_drop_db < 3.2:
        issues.append("flat_80s_organ_timbre")
        penalty += 0.45
    elif is_organ_role and n_rich_partials <= 3 and hi_2k_ratio > 0.12 and decay_drop_db < 4.5:
        issues.append("chiptune_sparse_harmonics")
        penalty += 0.40

    # Signature 2 : Piano / guitare écrasé par varispeed (+12 st) -> corps bref & 3e harmonique pincée
    is_body_role = any(k in rl for k in DECAY_BODY_ROLES)
    if eff_dur_s < 0.48 and any(k in rl for k in ("lead", "chords", "pad", "keys")):
        issues.append("varispeed_short_blip")
        penalty += 0.35
    if is_body_role and odd3_over_f0_db > -4.5 and (centroid_hz > 720.0 or attack_ms < 5.0):
        issues.append("odd3_pinched_toy")
        penalty += 0.30

    # Signature 3 : Collapsus stéréo complet
    need_st = bool(require_stereo) if require_stereo is not None else any(k in rl for k in STEREO_ROLES)
    if need_st and lr_corr > 0.992:
        issues.append("stereo_collapsed")
        penalty += 0.25

    if "jrhodes" in str(source_name).lower():
        issues.append("synthetic_jrhodes_soundfont")
        penalty = max(penalty, 0.45)

    score = round(max(0.0, 1.0 - penalty), 3)
    blocking = [i for i in issues if i in ("flat_80s_organ_timbre", "chiptune_sparse_harmonics", "varispeed_short_blip", "synthetic_jrhodes_soundfont")]
    return {
        "passed": len(blocking) == 0 and score >= 0.60,
        "naturalness_score": score,
        "issues": issues,
        "metrics": {
            "role": rl,
            "eff_dur_s": eff_dur_s,
            "attack_ms": attack_ms,
            "decay_drop_db": decay_drop_db,
            "n_rich_partials": n_rich_partials,
            "centroid_hz": centroid_hz,
            "hi_2k_ratio": hi_2k_ratio,
            "odd3_over_f0_db": odd3_over_f0_db,
            "lr_corr": round(lr_corr, 4),
        },
    }


def audit_probe_stems_dir(
    stems_dir: str,
    blueprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audite tous les stems numérotés de `probe_stems/` en < 100 ms (Zéro PyTorch)."""
    from math_mix_solver import _extract_stem_track_name

    role_map: dict[str, str] = {}
    name_map: dict[str, str] = {}
    for tr in (blueprint or {}).get("tracks") or []:
        if isinstance(tr, dict) and tr.get("name"):
            key = str(tr["name"]).lower()
            role_map[key] = str(tr.get("role") or tr["name"])
            src = tr.get("sfz_path") or tr.get("sample_path") or tr.get("plugin") or ""
            name_map[key] = os.path.basename(str(src))

    stems_out: dict[str, dict[str, Any]] = {}
    bad_tracks: list[str] = []
    if not os.path.isdir(stems_dir):
        return {"passed": True, "n_stems": 0, "n_issues": 0, "blocking_tracks": [], "stems": {}}

    for fn in sorted(os.listdir(stems_dir)):
        if not fn.lower().endswith((".wav", ".flac", ".ogg")):
            continue
        tname = _extract_stem_track_name(fn)
        if not tname:
            continue
        fp = os.path.join(stems_dir, fn)
        try:
            _y_chk, _ = _load_audio(fp)
            if _y_chk.size == 0 or float(np.max(np.abs(_y_chk))) < 1e-3:
                stems_out[tname] = {"passed": True, "naturalness_score": 1.0, "issues": [], "metrics": {"skipped": True}}
                continue
        except Exception:
            pass
        role_hint = role_map.get(tname) or tname
        if tname in ("pad", "arp", "chords"):
            role_hint = tname
        res = audit_wav_naturalness(
            fp,
            role=role_hint,
            require_stereo=(tname in ("chords", "pad", "arp")),
            source_name=name_map.get(tname, ""),
        )
        stems_out[tname] = res
        if not res.get("passed"):
            bad_tracks.append(tname)

    return {
        "passed": len(bad_tracks) == 0,
        "n_stems": len(stems_out),
        "n_issues": sum(len(v.get("issues") or []) for v in stems_out.values()),
        "blocking_tracks": bad_tracks,
        "stems": stems_out,
    }


def audit_score_expressiveness(notes_by_track: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Détecte les motifs MIDI mécaniques/chiptune (arpèges aigus rapides, lead sans respiration)."""
    issues: list[dict[str, Any]] = []
    for tname, notes in (notes_by_track or {}).items():
        if not notes:
            continue
        tl = str(tname).lower()
        pitches = sorted(int(n.get("pitch", 60)) for n in notes if n.get("pitch") is not None)
        vels = [int(n.get("velocity", 80)) for n in notes if n.get("velocity") is not None]
        if not pitches:
            continue
        if any(k in tl for k in ("arp", "counter")):
            hi_ratio = sum(1 for p in pitches if p >= 72) / float(len(pitches))
            if hi_ratio > 0.30:
                issues.append({
                    "track": tname,
                    "code": "arp_high_chiptune_register",
                    "hi_ratio": round(hi_ratio, 3),
                    "advice": "Transposer -1 octave ou filtrer <= 4.5 kHz pour éviter l'effet arpège 80s.",
                })
        if any(k in tl for k in ("lead", "melody")):
            if len(notes) >= 16 and len(vels) >= 8 and float(np.std(vels)) < 2.0:
                issues.append({
                    "track": tname,
                    "code": "lead_flat_velocity",
                    "vel_std": round(float(np.std(vels)), 2),
                    "advice": "Varier les vélocités (phrasing) pour éviter le jeu robotique.",
                })
    return {"passed": len(issues) == 0, "issues": issues}
