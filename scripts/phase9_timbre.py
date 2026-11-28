#!/usr/bin/env python3
"""Phase 9 (Lot 1 core) — métriques de couverture honnêtes, gate de fallback,
sous-buckets percussifs stricts, invariant de repitch et séparation de registre chords/pad.

Module pur (stdlib + NumPy optionnel), déterministe, sans I/O réseau :
  - `classify_track_timbre` / `coverage_metrics` / `evaluate_fallback_gate` :
    total_coverage_ratio, melodic_real_timbre_ratio, native_gl_fallback_ratio (spec §1.1) ;
  - `perc_bucket_for` / `bucket_allows_path` : sous-buckets closed_hihat / open_hihat /
    rim_perc strictement distincts (spec §1.3 — un `rim` ne reçoit jamais un sample `hat/`) ;
  - `repitch_violations` / `bass_floor_violations` / `median_pitch` : invariant dur
    |p - root_note| <= 5 st (tolérance 7) et plancher absolu MIDI 28 sur la basse (spec §1.4) ;
  - `bark24_from_notes` / `notes_bark_collision` / `separate_chords_pad_registers` :
    anti-collision spectrale chords/pad avec séparation de registre +12 st en open voicing
    (spec §1.5) ;
  - `soft_candidate_score` / `relaxation_tier_for` : scoring continu + paliers de relaxation
    0/1/2 (spec §1.2).

Câblé dans `audit_project_sources.sample_fallback_gate`, `palette_selector.py`,
`palette_builder.py`, `sample_fit_guard.py`, `strudel_to_score_ir.py` et `prod_server.py`.
"""
from __future__ import annotations

import math
import os
from typing import Any, Iterable

MELODIC_ROLES = ("chords", "pad", "arp", "counter", "lead")

ACOUSTIC_INTENT_TOKENS = (
    "piano", "rhodes", "epiano", "strings", "string", "violin", "cello", "viola",
    "guitar", "harp", "flute", "brass", "woodwind", "organic", "acoustic",
)

URBAN_PROFILES = ("trap_rap", "edm_club", "drill", "phonk", "hyperpop", "trap")

BASS_FLOOR_MIDI = 28
BASS_URBAN_REGISTER = (31, 43)
BASS_OPTIMAL_REGISTER = (33, 48)

REPITCH_MAX_ST = 5
REPITCH_TOL_ST = 7

MELODIC_SLOT_ROLES = ("chord_keys", "pad_atmosphere", "lead_melody")

PERC_SUBBUCKETS: dict[str, dict[str, Any]] = {
    "closed_hihat": {
        "midi": (42,),
        "symbols": ("hh", "chh", "hat", "closed_hat"),
        "allowed_dirs": ("hat", "hihat", "chh", "closed_hat"),
        "forbidden_dirs": ("open_hat", "ohh", "perc", "rim", "rimshot", "wood", "snap", "shaker", "conga"),
    },
    "open_hihat": {
        "midi": (46,),
        "symbols": ("oh", "ohh", "open_hat", "openhh"),
        "allowed_dirs": ("open_hat", "ohh", "hat", "hihat"),
        "forbidden_dirs": ("perc", "rim", "rimshot", "wood", "snap"),
        "min_decay_ms": 180.0,
    },
    "rim_perc": {
        "midi": (37, 39, 56, 75),
        "symbols": ("rim", "perc", "shaker", "conga", "snap", "wood", "tamb", "tom", "cowbell"),
        "allowed_dirs": ("perc", "rim", "rimshot", "wood", "snap", "shaker", "conga", "tamb", "tom", "cowbell"),
        "forbidden_dirs": ("hat", "hihat", "chh", "open_hat", "ohh"),
    },
}

BARK_EDGES_HZ = [
    20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0,
    1480.0, 1720.0, 2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0,
    7700.0, 9500.0, 12000.0, 20000.0,
]


def _norm_role(role: str) -> str:
    return str(role or "").strip().lower()


def classify_track_timbre(track: dict[str, Any]) -> str:
    """Classe timbrale réelle d'une piste : 'sfz' | 'vst' | 'sample' | 'gl_native' | 'other'."""
    st = _norm_role(str(track.get("source_type") or ""))
    if st == "sfz" or track.get("sfz_path"):
        return "sfz"
    if st in ("vst", "vst_rendered") or track.get("vst_preset_path"):
        return "vst"
    sp = str(track.get("sample_path") or track.get("filepath") or "")
    if st in ("sample", "loop", "project_sample") and sp:
        return "sample"
    if sp.lower().endswith(".sfz"):
        return "sfz"
    if st == "gridline_native" or str(track.get("plugin") or "").startswith("gl."):
        return "gl_native"
    if st in ("sample", "loop", "project_sample"):
        return "sample"
    return "other"


def _is_melodic_track(track: dict[str, Any], slot_for: dict[str, str] | None = None) -> bool:
    role = _norm_role(str(track.get("role") or ""))
    name = _norm_role(str(track.get("name") or ""))
    if role in MELODIC_ROLES or name in MELODIC_ROLES:
        return True
    mapping = slot_for or {}
    slot = mapping.get(role) or mapping.get(name) or role
    return slot in MELODIC_SLOT_ROLES


def coverage_metrics(
    tracks: Iterable[dict[str, Any]],
    intent: str = "",
    slot_for: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Métriques honnêtes de couverture (spec §1.1) sur l'ENSEMBLE des pistes (hors vocals)."""
    intent_low = str(intent or "").lower()
    acoustic_intent = any(tok in intent_low for tok in ACOUSTIC_INTENT_TOKENS)
    tracks = [t for t in (tracks or []) if isinstance(t, dict) and t.get("role") != "vocals"]
    n_total = len(tracks)
    classes = {str(t.get("name") or t.get("role") or f"t{i}"): classify_track_timbre(t)
               for i, t in enumerate(tracks)}
    real = {"sfz", "vst", "sample"}
    n_real = sum(1 for c in classes.values() if c in real)
    n_gl = sum(1 for c in classes.values() if c == "gl_native")
    melodic = [t for t in tracks if _is_melodic_track(t, slot_for)]
    n_mel = len(melodic)
    mel_classes = [classify_track_timbre(t) for t in melodic]
    n_mel_real = sum(1 for c in mel_classes if c in real)
    fallback_tracks: list[dict[str, Any]] = []
    for t, c in zip(tracks, (classes[str(t.get("name") or t.get("role") or f"t{i}")] for i, t in enumerate(tracks))):
        if c == "gl_native":
            melodic = _is_melodic_track(t, slot_for)
            reason = ("acoustic_intent_forced_to_gl_native"
                      if (melodic and acoustic_intent) else "gl_native_fallback")
            fallback_tracks.append({"track": t.get("name") or t.get("role"),
                                    "role": t.get("role"), "timbre_class": c, "reason": reason})
    return {
        "n_tracks_total": n_total,
        "n_real_timbre": n_real,
        "n_gl_native": n_gl,
        "n_melodic_tracks": n_mel,
        "n_melodic_real_timbre": n_mel_real,
        "total_coverage_ratio": round(n_real / n_total, 4) if n_total else 1.0,
        "melodic_real_timbre_ratio": round(n_mel_real / n_mel, 4) if n_mel else 1.0,
        "native_gl_fallback_ratio": round(n_gl / n_total, 4) if n_total else 0.0,
        "acoustic_intent": acoustic_intent,
        "fallback_tracks": fallback_tracks,
    }


def evaluate_fallback_gate(
    tracks: Iterable[dict[str, Any]],
    intent: str = "",
    melodic_samples_available: bool = False,
    sfz_on_disk: bool = False,
    vst_on_disk: bool = False,
    timbre_coherence_score: float | None = None,
    min_melodic_ratio: float = 0.50,
    warn_native_ratio: float = 0.25,
    slot_for: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Gate de fallback honnête (spec §1.1) : PASS / WARN / FAIL + métriques.

    FAIL si melodic_real_timbre_ratio < 0.50 alors que des samples/SFZ/VST sont disponibles ;
    WARN si native_gl_fallback_ratio > 0.25 (avec au moins un vrai timbre audio utilisé) ou
    timbre_coherence < 0.50.
    """
    m = coverage_metrics(tracks, intent=intent, slot_for=slot_for)
    reasons: list[str] = []
    available = bool(melodic_samples_available or sfz_on_disk or vst_on_disk)
    gate = "PASS"
    if m["n_melodic_tracks"] > 0 and m["melodic_real_timbre_ratio"] < min_melodic_ratio and available:
        gate = "FAIL"
        reasons.append(
            f"melodic_real_timbre_ratio={m['melodic_real_timbre_ratio']} < {min_melodic_ratio} "
            "avec samples/SFZ/VST disponibles"
        )
    if gate != "FAIL" and m["native_gl_fallback_ratio"] > warn_native_ratio and m["n_real_timbre"] > 0:
        gate = "WARN"
        reasons.append(f"native_gl_fallback_ratio={m['native_gl_fallback_ratio']} > {warn_native_ratio}")
    if timbre_coherence_score is not None and float(timbre_coherence_score) < 0.50 and gate == "PASS":
        gate = "WARN"
        reasons.append(f"timbre_coherence={float(timbre_coherence_score)} < 0.50")
    return {
        "gate": gate,
        "passed": gate != "FAIL",
        "reasons": reasons,
        **m,
    }


def perc_bucket_for(symbol_or_midi: Any) -> str | None:
    """Sous-bucket percussif strict depuis un symbole Strudel ou une note MIDI (spec §1.3)."""
    if symbol_or_midi is None:
        return None
    if isinstance(symbol_or_midi, (int, float)) and not isinstance(symbol_or_midi, bool):
        midi = int(symbol_or_midi)
        for bucket, spec in PERC_SUBBUCKETS.items():
            if midi in spec["midi"]:
                return bucket
        return None
    sym = str(symbol_or_midi).strip().lower()
    for bucket, spec in PERC_SUBBUCKETS.items():
        if sym in spec["symbols"]:
            return bucket
    if sym.isdigit():
        return perc_bucket_for(int(sym))
    return None


def bucket_allows_path(bucket: str | None, path: str, decay_ms: float | None = None) -> tuple[bool, str]:
    """Vérifie qu'un chemin de sample est autorisé pour le sous-bucket (spec §1.3).

    Règle dure : `rim_perc` (symbole `rim`/`perc`/MIDI 37,39,56,75) interdit strictement
    tout sample situé dans un dossier `hat/`/`hihat/`/`chh/`/`open_hat/`.
    """
    spec = PERC_SUBBUCKETS.get(str(bucket or ""))
    if spec is None:
        return True, "ok"
    norm = os.path.normpath(str(path or "")).replace("\\", "/").lower()
    parts = {p for p in norm.split("/") if p}
    base = os.path.basename(norm)
    forbidden = set(spec["forbidden_dirs"])
    bad = parts & forbidden
    if bad:
        return False, f"forbidden_dir({sorted(bad)[0]})"
    if any(d in base for d in forbidden):
        return False, f"forbidden_name_token({base})"
    allowed = set(spec["allowed_dirs"])
    if allowed and not (parts & allowed):
        if not any(a in base for a in allowed):
            return False, f"dir_not_allowed_for({bucket})"
    min_decay = spec.get("min_decay_ms")
    if min_decay is not None and decay_ms is not None and float(decay_ms) < float(min_decay):
        return False, f"decay_ms={decay_ms} < {min_decay} (open_hat trop court)"
    return True, "ok"


def repitch_violations(
    pitches: Iterable[int],
    root_note: int | None,
    max_st: int = REPITCH_MAX_ST,
    tol: int = REPITCH_TOL_ST,
) -> list[dict[str, Any]]:
    """Invariant dur de repitch (spec §1.4) : |p - root_note| <= max_st (tolérance absolue tol)."""
    if root_note is None:
        return []
    rn = int(root_note)
    out = []
    for p in pitches or []:
        try:
            d = int(p) - rn
        except (TypeError, ValueError):
            continue
        if abs(d) > max_st:
            out.append({"pitch": int(p), "root_note": rn, "delta_st": d,
                        "severity": "hard" if abs(d) > tol else "soft"})
    return out


def bass_floor_violations(pitches: Iterable[int], min_midi: int = BASS_FLOOR_MIDI) -> list[int]:
    """Plancher absolu de la basse : aucune note sous `min_midi` (MIDI 28 = E1, 41.2 Hz)."""
    return [int(p) for p in (pitches or []) if isinstance(p, (int, float)) and not isinstance(p, bool)
            and int(p) < min_midi]


def median_pitch(pitches: Iterable[int]) -> float | None:
    ps = sorted(int(p) for p in (pitches or []) if isinstance(p, (int, float)) and not isinstance(p, bool))
    if not ps:
        return None
    n = len(ps)
    mid = n // 2
    return float(ps[mid]) if n % 2 else (ps[mid - 1] + ps[mid]) / 2.0


def bass_register_for_profile(mix_profile: str | None) -> tuple[int, int]:
    """Registre 808 selon le profil : [31, 43] en urbain/électro (spec §1.4), [31, 48] sinon."""
    if _norm_role(str(mix_profile or "")) in URBAN_PROFILES:
        return BASS_URBAN_REGISTER
    return (31, 48)


def _hz_to_bark(f_hz: float) -> float:
    return 13.0 * math.atan(0.00076 * f_hz) + 3.5 * math.atan((f_hz / 7500.0) ** 2)


def _bark_band(f_hz: float) -> int:
    for i in range(len(BARK_EDGES_HZ) - 1):
        if BARK_EDGES_HZ[i] <= f_hz < BARK_EDGES_HZ[i + 1]:
            return i
    return len(BARK_EDGES_HZ) - 2


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def bark24_from_notes(notes: Iterable[int], harmonics: int = 4) -> list[float]:
    """Distribution Bark24 approximée depuis des notes MIDI (fondamentale + harmoniques)."""
    bark = [0.0] * (len(BARK_EDGES_HZ) - 1)
    for n in notes or []:
        try:
            f0 = midi_to_hz(float(n))
        except (TypeError, ValueError):
            continue
        for h in range(1, harmonics + 1):
            f = f0 * h
            if f >= BARK_EDGES_HZ[-1]:
                break
            bark[_bark_band(f)] += 1.0 / h
    s = sum(bark)
    if s > 0:
        bark = [b / s for b in bark]
    return bark


def notes_bark_collision(notes_a: Iterable[int], notes_b: Iterable[int]) -> float:
    """Chevauchement Bark24 entre deux ensembles de notes (1 = collision totale)."""
    a = bark24_from_notes(notes_a)
    b = bark24_from_notes(notes_b)
    denom = sum(max(x, y) for x, y in zip(a, b))
    if denom <= 0:
        return 0.0
    return round(sum(min(x, y) for x, y in zip(a, b)) / denom, 6)


def separate_chords_pad_registers(
    chords_notes: Iterable[int],
    pad_notes: Iterable[int],
    max_collision: float = 1.4,
    chords_median_range: tuple[int, int] = (50, 64),
) -> dict[str, Any]:
    """Séparation de registre chords/pad (spec §1.5) : si chords occupe le medium-bas
    (médiane MIDI dans [52, 64]), le pad monte d'une octave (+12 st) en open voicing
    (fondamentale basse supprimée si déjà jouée par chords)."""
    chords = [int(p) for p in (chords_notes or []) if isinstance(p, (int, float))]
    pad = [int(p) for p in (pad_notes or []) if isinstance(p, (int, float))]
    before = notes_bark_collision(chords, pad)
    med = median_pitch(chords)
    pad_adj = list(pad)
    transposed = False
    dropped_root = False
    if med is not None and chords_median_range[0] <= med <= chords_median_range[1] and pad:
        pad_adj = [p + 12 for p in pad]
        transposed = True
        if pad and chords and min(pad) <= max(chords):
            pad_adj = [p for p in pad_adj if p > max(chords)] or [p + 12 for p in pad]
            dropped_root = True
    after = notes_bark_collision(chords, pad_adj)
    return {
        "max_bark_collision_before": before,
        "max_bark_collision_after": after,
        "pad_transpose_st": 12 if transposed else 0,
        "pad_dropped_root": dropped_root,
        "pad_notes_adjusted": pad_adj,
        "ok": after <= max_collision,
    }


def soft_candidate_score(
    cand: dict[str, Any],
    role: str,
    intent_tokens: Iterable[str] = (),
    w_intent: float = 0.35,
    w_quality: float = 0.45,
    penalties: dict[str, float] | None = None,
) -> float:
    """Score continu d'un candidat (spec §1.2) : w_intent*S_intent + w_quality*S_audio
    - sum(lambda_k * penalty_k). Les défauts non bloquants (durée, centroïde, tag de genre)
    deviennent des pénalités au lieu de rejets durs."""
    intent_score = float(cand.get("intent_match") or cand.get("semantic_score") or 0.0)
    quality = float(cand.get("comfort_score") or cand.get("role_score") or 0.0)
    pen = sum(float((penalties or {}).get(k, 0.0)) * float(v) for k, v in (cand.get("_penalties") or {}).items())
    pen += float((penalties or {}).get("default", 0.0)) * 0.0
    return round(w_intent * intent_score + w_quality * quality - pen, 6)


def relaxation_tier_for(n_candidates: int, floor: int = 3) -> int:
    """Palier de relaxation (spec §1.2) : 0 strict si >= floor candidats, 1 élargi sinon."""
    return 0 if n_candidates >= floor else 1
