#!/usr/bin/env python3
"""Phase 9 Lot 4 — audition perceptuelle réelle avant figement de la palette (spec §4.1/§4.3).

Pour chaque piste mélodique : extraire les 2 mesures les plus denses du `score_ir.json`,
rendre un extrait court (2-4 s) des Top-3 candidats (SFZ via `sfz_render`, synthé natif
`gl.*` via `synth_render.SynthEngine` builtin, ou one-shot WAV chargé tel quel), passer
chaque mini-rendu dans `timbre_pleasantness.evaluate_timbre_perceptual`, et disqualifier
automatiquement Q_timbre < 0.55 ou metallicity > 0.65 (basculant sur le candidat suivant de
la pyramide SFZ -> VST -> sample -> gl.* poli).

Cache SHA-256 (artifact_cache) : un mini-rendu identique n'est jamais re-rendu, l'audition
pr?-mix totale reste < 8 s sur un morceau de 10 pistes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any

import numpy as np

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
PROD_DIR = os.path.join(ROOT, "mcp-servers", "ai-studio-prod")
for _p in (SCRIPTS_DIR, INDEX_DIR, PROD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from timbre_pleasantness import (  # noqa: E402
    METALLICITY_MAX,
    Q_TIMBRE_MIN,
    evaluate_timbre_perceptual,
    perceptual_disqualify,
)

AUDITION_SR = 22050
DEFAULT_BARS = 2


def densest_two_bars(track_ir: dict[str, Any], bpb: int = 4, bars: int = DEFAULT_BARS) -> list[dict[str, Any]]:
    """Extrait les `bars` mesures les plus denses (plus de notes) d'une piste ScoreIR."""
    notes = [n for n in (track_ir.get("notes") or []) if isinstance(n, dict) and n.get("pitch") is not None]
    if not notes:
        return []
    counts: dict[int, int] = {}
    for n in notes:
        onset = float(n.get("grid_beat", n.get("start", 0.0)))
        b = int(onset // bpb)
        counts[b] = counts.get(b, 0) + 1
    best = sorted(counts, key=lambda b: counts[b], reverse=True)[:bars]
    lo = min(best) * bpb
    hi = (max(best) + bars) * bpb
    out = []
    for n in notes:
        onset = float(n.get("grid_beat", n.get("start", 0.0)))
        if lo <= onset < hi:
            m = dict(n)
            m["grid_beat"] = onset - lo
            out.append(m)
    out.sort(key=lambda n: float(n["grid_beat"]))
    return out


def render_candidate_excerpt(
    candidate: dict[str, Any],
    track_ir: dict[str, Any],
    bpm: float,
    role: str,
    cache_dir: str,
    seed: int = 0,
) -> dict[str, Any]:
    """Mini-rendu 2 mesures d'un candidat (SFZ / gl.* / WAV), mis en cache SHA-256."""
    from artifact_cache import sha256_bytes

    os.makedirs(cache_dir, exist_ok=True)
    spec = {
        "cand": {k: candidate.get(k) for k in ("asset_id", "source_type", "file_path", "plugin", "preset", "preset_name")},
        "role": role, "bpm": float(bpm), "seed": int(seed),
        "notes": [
            {"grid_beat": float(n.get("grid_beat", 0.0)), "duration_beats": float(n.get("duration_beats", n.get("length", 0.25))),
             "pitch": int(n.get("pitch", 60)), "velocity": int(n.get("velocity", 100))}
            for n in (track_ir.get("notes") or [])[:64]
        ],
    }
    key = sha256_bytes(json.dumps(spec, sort_keys=True, default=str).encode("utf-8"))
    wav_path = os.path.join(cache_dir, f"audition_{key[:16]}.wav")
    if os.path.isfile(wav_path):
        return {"wav_path": wav_path, "cache_hit": True, "cache_key": key}
    st = str(candidate.get("source_type") or "")
    fp = str(candidate.get("file_path") or candidate.get("sample_path") or "")
    audio: np.ndarray | None = None
    backend = "none"
    out_sr = AUDITION_SR
    if st == "sfz_instrument" or fp.lower().endswith(".sfz"):
        import sfz_render

        res = sfz_render.render_track_sfz(
            {"role": role, "notes": spec["notes"]}, fp or candidate.get("sfz_path", ""),
            bpm=bpm, total_beats=DEFAULT_BARS * 4.0, sample_rate=AUDITION_SR,
            tail_seconds=0.5, seed=seed, cache_dir=os.path.join(cache_dir, "sfz"))
        if res.get("ok"):
            import soundfile as sf

            audio, _sr = sf.read(res["wav_path"], dtype="float64", always_2d=False)
            out_sr = int(_sr)
            backend = "sfizz"
    elif st == "wav_sample" or fp.lower().endswith((".wav", ".flac")):
        try:
            import soundfile as sf

            audio, _sr = sf.read(fp, dtype="float64", always_2d=False)
            out_sr = int(_sr)
            backend = "wav"
        except Exception:
            audio = None
    else:
        try:
            from synth_render import SynthEngine

            notes = [(float(n["pitch"]), float(n["grid_beat"]) * 60.0 / float(bpm),
                      max(float(n["duration_beats"]), 0.05) * 60.0 / float(bpm), float(n["velocity"]))
                     for n in spec["notes"]]
            engine = SynthEngine(prefer="builtin")
            audio, backend = engine.render_preset_notes(
                notes, sr=AUDITION_SR,
                timbre=SynthEngine.default_timbre({"lead": "lead_melody", "chords": "chord_keys",
                                                    "pad": "pad_atmosphere", "bass": "bass_sub"}.get(role, "lead_melody")))
            backend = "builtin:" + backend
        except Exception:
            audio = None
    if audio is None:
        return {"wav_path": None, "cache_hit": False, "cache_key": key, "error": "render_failed", "backend": backend}
    import soundfile as sf

    mono = audio if np.asarray(audio).ndim == 1 else np.asarray(audio).mean(axis=1)
    sf.write(wav_path, np.asarray(mono, dtype=np.float32), out_sr)
    return {"wav_path": wav_path, "cache_hit": False, "cache_key": key, "backend": backend}


def audition_candidates(
    score_ir: dict[str, Any],
    candidates_by_role: dict[str, list[dict[str, Any]]],
    bpm: float = 128.0,
    bpb: int = 4,
    top_k: int = 3,
    mix_profile: str = "trap_rap",
    valence: float = -0.3,
    intent: str = "",
    cache_dir: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Auditionne les Top-3 candidats de chaque rôle mélodique et retourne le classement
    Q_timbre + les disqualifications chiffrées (`pleasantness_excluded` réel, spec §4.3)."""
    cache_dir = cache_dir or os.path.join(ROOT, ".cache", "perceptual_audition")
    sir_tracks = score_ir.get("tracks") or {}
    out: dict[str, Any] = {"roles": {}, "cache_dir": cache_dir, "top_k": top_k}
    for role, cands in (candidates_by_role or {}).items():
        sir_track = None
        for tn, tir in sir_tracks.items():
            if str((tir or {}).get("role") or tn).lower() == role.lower():
                sir_track = tir
                break
        if sir_track is None:
            sir_track = {"role": role, "notes": [
                {"grid_beat": i * 0.5, "duration_beats": 0.5, "pitch": 60 + (i % 5) * 3, "velocity": 90}
                for i in range(16)]}
        excerpt = densest_two_bars(sir_track, bpb=bpb, bars=DEFAULT_BARS)
        track_ir = {"role": role, "notes": excerpt}
        ranked = []
        excluded = []
        for cand in list(cands)[: max(1, int(top_k))]:
            rnd = render_candidate_excerpt(cand, track_ir, bpm, role, cache_dir, seed=seed)
            if not rnd.get("wav_path"):
                excluded.append({"candidate": cand.get("asset_id") or cand.get("file_path"),
                                 "reason": "render_failed"})
                continue
            ev = evaluate_timbre_perceptual(rnd["wav_path"], role=role, intent=intent,
                                            mix_profile=mix_profile, valence=valence)
            entry = {"candidate": cand.get("asset_id") or cand.get("file_path") or cand.get("plugin"),
                     "source_type": cand.get("source_type"), "Q_timbre": ev["Q_timbre"],
                     "metallicity": ev["descriptors"]["metallicity"],
                     "verdict": ev["verdict"], "cache_hit": rnd.get("cache_hit"),
                     "backend": rnd.get("backend")}
            disq = perceptual_disqualify(ev)
            if disq is not None:
                entry.update(disq)
                excluded.append(entry)
            ranked.append(entry)
        ranked.sort(key=lambda e: e["Q_timbre"], reverse=True)
        accepted = [e for e in ranked if e["verdict"] != "SWAP"]
        out["roles"][role] = {
            "selected": (accepted[0]["candidate"] if accepted else (ranked[0]["candidate"] if ranked else None)),
            "ranking": ranked,
            "pleasantness_excluded": excluded,
            "n_excluded": len(excluded),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9 Lot 4 — audition perceptuelle (mini-rendus 2 mesures, Top-3)")
    ap.add_argument("--project", required=True, help="dossier projet (score_ir.json + song_blueprint.json)")
    ap.add_argument("--candidates", default="", help="JSON {role: [candidats]} ; défaut: depuis samples.db par rôle")
    ap.add_argument("--bpm", type=float, default=128.0)
    ap.add_argument("--profile", default="trap_rap")
    ap.add_argument("--valence", type=float, default=-0.3)
    ap.add_argument("--intent", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()
    proj = os.path.abspath(args.project)
    with open(os.path.join(proj, "score_ir.json"), encoding="utf-8") as fh:
        score_ir = json.load(fh)
    if args.candidates:
        cands = json.loads(args.candidates)
    else:
        import sqlite3

        from unified_indexer import DEFAULT_DB_PATH, init_db

        conn = init_db(DEFAULT_DB_PATH)
        cands = {}
        for role in ("chord_keys", "pad_atmosphere", "lead_melody", "bass_sub"):
            cands[role] = [dict(r) for r in conn.execute(
                "SELECT * FROM sound_assets WHERE role_category IN ('keys','pad','lead','bass_808') LIMIT 3")]
        conn.close()
    res = audition_candidates(score_ir, cands, bpm=args.bpm, mix_profile=args.profile,
                              valence=args.valence, intent=args.intent,
                              cache_dir=args.cache_dir, seed=args.seed)
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
