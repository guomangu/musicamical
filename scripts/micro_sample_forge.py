#!/usr/bin/env python3
"""Phase 9 Lot 6.3 — filet de sécurité génératif (OPT-IN, désactivé par défaut).

Uniquement si un rôle reste à 0 candidat local après la relaxation Palier 2 ET que le
flag `ENABLE_MICRO_SAMPLE_FORGE=1` est posé (défaut `0` : exécution rapide, 100 % CPU) :
génère un one-shot unique de 1-2 s déterministe (ex. rimshot bois sec, texture pad en D3),
le soumet à `timbre_pleasantness.evaluate_timbre_perceptual`, puis le met en cache
permanent dans `samples.db`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import numpy as np

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
for _p in (SCRIPTS_DIR, INDEX_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SR = 44100


def forge_enabled() -> bool:
    """Filet génératif activé UNIQUEMENT si ENABLE_MICRO_SAMPLE_FORGE=1 (défaut 0)."""
    return str(os.environ.get("ENABLE_MICRO_SAMPLE_FORGE", "0")).lower() in ("1", "true", "yes")


def forge_oneshot(role: str, seed: int = 0, sr: int = SR, dur_s: float = 1.5) -> np.ndarray:
    """One-shot déterministe par rôle : rimshot bois sec (burst bruité + decay rapide),
    kick 808 (sinus glissant 120->45 Hz), pad D3 (dents de scie désaccordées filtrées)."""
    n = int(dur_s * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(int(seed) * 7919 + abs(hash(role)) % 997)
    r = str(role or "").lower()
    if "rim" in r or "perc" in r:
        f0 = 1800.0 + (abs(hash(role)) % 400)
        sig = np.sin(2 * np.pi * f0 * t) * np.exp(-t / 0.018) + 0.6 * rng.standard_normal(n) * np.exp(-t / 0.006)
    elif "kick" in r or "808" in r or "bass" in r:
        f = 120.0 * np.exp(-t / 0.09) + 45.0
        sig = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.35)
        sig += 0.3 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.12)
    elif "pad" in r or "chords" in r:
        f0 = 146.83
        sig = sum((0.4 / h) * np.sin(2 * np.pi * f0 * h * t * (1 + 0.0015 * h)) for h in range(1, 5))
        sig *= 0.5 * (1 - np.exp(-t / 0.2)) * np.exp(-t / 1.1)
    else:
        sig = np.sin(2 * np.pi * 440.0 * t) * np.exp(-t / 0.25)
    sig = sig / (np.max(np.abs(sig)) + 1e-12) * 0.8
    return sig.astype(np.float64)


def maybe_forge(
    role: str,
    n_candidates: int,
    out_dir: str,
    db_path: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """No-op si le filet est désactivé (défaut) ou si le rôle a déjà des candidats."""
    if not forge_enabled():
        return {"forged": False, "reason": "disabled (ENABLE_MICRO_SAMPLE_FORGE=0)"}
    if n_candidates > 0:
        return {"forged": False, "reason": "candidates_available"}
    from timbre_pleasantness import evaluate_timbre_perceptual

    os.makedirs(out_dir, exist_ok=True)
    sig = forge_oneshot(role, seed=seed)
    wav_path = os.path.join(out_dir, f"forged_{role}_{seed}.wav")
    import soundfile as sf

    sf.write(wav_path, sig.astype(np.float32), SR, subtype="PCM_24")
    ev = evaluate_timbre_perceptual(wav_path, role=role)
    out: dict[str, Any] = {"forged": True, "wav": wav_path, "Q_timbre": ev["Q_timbre"],
                           "verdict": ev["verdict"], "role": role}
    if db_path:
        try:
            from unified_indexer import index_file, init_db

            conn = init_db(db_path)
            row = index_file(conn, wav_path)
            conn.close()
            out["asset_id"] = row.get("asset_id")
        except Exception as exc:
            out["index_error"] = str(exc)[:160]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9 Lot 6.3 — filet génératif one-shot (flag ENABLE_MICRO_SAMPLE_FORGE)")
    ap.add_argument("--role", default="perc")
    ap.add_argument("--n-candidates", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "samples", "forged"))
    ap.add_argument("--db", default=os.path.join(ROOT, "samples.db"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = maybe_forge(args.role, args.n_candidates, args.out_dir, db_path=args.db, seed=args.seed)
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
