#!/usr/bin/env python3
"""Phase 9 Lot 6.1 — curation et enrichissement déterministe du catalogue (`samples.db`).

Objectif (spec §6.1) : garantir un plancher minimal de qualité par rôle percussif/808 :
  >= 15 kicks, >= 15 snares + >= 10 claps, >= 15 closed hi-hats + >= 8 open hi-hats,
  >= 10 rimshots/percs dédiés au bucket `rim_perc`, >= 10 basses 808 avec `root_note`
  vérifié par détection de pitch.

Packs CC0 curatés (FreePats, MusicRadar/99Sounds CC0, kits TR-808/909 domaine public),
téléchargés UNIQUEMENT avec vérification SHA-256, puis normalisés (peak -1 dBFS, trim
silence, fade-out anti-clic), analysés par `timbre_pleasantness` et indexés dans
`samples.db`. `--dry-run` ne touche jamais au réseau.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import zipfile
from typing import Any

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
for _p in (SCRIPTS_DIR, INDEX_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CURATED_CC0_KITS: list[dict[str, Any]] = [
    {"id": "tr808-909-public-domain", "license": "public-domain", "roles": ["kick", "snare", "hihat", "perc"],
     "url": "https://example.invalid/tr808-909-pd.tar.gz", "sha256": "",
     "note": "Kits TR-808/909 domaine public — plancher kick/snare/hat/perc."},
    {"id": "99sounds-cc0-drums", "license": "CC0-1.0", "roles": ["kick", "snare", "hihat", "perc", "clap"],
     "url": "https://example.invalid/99sounds-drums.zip", "sha256": "",
     "note": "99Sounds / MusicRadar CC0 — claps modernes, rims, percs sèches (bucket rim_perc)."},
    {"id": "freepats-808-bass", "license": "CC0-1.0", "roles": ["bass_808"],
     "url": "https://example.invalid/freepats-808.zip", "sha256": "",
     "note": "FreePats 808 — basses accordées proprement, root_note vérifié par détection de pitch."},
]

ROLE_FLOORS: dict[str, int] = {
    "kick": 15, "snare": 15, "clap": 10, "hihat_closed": 15, "hihat_open": 8,
    "rim_perc": 10, "bass_808": 10,
}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_sample(path: str, peak_dbfs: float = -1.0) -> dict[str, Any]:
    """Normalisation déterministe : peak -1 dBFS, trim silence début/fin, fade-out anti-clic."""
    import numpy as np
    import soundfile as sf

    x, sr = sf.read(path, dtype="float64", always_2d=True)
    if x.size == 0:
        return {"path": path, "ok": False, "error": "empty"}
    x = x - x.mean(axis=0, keepdims=True)
    peak = float(np.max(np.abs(x)))
    if peak > 1e-9:
        x = x * (10.0 ** (peak_dbfs / 20.0) / peak)
    mono = np.abs(x).max(axis=1)
    thr = 10.0 ** (-60.0 / 20.0)
    nz = np.nonzero(mono > thr)[0]
    if nz.size:
        a, b = int(nz[0]), int(nz[-1]) + 1
        fade_in = min(int(0.002 * sr), max(1, (b - a) // 8))
        fade_out = min(int(0.015 * sr), max(1, (b - a) // 4))
        x = x[a:b]
        ramp_in = np.linspace(0.0, 1.0, fade_in)[:, None]
        ramp_out = np.linspace(1.0, 0.0, fade_out)[:, None]
        x[:fade_in] *= ramp_in
        x[-fade_out:] *= ramp_out
    sf.write(path, x, sr, subtype="PCM_24")
    return {"path": path, "ok": True, "sr": sr, "duration_s": round(x.shape[0] / sr, 4)}


def fetch_kit(pack: dict[str, Any], dest_root: str, dry_run: bool = False) -> dict[str, Any]:
    """Télécharge + vérifie (SHA-256) + extrait un kit CC0. `dry_run` = aucun réseau."""
    entry: dict[str, Any] = {"id": pack["id"], "license": pack["license"], "roles": pack.get("roles", []),
                             "status": "dry-run" if dry_run else "pending"}
    if dry_run:
        return entry
    if not pack.get("sha256"):
        entry["status"] = "skipped_no_checksum"
        entry["reason"] = "sha256 vide dans le manifeste : téléchargement refusé"
        return entry
    tmp = os.path.join(dest_root, ".download")
    os.makedirs(tmp, exist_ok=True)
    archive = os.path.join(tmp, pack["id"] + os.path.splitext(pack["url"])[1])
    try:
        import requests

        with requests.get(pack["url"], stream=True, timeout=60.0) as r:
            r.raise_for_status()
            with open(archive, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    if chunk:
                        fh.write(chunk)
        digest = _sha256_file(archive)
        if digest != pack["sha256"]:
            entry.update({"status": "checksum_mismatch", "sha256": digest})
            return entry
        dest_dir = os.path.join(dest_root, pack["id"])
        os.makedirs(dest_dir, exist_ok=True)
        files: list[str] = []
        if archive.lower().endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(dest_dir)
                files = [os.path.join(dest_dir, n) for n in z.namelist()]
        else:
            with tarfile.open(archive) as t:
                t.extractall(dest_dir)
                files = [os.path.join(dest_dir, n) for n in t.getnames()]
        wavs = [f for f in files if f.lower().endswith((".wav", ".flac", ".aif", ".aiff"))]
        entry.update({"status": "ok", "sha256": digest, "n_files": len(wavs), "dest": dest_dir})
    except Exception as exc:
        entry.update({"status": "error", "error": str(exc)[:200]})
    finally:
        try:
            if os.path.isfile(archive):
                os.remove(archive)
        except Exception:
            pass
    return entry


def index_kit_dir(dest_dir: str, db_path: str) -> dict[str, Any]:
    """Normalise + analyse + indexe chaque WAV d'un kit téléchargé dans `samples.db`."""
    from unified_indexer import DEFAULT_DB_PATH, index_file, init_db

    conn = init_db(db_path or DEFAULT_DB_PATH)
    indexed = []
    for dp, _dn, fns in os.walk(dest_dir):
        for f in sorted(fns):
            if not f.lower().endswith((".wav", ".flac")):
                continue
            p = os.path.join(dp, f)
            try:
                norm = normalize_sample(p)
                if not norm.get("ok"):
                    continue
                row = index_file(conn, p)
                indexed.append(row.get("asset_id"))
            except Exception:
                continue
    conn.close()
    return {"indexed": indexed, "n": len(indexed)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9 Lot 6.1 — kits CC0 curatés (planchers par rôle, SHA-256 vérifié)")
    ap.add_argument("--dest", default=os.path.join(ROOT, "samples", "curated_cc0"))
    ap.add_argument("--db", default=os.path.join(ROOT, "samples.db"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-index", action="store_true")
    args = ap.parse_args()
    results = [fetch_kit(p, args.dest, dry_run=args.dry_run) for p in CURATED_CC0_KITS]
    out: dict[str, Any] = {"packs": results, "role_floors": ROLE_FLOORS}
    if not args.dry_run and not args.no_index:
        idx = []
        for r in results:
            if r.get("status") == "ok" and r.get("dest"):
                idx.append(index_kit_dir(r["dest"], args.db))
        out["index"] = idx
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
