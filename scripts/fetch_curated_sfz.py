#!/usr/bin/env python3
"""Phase 9 Lot 2.4 — pack SFZ CC0 curaté de référence (téléchargement optionnel, vérifié SHA-256).

Couvre les 6 familles mélodiques minimales (spec §2.4) en complément des banques déjà
présentes (`headroom-piano`, `jRhodes3c`) : cordes (VSCO 2 CE, CC0), guitare/harpe
(Karoryfer/FreePats, CC0), vents/cuivres (VSCO 2 CE), basse acoustique/électrique.

Licences : uniquement CC0 / MIT / BSD (jamais de contenu GPL copié dans le dépôt).
Chaque pack est téléchargé, vérifié par checksum SHA-256, puis indexé dans `samples.db`
via `index_vst_presets` (sonde de référence + embedding + hygiène Phase 9).

Usage :
  python scripts/fetch_curated_sfz.py --dry-run          # liste le manifeste sans télécharger
  python scripts/fetch_curated_sfz.py --dest soundbanks/sfz --db samples.db
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import zipfile

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
for _p in (SCRIPTS_DIR, INDEX_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CURATED_SFZ_PACKS: list[dict[str, str]] = [
    {
        "id": "vsco2ce-strings",
        "family": "strings",
        "license": "CC0-1.0",
        "url": "https://example.invalid/vsco2ce-strings.tar.gz",
        "sha256": "",
        "note": "VSCO 2 Community Edition — cordes (ensemble/violon/violoncelle), CC0.",
    },
    {
        "id": "vsco2ce-winds-brass",
        "family": "woodwinds_brass",
        "license": "CC0-1.0",
        "url": "https://example.invalid/vsco2ce-winds-brass.tar.gz",
        "sha256": "",
        "note": "VSCO 2 CE — flûte & cuivres légers, CC0.",
    },
    {
        "id": "karoryfer-acoustic-guitar-harp",
        "family": "guitar_harp",
        "license": "CC0-1.0",
        "url": "https://example.invalid/karoryfer-guitar-harp.zip",
        "sha256": "",
        "note": "Karoryfer / FreePats — guitare acoustique & harpe (remplace gl.string), CC0.",
    },
    {
        "id": "freepats-bass",
        "family": "bass",
        "license": "CC0-1.0",
        "url": "https://example.invalid/freepats-bass.zip",
        "sha256": "",
        "note": "FreePats — basse électrique & acoustique (upright), CC0.",
    },
]


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: str, timeout_s: float = 60.0) -> None:
    import requests

    with requests.get(url, stream=True, timeout=timeout_s) as r:
        r.raise_for_status()
        with open(dst, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    fh.write(chunk)


def _extract(archive: str, dest_dir: str) -> list[str]:
    os.makedirs(dest_dir, exist_ok=True)
    out = []
    if archive.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest_dir)
            out = [os.path.join(dest_dir, n) for n in z.namelist()]
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest_dir)
            out = [os.path.join(dest_dir, n) for n in t.getnames()]
    return [p for p in out if p.lower().endswith(".sfz")]


def fetch_pack(pack: dict[str, str], dest_root: str, dry_run: bool = False) -> dict:
    """Télécharge + vérifie + extrait un pack du manifeste. `dry_run` ne touche pas au réseau."""
    entry = {"id": pack["id"], "license": pack["license"], "family": pack.get("family", ""), "status": "dry-run" if dry_run else "pending"}
    if dry_run:
        return entry
    if not pack.get("sha256"):
        entry["status"] = "skipped_no_checksum"
        entry["reason"] = "sha256 vide dans le manifeste : pack non épinglé, téléchargement refusé"
        return entry
    tmp = os.path.join(dest_root, ".download")
    os.makedirs(tmp, exist_ok=True)
    archive = os.path.join(tmp, pack["id"] + os.path.splitext(pack["url"])[1])
    try:
        _download(pack["url"], archive)
        digest = _sha256_file(archive)
        if digest != pack["sha256"]:
            entry["status"] = "checksum_mismatch"
            entry["sha256"] = digest
            return entry
        dest_dir = os.path.join(dest_root, pack["id"])
        sfzs = _extract(archive, dest_dir)
        entry.update({"status": "ok", "sha256": digest, "sfz_count": len(sfzs), "dest": dest_dir})
    except Exception as exc:
        entry["status"] = "error"
        entry["error"] = str(exc)[:200]
    finally:
        try:
            if os.path.isfile(archive):
                os.remove(archive)
        except Exception:
            pass
    return entry


def index_packs(dest_root: str, db_path: str) -> dict:
    """Indexe tous les .sfz téléchargés dans `samples.db` (sonde de référence + hygiène)."""
    from unified_indexer import init_db
    from index_vst_presets import index_sfz_bank, reindex_sfz_hygiene
    from synth_render import SynthEngine

    conn = init_db(db_path)
    engine = SynthEngine(prefer="auto")
    sfz_files: list[str] = []
    for dp, _dn, fns in os.walk(dest_root):
        sfz_files += [os.path.join(dp, f) for f in fns if f.lower().endswith(".sfz")]
    indexed = []
    for sfz_path in sorted(sfz_files):
        res = index_sfz_bank(conn, engine, sfz_path)
        if res:
            indexed.append(res["asset_id"])
    hygiene = reindex_sfz_hygiene(conn)
    conn.close()
    return {"indexed": indexed, "n_sfz_files": len(sfz_files), **hygiene}


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack SFZ CC0 curaté (Phase 9 Lot 2.4) — téléchargement vérifié SHA-256")
    ap.add_argument("--dest", default=os.path.join(ROOT, "soundbanks", "sfz"))
    ap.add_argument("--db", default=os.path.join(ROOT, "samples.db"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-index", action="store_true")
    args = ap.parse_args()
    results = [fetch_pack(p, args.dest, dry_run=args.dry_run) for p in CURATED_SFZ_PACKS]
    out = {"packs": results}
    if not args.dry_run and not args.no_index:
        out["index"] = index_packs(args.dest, args.db)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
