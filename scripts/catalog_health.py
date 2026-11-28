#!/usr/bin/env python3
"""Phase 9 Lot 6.2 — audit automatisé de santé du catalogue `samples.db`.

Signale immédiatement (spec §6.2) :
  - tout rôle tombant sous le seuil de sécurité (< 3 candidats valides) ;
  - tout `root_note` non mesuré sur une 808 (detected_midi_note absent) ;
  - tout dossier mal mappé (ex. `hat/` classé dans `perc`).

Exposé via `python scripts/catalog_coherence.py --strict-report [--db samples.db]`.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from typing import Any

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
for _p in (SCRIPTS_DIR, INDEX_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SAFETY_FLOOR = 3
PERC_ROLES = ("kick", "snare", "hihat", "perc")
ROLE_FLOORS: dict[str, int] = {
    "kick": 15, "snare": 15, "hihat": 15, "perc": 10, "bass_808": 10,
    "pad": 3, "keys": 3, "lead": 3, "fx": 3,
}


def catalog_health_audit(db_path: str | None = None, safety_floor: int = SAFETY_FLOOR) -> dict[str, Any]:
    """Audit de santé du catalogue : retours structurés + `ok` global."""
    db_path = db_path or os.path.join(ROOT, "samples.db")
    report: dict[str, Any] = {"db": db_path, "safety_floor": safety_floor, "ok": True}
    if not os.path.isfile(db_path):
        report["ok"] = False
        report["error"] = "db_missing"
        return report
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM sound_assets").fetchall()]
    except Exception as exc:
        report["ok"] = False
        report["error"] = str(exc)[:200]
        conn.close()
        return report
    by_role: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_role.setdefault(str(r.get("role_category") or ""), []).append(r)
    below_floor = {}
    for role, floor in ROLE_FLOORS.items():
        n = len(by_role.get(role, []))
        if n < safety_floor:
            below_floor[role] = {"n": n, "floor": safety_floor, "target": floor}
    report["roles_below_safety_floor"] = below_floor
    report["role_counts"] = {r: len(v) for r, v in sorted(by_role.items())}
    unmeasured_808 = []
    for r in by_role.get("bass_808", []):
        if r.get("detected_midi_note") is None and str(r.get("source_type")) == "wav_sample":
            unmeasured_808.append(r.get("asset_id") or r.get("file_path"))
    report["808_root_note_unmeasured"] = unmeasured_808
    bad_perc_mapping = []
    for r in by_role.get("perc", []):
        fp = str(r.get("file_path") or "").replace("\\", "/").lower()
        parts = {p for p in fp.split("/") if p}
        if parts & {"hat", "hihat", "chh", "open_hat", "ohh"}:
            bad_perc_mapping.append({"asset_id": r.get("asset_id"), "file_path": r.get("file_path")})
    report["perc_hat_misclassified"] = bad_perc_mapping
    report["ok"] = not (below_floor or unmeasured_808 or bad_perc_mapping)
    conn.close()
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9 Lot 6.2 — audit santé du catalogue samples.db")
    ap.add_argument("--db", default=os.path.join(ROOT, "samples.db"))
    ap.add_argument("--safety-floor", type=int, default=SAFETY_FLOOR)
    args = ap.parse_args()
    rep = catalog_health_audit(args.db, safety_floor=args.safety_floor)
    print(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
