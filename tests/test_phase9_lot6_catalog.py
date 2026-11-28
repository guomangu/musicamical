#!/usr/bin/env python3
"""Phase 9 Lot 6 — tests d'acceptation : enrichissement CC0 curaté (manifeste checksumé,
dry-run sans réseau), audit santé du catalogue (`catalog_coherence.py --strict-report`),
filet génératif derrière ENABLE_MICRO_SAMPLE_FORGE=0 (no-op par défaut)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
for _p in (SCRIPTS, INDEX_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import unified_indexer as ui  # noqa: E402
import catalog_health  # noqa: E402
import fetch_curated_cc0_kits as fck  # noqa: E402
import micro_sample_forge as msf  # noqa: E402

SR = 22050


def _tone(path: str, f0: float = 200.0, dur: float = 0.4) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    t = np.arange(int(dur * SR)) / SR
    sig = 0.6 * np.sin(2 * np.pi * f0 * t) * np.exp(-t / 0.2)
    sf.write(path, sig.astype(np.float32), SR)
    return path


class TestFetchCuratedCc0Kits(unittest.TestCase):
    def test_dry_run_no_network_and_floors(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("requests.get", side_effect=AssertionError("network interdit en dry-run")):
                results = [fck.fetch_kit(p, td, dry_run=True) for p in fck.CURATED_CC0_KITS]
            self.assertTrue(all(r["status"] == "dry-run" for r in results))
            self.assertTrue(all(r["license"] in ("CC0-1.0", "public-domain", "MIT") for r in results))
            self.assertGreaterEqual(fck.ROLE_FLOORS["kick"], 15)
            self.assertGreaterEqual(fck.ROLE_FLOORS["snare"], 15)
            self.assertGreaterEqual(fck.ROLE_FLOORS["clap"], 10)
            self.assertGreaterEqual(fck.ROLE_FLOORS["rim_perc"], 10)
            self.assertGreaterEqual(fck.ROLE_FLOORS["bass_808"], 10)

    def test_kit_without_checksum_refused(self):
        with tempfile.TemporaryDirectory() as td:
            res = fck.fetch_kit({"id": "x", "license": "CC0-1.0", "url": "https://example.invalid/x.zip", "sha256": ""}, td)
            self.assertEqual(res["status"], "skipped_no_checksum")

    def test_normalize_sample_peak_and_trim(self):
        with tempfile.TemporaryDirectory() as td:
            p = _tone(os.path.join(td, "kick.wav"), 55.0, 0.5)
            res = fck.normalize_sample(p, peak_dbfs=-1.0)
            self.assertTrue(res["ok"])
            x, sr = sf.read(p, dtype="float64")
            self.assertLessEqual(float(np.max(np.abs(x))), 10.0 ** (-1.0 / 20.0) + 1e-6)


class TestCatalogHealthStrictReport(unittest.TestCase):
    def _db(self, td: str) -> str:
        db = os.path.join(td, "samples.db")
        conn = ui.init_db(db)
        return db, conn

    def test_audit_flags_roles_below_floor_and_hat_in_perc(self):
        with tempfile.TemporaryDirectory() as td:
            db, conn = self._db(td)
            ui.index_file(conn, _tone(os.path.join(td, "hat1.wav"), 8000.0, 0.1))
            conn.execute(
                "UPDATE sound_assets SET role_category='perc', file_path=? WHERE asset_id=(SELECT asset_id FROM sound_assets LIMIT 1)",
                (os.path.join(td, "samples", "hat", "hat1.wav"),))
            conn.commit()
            conn.close()
            rep = catalog_health.catalog_health_audit(db)
            self.assertFalse(rep["ok"])
            self.assertIn("kick", rep["roles_below_safety_floor"])
            self.assertEqual(len(rep["perc_hat_misclassified"]), 1)

    def test_strict_report_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            db, conn = self._db(td)
            for i in range(4):
                ui.index_file(conn, _tone(os.path.join(td, f"k{i}.wav"), 50.0 + i, 0.2))
            conn.execute("UPDATE sound_assets SET role_category='kick'")
            conn.commit()
            conn.close()
            proc = subprocess.run([sys.executable, os.path.join(SCRIPTS, "catalog_coherence.py"),
                                   "--strict-report", "--db", db], capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 1)
            data = json.loads(proc.stdout)
            self.assertFalse(data["ok"])
            proc_ok = subprocess.run([sys.executable, os.path.join(SCRIPTS, "catalog_coherence.py"),
                                      "--strict-report", "--db", os.path.join(ROOT, "samples.db")],
                                     capture_output=True, text=True, timeout=120)
            self.assertIn(proc_ok.returncode, (0, 1))


class TestMicroSampleForge(unittest.TestCase):
    def test_disabled_by_default_noop(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ENABLE_MICRO_SAMPLE_FORGE", None)
            self.assertFalse(msf.forge_enabled())
            res = msf.maybe_forge("perc", 0, tempfile.mkdtemp())
            self.assertFalse(res["forged"])
            self.assertIn("disabled", res["reason"])

    def test_enabled_generates_deterministic_oneshot_and_indexes(self):
        with tempfile.TemporaryDirectory() as td:
            db = os.path.join(td, "samples.db")
            with mock.patch.dict(os.environ, {"ENABLE_MICRO_SAMPLE_FORGE": "1"}):
                self.assertTrue(msf.forge_enabled())
                r1 = msf.maybe_forge("perc", 0, os.path.join(td, "forged"), db_path=db, seed=42)
                self.assertTrue(r1["forged"])
                self.assertTrue(os.path.isfile(r1["wav"]))
                self.assertIn("asset_id", r1)
                s1 = msf.forge_oneshot("perc", seed=42)
                s2 = msf.forge_oneshot("perc", seed=42)
                self.assertTrue(np.array_equal(s1, s2))
                res_full = msf.maybe_forge("perc", 5, os.path.join(td, "forged"), seed=42)
                self.assertFalse(res_full["forged"])
                self.assertEqual(res_full["reason"], "candidates_available")


if __name__ == "__main__":
    unittest.main()
