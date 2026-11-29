#!/usr/bin/env python3
"""Corrections post-Phase 9 — (1) crash verify_install quand vst_host=None mais dossiers
vst3 présents (TypeError str + None), (2) indexation spectrale des presets gl.* : un preset
n'est « à jour » que s'il a ses descripteurs spectraux ET (si CLAP demandé) un embedding ;
fallback déterministe 512-d si le modèle CLAP est indisponible (jamais d'exception)."""
from __future__ import annotations

import json
import os
import sqlite3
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

import verify_install  # noqa: E402
import preset_indexer as pi  # noqa: E402


class TestVerifyInstallWorkersPrint(unittest.TestCase):
    def test_no_typeerror_when_only_vst3_dirs(self):
        workers = {"sfizz_render": None, "sfizz_available": False,
                   "vst_host": None, "vst3_dirs": ["/usr/lib/vst3"], "vst_available": True}
        with mock.patch.object(verify_install, "check_render_workers", return_value=workers), \
             mock.patch.object(sys, "argv", ["verify_install.py", "--skip-mcp", "--skip-blueprint"]):
            rc = verify_install.main()
        self.assertEqual(rc, 0)

    def test_no_typeerror_when_nothing_available(self):
        workers = {"sfizz_render": None, "sfizz_available": False,
                   "vst_host": None, "vst3_dirs": [], "vst_available": False}
        with mock.patch.object(verify_install, "check_render_workers", return_value=workers), \
             mock.patch.object(sys, "argv", ["verify_install.py", "--skip-mcp", "--skip-blueprint"]):
            rc = verify_install.main()
        self.assertEqual(rc, 0)

    def test_check_render_workers_shape(self):
        w = verify_install.check_render_workers(ROOT)
        for k in ("sfizz_render", "sfizz_available", "vst_host", "vst3_dirs", "vst_available"):
            self.assertIn(k, w)


class TestPresetUpToDate(unittest.TestCase):
    def test_row_none_not_up_to_date(self):
        self.assertFalse(pi._preset_up_to_date(None, with_clap=True, force=False))
        self.assertFalse(pi._preset_up_to_date(None, with_clap=False, force=False))

    def test_force_never_skips(self):
        row = {"clap": True, "rms_db": -20.0, "spectral_centroid_hz": 1200.0}
        self.assertFalse(pi._preset_up_to_date(row, with_clap=True, force=True))

    def test_missing_spectral_metrics_not_up_to_date(self):
        row = {"clap": True, "rms_db": None, "spectral_centroid_hz": None}
        self.assertFalse(pi._preset_up_to_date(row, with_clap=False, force=False))
        self.assertFalse(pi._preset_up_to_date(row, with_clap=True, force=False))

    def test_missing_clap_not_up_to_date_when_with_clap(self):
        row = {"clap": False, "rms_db": -20.0, "spectral_centroid_hz": 1200.0}
        self.assertFalse(pi._preset_up_to_date(row, with_clap=True, force=False))
        self.assertTrue(pi._preset_up_to_date(row, with_clap=False, force=False))

    def test_complete_row_up_to_date(self):
        row = {"clap": True, "rms_db": -20.0, "spectral_centroid_hz": 1200.0}
        self.assertTrue(pi._preset_up_to_date(row, with_clap=True, force=False))
        self.assertTrue(pi._preset_up_to_date(row, with_clap=False, force=False))


class TestComputePresetClapFallback(unittest.TestCase):
    def test_fallback_embeds_512d_without_torch(self):
        with tempfile.TemporaryDirectory() as td:
            db = os.path.join(td, "samples.db")
            conn = sqlite3.connect(db)
            pi.init_presets_table(conn)
            conn.execute(
                "INSERT INTO synth_presets (plugin_id, plugin_name, preset_name, category, rms_db,"
                " spectral_centroid_hz, brightness_band, inharmonicity, tags, updated_at)"
                " VALUES ('gl.analog', 'Analog', 'PWM Strings', 'Synth', -20.0, 2000.0, 'bright', 0.0, 'x', 0)")
            conn.commit()
            sr = 48000
            t = np.arange(int(0.5 * sr)) / sr
            audio = (0.5 * np.sin(2 * np.pi * 220 * t) * np.exp(-t)).astype(np.float64)
            with mock.patch.dict(os.environ, {"AI_STUDIO_CLAP_MODEL": "laion/clap-htsat-unfused"}):
                n, backend = pi._compute_preset_clap(conn, {("gl.analog", "PWM Strings"): audio})
            self.assertEqual(n, 1)
            self.assertIn(backend, ("clap-htsat-unfused", "deterministic-projection"))
            row = conn.execute("SELECT clap_embedding FROM synth_presets WHERE plugin_id='gl.analog'").fetchone()
            self.assertIsNotNone(row[0])
            self.assertEqual(len(row[0]), 2048)
            conn.close()

    def test_empty_map(self):
        conn = sqlite3.connect(":memory:")
        n, backend = pi._compute_preset_clap(conn, {})
        self.assertEqual((n, backend), (0, "none"))
        conn.close()


class TestSummarizePresetsKeys(unittest.TestCase):
    def test_summary_line_with_clap_backend_key(self):
        import summarize_index_report as sir
        raw = json.dumps({"total_presets": 211, "indexed": 0, "skipped": 211, "errors": 0,
                          "clap_embedded": 0, "clap_backend": "none"})
        line = sir.summarize("presets", raw)
        self.assertIn("211 au total", line)
        self.assertIn("CLAP 0", line)


if __name__ == "__main__":
    unittest.main()
