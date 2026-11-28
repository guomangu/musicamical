#!/usr/bin/env python3
"""Phase 9 Lot 5 — tests d'acceptation du worker VST isolé : protocole JSON/CLI,
cache SHA-256, repli gracieux `available=False` quand aucun plugin/hôte VST n'est présent,
détection propre dans `verify_install.check_render_workers`."""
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
PROD_DIR = os.path.join(ROOT, "mcp-servers", "ai-studio-prod")
for _p in (SCRIPTS, INDEX_DIR, PROD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import vst_render_worker as vrw  # noqa: E402


class TestVstWorkerAvailability(unittest.TestCase):
    def test_graceful_fallback_no_host(self):
        with mock.patch.object(vrw, "detect_vst_host", return_value=None):
            self.assertFalse(vrw.vst_available())
            res = vrw.render_vst_preset("/usr/lib/vst3/Surge XT.vst3", None, "/tmp/t.mid", "/tmp/o.wav")
            self.assertFalse(res["available"])
            self.assertFalse(res["ok"])
            self.assertEqual(res["error"], "no_vst_host")

    def test_plugin_not_found(self):
        with tempfile.TemporaryDirectory() as td:
            midi = os.path.join(td, "t.mid")
            with open(midi, "wb") as fh:
                fh.write(b"MThd")
            with mock.patch.object(vrw, "detect_vst_host", return_value="/bin/true"):
                res = vrw.render_vst_preset(os.path.join(td, "absent.vst3"), None, midi, os.path.join(td, "o.wav"))
                self.assertTrue(res["available"])
                self.assertFalse(res["ok"])
                self.assertEqual(res["error"], "plugin_not_found")

    def test_json_protocol_and_cache_with_fake_host(self):
        with tempfile.TemporaryDirectory() as td:
            plugin = os.path.join(td, "FakeSynth.vst3")
            with open(plugin, "wb") as fh:
                fh.write(b"VST3FAKE")
            midi = os.path.join(td, "t.mid")
            with open(midi, "wb") as fh:
                fh.write(b"MThd\x00\x00\x00\x06\x00\x01\x01\xe0MTrk")
            host_py = os.path.join(td, "fake_host.py")
            with open(host_py, "w") as fh:
                fh.write(
                    "import json, sys\n"
                    "import numpy as np\n"
                    "import soundfile as sf\n"
                    "req = json.load(open(sys.argv[1]))\n"
                    "t = np.arange(22050) / 22050\n"
                    "sf.write(req['output'], (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), req['samplerate'])\n"
                    "json.dump({'ok': True, 'output': req['output']}, open(sys.argv[2], 'w'))\n"
                )
            host = os.path.join(td, "fake_host.sh")
            with open(host, "w") as fh:
                fh.write("#!/bin/sh\n")
                fh.write(f'{sys.executable} "{host_py}" "$1" "$2"\n')
            os.chmod(host, 0o755)
            with mock.patch.object(vrw, "detect_vst_host", return_value=host):
                out = os.path.join(td, "out.wav")
                res = vrw.render_vst_preset(plugin, None, midi, out, sample_rate=48000,
                                            cache_dir=os.path.join(td, "cache"))
                self.assertTrue(res["ok"], res)
                self.assertFalse(res["cache_hit"])
                self.assertTrue(os.path.isfile(res["output"]))
                res2 = vrw.render_vst_preset(plugin, None, midi, out, sample_rate=48000,
                                             cache_dir=os.path.join(td, "cache"))
                self.assertTrue(res2["cache_hit"])
                self.assertEqual(res2["cache_key"], res["cache_key"])

    def test_verify_install_detects_workers(self):
        from verify_install import check_render_workers

        w = check_render_workers(ROOT)
        self.assertIn("sfizz_available", w)
        self.assertIn("vst_available", w)
        self.assertIn("vst3_dirs", w)

    def test_cli_check(self):
        proc = subprocess.run([sys.executable, os.path.join(SCRIPTS, "vst_render_worker.py"), "--check"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertIn("available", data)
        self.assertIn("host", data)


if __name__ == "__main__":
    unittest.main()
