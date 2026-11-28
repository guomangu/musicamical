#!/usr/bin/env python3
"""Phase 9 Lot 3 — tests d'acceptation : chaîne « Organic Polish » déterministe
(`scripts/timbre_polish.py`) et inserts obligatoires par rôle (`role_insert_chains` SSOT +
`phase9_role_insert_params` dans song_builder) : 0 piste active à 10 slots vides."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
for _p in (SCRIPTS,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import timbre_polish as tp  # noqa: E402
import mix_config  # noqa: E402

SR = 48000


class TestTimbrePolish(unittest.TestCase):
    def test_rms_preserved_and_true_peak_safe(self):
        x = tp.karplus_strong(220.0, 1.0, sr=SR)
        res = tp.polish_stem(x, SR, role="lead", seed=4207, ir_dir=tempfile.mkdtemp())
        self.assertLessEqual(abs(res["rms_db_out"] - res["rms_db_in"]), 0.5)
        self.assertLessEqual(res["true_peak_dbfs"], -1.0)

    def test_karplus_strong_3_9khz_energy_reduced(self):
        x = tp.karplus_strong(220.0, 1.0, sr=SR, bright_hz=9000.0)
        before = tp.energy_3_9khz(x, SR)
        res = tp.polish_stem(x, SR, role="lead", seed=4207, ir_dir=tempfile.mkdtemp())
        after = tp.energy_3_9khz(res["audio"], SR)
        self.assertLess(after, before)

    def test_dynamic_lpf_engages_above_sharpness_threshold(self):
        x = tp.karplus_strong(220.0, 1.0, sr=SR, bright_hz=9000.0)
        before = tp.energy_3_9khz(x, SR)
        y = tp.dynamic_lpf(x, SR, sharpness=0.9, attack_soft_ms=3.0)
        self.assertLess(tp.energy_3_9khz(y, SR), before)
        y_no = tp.dynamic_lpf(x, SR, sharpness=0.3)
        self.assertTrue(np.array_equal(y_no, x))

    def test_bit_exact_determinism(self):
        x = tp.karplus_strong(196.0, 0.8, sr=SR)
        ir_dir = tempfile.mkdtemp()
        r1 = tp.polish_stem(x, SR, role="chords", seed=99, ir_dir=ir_dir)
        r2 = tp.polish_stem(x, SR, role="chords", seed=99, ir_dir=ir_dir)
        self.assertTrue(np.array_equal(r1["audio"], r2["audio"]))
        self.assertEqual(r1["true_peak_dbfs"], r2["true_peak_dbfs"])

    def test_soft_saturation_formula_bounds(self):
        x = np.linspace(-1.0, 1.0, 1001)
        y = tp.soft_saturation(x, gain=2.0, alpha=0.2)
        self.assertLessEqual(float(np.max(np.abs(y))), 1.0 + 1e-9)
        self.assertEqual(y.shape, x.shape)
        self.assertAlmostEqual(float(y[500]), 0.0, places=9)
        self.assertTrue(np.allclose(y, -tp.soft_saturation(-x, gain=2.0, alpha=0.2)))

    def test_ensure_ir_assets_deterministic(self):
        d1 = tempfile.mkdtemp()
        d2 = tempfile.mkdtemp()
        p1 = tp.ensure_ir_assets(d1)
        p2 = tp.ensure_ir_assets(d2)
        self.assertEqual(sorted(p1), sorted(tp.IR_NAMES))
        for name in tp.IR_NAMES:
            a, _ = sf.read(p1[name], dtype="float64")
            b, _ = sf.read(p2[name], dtype="float64")
            self.assertTrue(np.array_equal(a, b))
            self.assertGreater(len(a), 0)

    def test_polish_wav_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "stem.wav")
            sf.write(src, tp.karplus_strong(220.0, 0.5, sr=SR).astype(np.float32), SR)
            out = os.path.join(td, "stem_polished.wav")
            res = tp.polish_wav(src, out, role="bass", seed=1, ir_dir=os.path.join(td, "ir"))
            self.assertTrue(os.path.isfile(out))
            self.assertLessEqual(res["true_peak_dbfs"], -1.0)
            info = sf.info(out)
            self.assertIn("PCM_24", info.subtype)


class TestRoleInsertChains(unittest.TestCase):
    def test_ssot_chains_present(self):
        chains = mix_config.role_insert_chains("trap_rap")
        for role in ("lead", "arp", "chords", "pad", "bass", "snare", "hihat", "perc"):
            self.assertIn(role, chains)
        self.assertEqual(chains["lead"]["cuts"][0]["freq_hz"], 3200.0)
        self.assertLessEqual(chains["bass"]["hpf_hz"], 30.0)
        trap = mix_config.role_insert_chain_for("bass", "trap_rap")
        self.assertEqual(trap["lpf_hz"], 900.0)
        edm = mix_config.role_insert_chain_for("bass", "edm_club")
        self.assertEqual(edm["lpf_hz"], 1400.0)

    def test_phase9_role_insert_params_emits_eq_bands(self):
        import song_builder

        class _Ch:
            def __init__(self, role, mixer, plugin="gl.sampler", cutoff_hz=16000.0):
                self.role = role
                self.mixer = mixer
                self.plugin = plugin
                self.cutoff_hz = cutoff_hz
                self.name = role
                self.track_key = role

        params = song_builder.phase9_role_insert_params(_Ch("lead", 11), "trap_rap", 0.0)
        self.assertTrue(params)
        joined = " ".join(p for p, _v in params)
        self.assertIn("mixer/11/", joined)
        self.assertIn("Band 1 type", joined)
        bright = song_builder.phase9_role_insert_params(_Ch("lead", 12, plugin="gl.string", cutoff_hz=9000.0), "trap_rap", 0.0)
        lpf_vals = [v for p, v in bright if "Band" in p and "type" in p and int(p.split("Band ")[1].split(" ")[0]) >= 2]
        self.assertTrue(any(float(v) <= 5000.0 for p, v in bright if p.endswith("freq")))
        bass_params = song_builder.phase9_role_insert_params(_Ch("bass", 6), "trap_rap", 0.0)
        self.assertTrue(any("Band 1 type" in p for p, _ in bass_params))
        hpf_lead = [v for p, v in params if "Band 1 freq" in p]
        self.assertTrue(hpf_lead)

    def test_every_active_role_gets_non_empty_chain(self):
        import song_builder

        class _Ch:
            def __init__(self, role, mixer):
                self.role = role
                self.mixer = mixer
                self.plugin = "gl.sampler"
                self.cutoff_hz = 16000.0
                self.name = role
                self.track_key = role

        for role in ("lead", "arp", "counter", "chords", "pad", "bass", "snare", "clap",
                     "hihat", "open_hat", "perc", "kick", "fx"):
            params = song_builder.phase9_role_insert_params(_Ch(role, 30), "trap_rap", -0.5)
            self.assertTrue(params, f"rôle {role} sans chaîne d'inserts")


if __name__ == "__main__":
    unittest.main()
