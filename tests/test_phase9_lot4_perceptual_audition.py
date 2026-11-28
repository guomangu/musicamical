#!/usr/bin/env python3
"""Phase 9 Lot 4 — tests d'acceptation : un signal synthétique métallique type
Karplus-Strong à 9 kHz obtient metallicity > 0.65 et est automatiquement disqualifié
(Q_timbre < 0.55) au profit d'un candidat poli/SFZ ; `pleasantness_excluded` reflète les
rejets réels ; cache SHA-256 (2e audition = hit de cache)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
PROD_DIR = os.path.join(ROOT, "mcp-servers", "ai-studio-prod")
for _p in (SCRIPTS, INDEX_DIR, PROD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import timbre_pleasantness as tps  # noqa: E402
import timbre_polish as tp  # noqa: E402
import perceptual_audition as pa  # noqa: E402

SR = 48000


def _piano_like(dur: float = 1.2, sr: int = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    sig = sum((0.5 / h) * np.sin(2 * np.pi * 261.63 * h * t) for h in range(1, 7))
    return (sig * np.exp(-t / 0.5) / (np.max(np.abs(sig)) + 1e-12) * 0.7).astype(np.float64)


class TestPerceptualJudge(unittest.TestCase):
    def test_karplus_strong_9khz_disqualified(self):
        ks = tp.karplus_strong(220.0, 1.2, sr=SR, bright_hz=9000.0)
        ev = tps.evaluate_timbre_perceptual(ks, role="lead_melody", mix_profile="trap_rap", valence=-0.3, sr=SR)
        self.assertGreater(ev["descriptors"]["metallicity"], 0.65)
        self.assertLess(ev["Q_timbre"], 0.55)
        self.assertEqual(ev["verdict"], "SWAP")
        disq = tps.perceptual_disqualify(ev)
        self.assertIsNotNone(disq)
        self.assertIn("metallic", disq["diagnostic"])

    def test_piano_like_passes(self):
        ev = tps.evaluate_timbre_perceptual(_piano_like(), role="chord_keys", mix_profile="trap_rap", valence=-0.3, sr=SR)
        self.assertGreaterEqual(ev["Q_timbre"], 0.60)
        self.assertEqual(ev["verdict"], "PASS")
        self.assertIsNone(tps.perceptual_disqualify(ev))

    def test_six_descriptors_present_and_normalized(self):
        d = tps.psychoacoustic_descriptors(_piano_like(), SR, role="lead_melody")
        for k in ("hardness", "sharpness", "roughness", "warmth", "metallicity"):
            self.assertIn(k, d)
            self.assertGreaterEqual(d[k], 0.0)
            self.assertLessEqual(d[k], 1.0)

    def test_deterministic(self):
        ks = tp.karplus_strong(220.0, 1.0, sr=SR, bright_hz=9000.0)
        e1 = tps.evaluate_timbre_perceptual(ks, role="lead_melody", sr=SR)
        e2 = tps.evaluate_timbre_perceptual(ks, role="lead_melody", sr=SR)
        self.assertEqual(e1, e2)


class TestAuditionCandidates(unittest.TestCase):
    def test_auto_substitution_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            ks_wav = os.path.join(td, "gl_string_ks.wav")
            piano_wav = os.path.join(td, "intimate_piano.wav")
            sf.write(ks_wav, tp.karplus_strong(220.0, 1.0, sr=SR, bright_hz=9000.0).astype(np.float32), SR)
            sf.write(piano_wav, _piano_like(1.0).astype(np.float32), SR)
            score_ir = {"tracks": {"Lead": {"role": "lead", "notes": [
                {"grid_beat": i * 0.5, "duration_beats": 0.5, "pitch": 62 + (i % 4) * 2, "velocity": 95}
                for i in range(16)]}}}
            cands = {"lead": [
                {"asset_id": "gl.string@9kHz", "source_type": "wav_sample", "file_path": ks_wav},
                {"asset_id": "Intimate Piano.sfz", "source_type": "wav_sample", "file_path": piano_wav},
            ]}
            cache_dir = os.path.join(td, "cache")
            res = pa.audition_candidates(score_ir, cands, bpm=128.0, mix_profile="trap_rap",
                                         valence=-0.3, intent="dark melodic trap piano", cache_dir=cache_dir, seed=4207)
            role_res = res["roles"]["lead"]
            self.assertEqual(role_res["selected"], "Intimate Piano.sfz")
            self.assertEqual(role_res["n_excluded"], 1)
            self.assertEqual(role_res["pleasantness_excluded"][0]["candidate"], "gl.string@9kHz")
            self.assertGreater(role_res["pleasantness_excluded"][0]["metallicity"], 0.65)
            res2 = pa.audition_candidates(score_ir, cands, bpm=128.0, mix_profile="trap_rap",
                                          valence=-0.3, intent="dark melodic trap piano", cache_dir=cache_dir, seed=4207)
            self.assertTrue(all(e["cache_hit"] for e in res2["roles"]["lead"]["ranking"]))

    def test_densest_two_bars(self):
        track = {"notes": [
            {"grid_beat": float(i) * 0.25, "pitch": 60, "duration_beats": 0.25} for i in range(32)]}
        ex = pa.densest_two_bars(track, bpb=4, bars=2)
        self.assertTrue(ex)
        self.assertLessEqual(max(n["grid_beat"] for n in ex), 8.0 + 1e-9)
        self.assertEqual(len(ex), 32)

    def test_apply_perceptual_gate_updates_trace(self):
        import palette_selector as ps
        trace = {"pleasantness_excluded": {"lead": 0}}
        audition = {"roles": {"lead": {"pleasantness_excluded": [
            {"candidate": "gl.string", "metallicity": 0.9, "diagnostic": "metallic_high_mid"}]}}}
        ps.apply_perceptual_gate(trace, audition)
        self.assertEqual(trace["pleasantness_excluded"]["lead"], 1)
        self.assertEqual(trace["perceptual_exclusions"]["lead"][0]["diagnostic"], "metallic_high_mid")
        self.assertTrue(trace["perceptual_audition_done"])


if __name__ == "__main__":
    unittest.main()
