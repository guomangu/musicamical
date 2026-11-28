#!/usr/bin/env python3
"""Phase 9 Lot 1 — tests d'acceptation : métriques de couverture honnêtes, gate de fallback
WARN/FAIL, sous-buckets percussifs stricts (perc/rim vs hihat), invariant de repitch 808
(|p - root_note| <= 5 st, tolérance 7 ; plancher MIDI 28) et anti-collision chords/pad."""
from __future__ import annotations

import os
import sqlite3
import sys
import unittest

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
for _p in (SCRIPTS, INDEX_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase9_timbre as p9  # noqa: E402
from audit_project_sources import sample_fallback_gate  # noqa: E402


def _rap_1min_like_tracks() -> list[dict]:
    """Reproduit le blueprint de rap_1min : 10 pistes, 6 samples, 4 pistes mélodiques
    retombées sur des synthés gl.* (Chords gl.harmor, Pad gl.analog, Arp/Lead gl.string)."""
    tracks = [
        {"name": "Kick", "role": "drums", "source_type": "sample", "sample_path": "/tmp/kick.wav", "mixer_track": 1},
        {"name": "Snare", "role": "drums", "source_type": "sample", "sample_path": "/tmp/snare.wav", "mixer_track": 2},
        {"name": "HiHat", "role": "drums", "source_type": "sample", "sample_path": "/tmp/hat.wav", "mixer_track": 3},
        {"name": "OpenHat", "role": "drums", "source_type": "sample", "sample_path": "/tmp/oh.wav", "mixer_track": 4},
        {"name": "Perc", "role": "drums", "source_type": "sample", "sample_path": "/tmp/rim.wav", "mixer_track": 5},
        {"name": "Bass", "role": "bass", "source_type": "sample", "sample_path": "/tmp/808.wav", "root_note": 38, "mixer_track": 6},
        {"name": "Chords", "role": "chords", "source_type": "gridline_native", "plugin": "gl.harmor", "mixer_track": 7},
        {"name": "Pad", "role": "pad", "source_type": "gridline_native", "plugin": "gl.analog", "mixer_track": 8},
        {"name": "Arp", "role": "arp", "source_type": "gridline_native", "plugin": "gl.string", "mixer_track": 9},
        {"name": "Lead", "role": "lead", "source_type": "gridline_native", "plugin": "gl.string", "mixer_track": 10},
    ]
    return tracks


SLOT_FOR = {
    "kick": "kick", "snare": "snare_clap", "hihat": "hihat_perc", "openhat": "hihat_perc",
    "perc": "hihat_perc", "bass": "bass_sub", "chords": "chord_keys", "pad": "pad_atmosphere",
    "arp": "lead_melody", "lead": "lead_melody",
}


class TestCoverageMetricsHonest(unittest.TestCase):
    def test_ratios_detect_gl_fallbacks_on_rap_1min_like(self):
        tracks = _rap_1min_like_tracks()
        m = p9.coverage_metrics(tracks, intent="dark melodic trap piano strings 808 moody rap")
        self.assertEqual(m["n_tracks_total"], 10)
        self.assertAlmostEqual(m["total_coverage_ratio"], 0.6)
        self.assertAlmostEqual(m["melodic_real_timbre_ratio"], 0.0)
        self.assertAlmostEqual(m["native_gl_fallback_ratio"], 0.4)
        reasons = {ft["track"]: ft["reason"] for ft in m["fallback_tracks"]}
        self.assertEqual(reasons["Chords"], "acoustic_intent_forced_to_gl_native")
        self.assertEqual(reasons["Pad"], "acoustic_intent_forced_to_gl_native")
        self.assertEqual(reasons["Arp"], "acoustic_intent_forced_to_gl_native")
        self.assertEqual(reasons["Lead"], "acoustic_intent_forced_to_gl_native")

    def test_gate_fail_when_melodic_gl_but_samples_available(self):
        tracks = _rap_1min_like_tracks()
        g = p9.evaluate_fallback_gate(tracks, intent="piano strings", melodic_samples_available=True)
        self.assertEqual(g["gate"], "FAIL")
        self.assertFalse(g["passed"])
        g2 = p9.evaluate_fallback_gate(tracks, intent="piano strings", melodic_samples_available=True, sfz_on_disk=True)
        self.assertEqual(g2["gate"], "FAIL")

    def test_gate_warn_when_native_ratio_high(self):
        tracks = _rap_1min_like_tracks()
        g = p9.evaluate_fallback_gate(tracks, intent="", melodic_samples_available=False)
        self.assertEqual(g["gate"], "WARN")

    def test_gate_pass_when_all_real_timbres(self):
        tracks = [dict(t) for t in _rap_1min_like_tracks()]
        for t in tracks:
            t["source_type"] = "sample"
            t["sample_path"] = "/tmp/x.wav"
        g = p9.evaluate_fallback_gate(tracks, intent="piano", melodic_samples_available=True)
        self.assertEqual(g["gate"], "PASS")
        self.assertAlmostEqual(g["melodic_real_timbre_ratio"], 1.0)

    def test_sample_fallback_gate_phase9_metrics(self):
        bp = {"tracks": _rap_1min_like_tracks()}
        palette = {"slots": [
            {"role": r, "source_type": "project_sample", "filepath": f"/tmp/{r}.wav"}
            for r in ("kick", "snare_clap", "hihat_perc", "bass_sub", "chord_keys", "pad_atmosphere", "lead_melody")
        ]}
        res = sample_fallback_gate(bp, palette, slot_for=SLOT_FOR, intent="dark melodic trap piano strings 808 moody rap")
        self.assertEqual(res["gate"], "FAIL")
        self.assertAlmostEqual(res["total_coverage_ratio"], 0.6)
        self.assertAlmostEqual(res["melodic_real_timbre_ratio"], 0.0)
        self.assertAlmostEqual(res["native_gl_fallback_ratio"], 0.4)
        reasons = {ft["track"]: ft["reason"] for ft in res["fallback_tracks"]}
        self.assertIn("acoustic_intent_forced_to_gl_native", reasons.values())
        res_ok = sample_fallback_gate(bp, palette, slot_for=SLOT_FOR, allow_override=True)
        self.assertEqual(res_ok["gate"], "PASS")


class TestPercSubbuckets(unittest.TestCase):
    def test_rim_never_gets_hat_sample(self):
        self.assertEqual(p9.perc_bucket_for("rim"), "rim_perc")
        self.assertEqual(p9.perc_bucket_for("perc"), "rim_perc")
        self.assertEqual(p9.perc_bucket_for(37), "rim_perc")
        self.assertEqual(p9.perc_bucket_for(42), "closed_hihat")
        self.assertEqual(p9.perc_bucket_for("hh"), "closed_hihat")
        self.assertEqual(p9.perc_bucket_for("oh"), "open_hihat")
        ok, reason = p9.bucket_allows_path("rim_perc", "samples/hat/hh_batwing_clean.wav")
        self.assertFalse(ok)
        ok, _ = p9.bucket_allows_path("rim_perc", "samples/perc/rim_dry.wav")
        self.assertTrue(ok)
        ok, _ = p9.bucket_allows_path("closed_hihat", "samples/hat/hh_batwing_clean.wav")
        self.assertTrue(ok)
        ok, _ = p9.bucket_allows_path("closed_hihat", "samples/open_hat/oh_long.wav")
        self.assertFalse(ok)
        ok, _ = p9.bucket_allows_path("open_hihat", "samples/hat/hh_short.wav", decay_ms=50.0)
        self.assertFalse(ok)
        ok, _ = p9.bucket_allows_path("open_hihat", "samples/open_hat/oh.wav", decay_ms=300.0)
        self.assertTrue(ok)

    def test_palette_selector_fetch_excludes_hat_for_perc_role(self):
        import palette_selector as ps
        import unified_indexer as ui
        db = os.path.join(ROOT, "samples.db")
        if not os.path.isfile(db):
            self.skipTest("samples.db absent")
        conn = ui.init_db(db)
        try:
            conn.execute(
                "INSERT OR REPLACE INTO sound_assets (asset_id, source_type, file_path, role_category, is_pitched,"
                " duration_ms, log_attack_ms, lufs_integrated, crest_factor_db, spectral_centroid_hz,"
                " low_band_energy, low_mid_energy, high_mid_energy, air_band_energy, ac_warmth, ac_brightness,"
                " ac_roughness, ac_hardness, ac_depth, ac_boomy, ac_sharpness)"
                " VALUES ('p9hat', 'wav_sample', 'samples/hat/hh_batwing_clean.wav', 'perc', 0,"
                " 200, 0.0, -30, 12, 8000, 0,0,0.5,0.5, 40, 70, 30, 50, 20, 0, 60)")
            conn.execute(
                "INSERT OR REPLACE INTO sound_assets (asset_id, source_type, file_path, role_category, is_pitched,"
                " duration_ms, log_attack_ms, lufs_integrated, crest_factor_db, spectral_centroid_hz,"
                " low_band_energy, low_mid_energy, high_mid_energy, air_band_energy, ac_warmth, ac_brightness,"
                " ac_roughness, ac_hardness, ac_depth, ac_boomy, ac_sharpness)"
                " VALUES ('p9rim', 'wav_sample', 'samples/perc/rim_dry.wav', 'perc', 0,"
                " 120, 0.0, -30, 14, 3000, 0,0.5,0.4,0.1, 40, 50, 30, 50, 20, 0, 40)")
            conn.commit()
            rows = ps._fetch(conn, "perc")
            paths = [r["file_path"] for r in rows]
            self.assertNotIn("samples/hat/hh_batwing_clean.wav", paths)
            self.assertIn("samples/perc/rim_dry.wav", paths)
        finally:
            try:
                conn.execute("DELETE FROM sound_assets WHERE asset_id IN ('p9hat','p9rim')")
                conn.commit()
            except Exception:
                pass
            conn.close()


class TestRepitchAndBassFloor(unittest.TestCase):
    def test_repitch_invariant_808(self):
        rv = p9.repitch_violations([26], root_note=38)
        self.assertEqual(len(rv), 1)
        self.assertEqual(rv[0]["delta_st"], -12)
        self.assertEqual(rv[0]["severity"], "hard")
        self.assertEqual(p9.repitch_violations([38, 40, 43], root_note=38), [])
        rv2 = p9.repitch_violations([32], root_note=38)
        self.assertEqual(rv2[0]["severity"], "soft")
        self.assertEqual(p9.repitch_violations([30], root_note=38)[0]["severity"], "hard")

    def test_bass_floor_28(self):
        self.assertEqual(p9.bass_floor_violations([26, 38, 34]), [26])
        self.assertEqual(p9.bass_floor_violations([38, 34, 31, 33]), [])

    def test_bass_register_urban_window(self):
        self.assertEqual(p9.bass_register_for_profile("trap_rap"), (31, 43))
        self.assertEqual(p9.bass_register_for_profile("edm_club"), (31, 43))
        self.assertEqual(p9.bass_register_for_profile("jazz_acoustic"), (31, 48))

    def test_strudel_guard_never_below_28(self):
        from strudel_to_score_ir import apply_register_guards
        tracks = {"bass": [
            {"start": 0.0, "pitch": 26, "length": 1.0},
            {"start": 1.0, "pitch": 38, "length": 1.0},
            {"start": 2.0, "pitch": 61, "length": 1.0},
        ]}
        rep = apply_register_guards(tracks, [], 4, mix_profile="trap_rap")
        pitches = [n["pitch"] for n in tracks["bass"]]
        self.assertTrue(all(p >= 28 for p in pitches), pitches)
        self.assertTrue(all(p <= 43 for p in pitches), pitches)
        self.assertGreaterEqual(rep["bass_register_clamped"], 1)


class TestChordsPadSeparation(unittest.TestCase):
    def test_collision_and_register_separation(self):
        chords = [57, 50, 53, 48]
        pad = [57, 50, 53, 48]
        before = p9.notes_bark_collision(chords, pad)
        self.assertGreater(before, 0.9)
        sep = p9.separate_chords_pad_registers(chords, pad)
        self.assertEqual(sep["pad_transpose_st"], 12)
        self.assertLessEqual(sep["max_bark_collision_after"], 1.4)
        self.assertTrue(sep["ok"])

    def test_no_transpose_when_chords_high(self):
        chords = [72, 76, 79]
        pad = [48, 52, 55]
        sep = p9.separate_chords_pad_registers(chords, pad)
        self.assertEqual(sep["pad_transpose_st"], 0)


if __name__ == "__main__":
    unittest.main()
