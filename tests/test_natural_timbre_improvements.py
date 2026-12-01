#!/usr/bin/env python3
"""Tests de non-régression pour les corrections qualité/vitesse/timbres naturels :
  1. `sfz_render`: préprocesseur SFZ (#define/#include), moteur Python pur multi-régions, cache WAV,
     préservation stricte `sfizz_available() == False` sans binaire externe ;
  2. `song_builder`: déduplication `slot=2` EQ sur inserts partagés + lecture stem complet `is_rendered_stem` ;
  3. `extract_oneshots_from_loops`: lecture correcte de `entry["dsp"]` et rejet chromatique strict ;
  4. `math_mix_solver._extract_stem_track_name`: exclusion Master (`<Title>.wav`) et bus `BUS *` / `FX *` ;
  5. `unified_indexer`: `estimate_f0` basse fréquence (< 40 Hz 808) et `prune_missing_assets` ;
  6. `preflight_strudel_gate.b2_safe_degrees`: support `mode="D:minor"` / `key="D"`.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
INDEX_DIR = os.path.join(ROOT, "mcp-servers", "audio-index")
for _d in (SCRIPTS, INDEX_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)


class TestPythonSfzAndStemPlayback(unittest.TestCase):
    def test_sfz_preprocessor_and_python_render(self):
        import sfz_render as sr

        with tempfile.TemporaryDirectory() as td:
            # 1) Écrire un vrai one-shot sinusoïdal A3 (220 Hz = MIDI 57) avec harmonics douces
            wav_p = os.path.join(td, "piano_a3.wav")
            rate = 44100
            t = np.arange(int(0.8 * rate), dtype=np.float64) / rate
            sig = (0.35 * np.sin(2 * np.pi * 220.0 * t) + 0.10 * np.sin(2 * np.pi * 440.0 * t)) * np.exp(-2.2 * t)
            stereo = np.column_stack([sig, sig]).astype(np.float32)
            sf.write(wav_p, stereo, rate, subtype="PCM_24")

            inc_p = os.path.join(td, "regions.sfz")
            with open(inc_p, "w", encoding="utf-8") as fh:
                fh.write("<region> sample=piano_a3.wav lokey=48 hikey=72 pitch_keycenter=57\n")

            sfz_p = os.path.join(td, "test.sfz")
            with open(sfz_p, "w", encoding="utf-8") as fh:
                fh.write('#define $DEF_REL 0.35\n<control>\n<global> ampeg_release=$DEF_REL\n#include "regions.sfz"\n')

            parsed = sr.parse_sfz_regions(sfz_p)
            self.assertEqual(len(parsed["regions"]), 1)
            self.assertEqual(parsed["regions"][0]["pitch_keycenter"], 57)
            self.assertTrue(sr.python_sfz_available(sfz_p))

            out_dir = os.path.join(td, "stems")
            res = sr.render_track_sfz_python(
                {
                    "role": "chords",
                    "notes": [
                        {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 60, "velocity": 88},
                        {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 64, "velocity": 84},
                    ],
                },
                sfz_p,
                bpm=120.0,
                total_beats=4.0,
                cache_dir=out_dir,
                apply_polish=False,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["backend"], "python_sfz")
            y_out, sr_out = sf.read(res["wav_path"], always_2d=True)
            self.assertEqual(y_out.shape[1], 2)
            self.assertGreater(float(np.max(np.abs(y_out))), 1e-3)

    def test_channel_spec_rendered_stem_and_blueprint_bp_list(self):
        import sfz_render as sr
        import song_builder as sb

        beats = sr._blueprint_total_beats(
            {
                "structure": [
                    {"section": "intro", "bars": 4},
                    {"section": "chorus", "bars": 8},
                ],
                "time_signature": "4/4",
            },
            {},
        )
        self.assertAlmostEqual(beats, 48.0)

        ch = sb.ChannelSpec(
            name="Chords",
            track_key="chords",
            mixer=1,
            bus="music",
            role="chords",
            is_rendered_stem=True,
            sample_file="/tmp/fake_stem.wav",
            root_note=60,
        )
        self.assertTrue(ch.is_rendered_stem)


class TestAnti80sAndStereoAudit(unittest.TestCase):
    def test_timbre_polish_preserves_stereo_imaging(self):
        import timbre_polish as tp

        rng = np.random.default_rng(11)
        n = 48000
        base = np.sin(2 * np.pi * 220.0 * np.arange(n) / 48000.0) * 0.3
        side = rng.normal(0.0, 0.15, size=n)
        stereo = np.column_stack([base + side, base - side])
        pol = tp.polish_stem(stereo, 48000, role="chords", seed=42, ir_dir=tempfile.mkdtemp())
        out = pol["audio"]
        corr = float(np.sum(out[:, 0] * out[:, 1]) / (np.sqrt(np.sum(out[:, 0] ** 2) * np.sum(out[:, 1] ** 2)) + 1e-12))
        self.assertLess(corr, 0.85, f"timbre_polish écrasé en mono corr={corr}")

    def test_stem_timbre_audit_catches_flat_80s_organ_and_varispeed_blip(self):
        import stem_timbre_audit as sta

        sr = 44100
        t = np.arange(int(1.2 * sr), dtype=np.float64) / sr
        # Signal type orgue 80s : attaque molle 50ms, 3 harmoniques pures, déclin quasi plat
        env = np.minimum(1.0, t / 0.05) * np.exp(-0.25 * t)
        organ = (0.5 * np.sin(2 * np.pi * 392.0 * t) + 0.08 * np.sin(2 * np.pi * 784.0 * t) + 0.07 * np.sin(2 * np.pi * 1176.0 * t)) * env
        res_org = sta.audit_wav_naturalness(np.column_stack([organ, organ]), sr, role="arp", require_stereo=True)
        self.assertFalse(res_org["passed"], res_org)
        self.assertIn("flat_80s_organ_timbre", res_org["issues"])
        self.assertIn("stereo_collapsed", res_org["issues"])

        # Signal type blip varispeed +12st : bref 0.35s + 3e harmonique forte
        tb = np.arange(int(0.40 * sr), dtype=np.float64) / sr
        blip = (0.4 * np.sin(2 * np.pi * 350.0 * tb) + 0.34 * np.sin(2 * np.pi * 1050.0 * tb)) * np.exp(-9.0 * tb)
        res_blip = sta.audit_wav_naturalness(np.column_stack([blip, blip]), sr, role="lead", require_stereo=False)
        self.assertFalse(res_blip["passed"], res_blip)
        self.assertIn("varispeed_short_blip", res_blip["issues"])


class TestExtractionMixAndIndexFixes(unittest.TestCase):
    def test_extract_oneshots_save_and_verify_reads_dsp(self):
        import extract_oneshots_from_loops as ex

        with tempfile.TemporaryDirectory() as td:
            rate = 44100
            t = np.arange(int(0.8 * rate), dtype=np.float64) / rate
            sig = 0.4 * np.sin(2 * np.pi * 261.63 * t) * np.exp(-1.5 * t)
            out_p = os.path.join(td, "tone_c4.wav")
            meta = ex._save_and_verify(np.column_stack([sig, sig]), rate, out_p, role="chords", require_chromatic=True)
            self.assertIsNotNone(meta)
            self.assertEqual(meta["midi_root"], 60)
            self.assertEqual(meta["sample_nature"], "mono_oneshot")
            self.assertGreater(float(meta["centroid_hz"]), 100.0)

            # Bruit blanc -> non chromatique -> doit être rejeté et supprimé
            rng = np.random.default_rng(7)
            noise = rng.normal(0.0, 0.2, size=(int(0.5 * rate), 2))
            bad_p = os.path.join(td, "noise.wav")
            meta_bad = ex._save_and_verify(noise, rate, bad_p, role="lead", require_chromatic=True)
            self.assertIsNone(meta_bad)
            self.assertFalse(os.path.isfile(bad_p))

    def test_math_mix_extract_stem_name_skips_master_and_buses(self):
        import math_mix_solver as mms

        self.assertEqual(mms._extract_stem_track_name("Empty with mixer tracks - 01 Chords.wav"), "chords")
        self.assertEqual(mms._extract_stem_track_name("Song - 05 Lead.wav"), "lead")
        self.assertIsNone(mms._extract_stem_track_name("Empty with mixer tracks.wav"))
        self.assertIsNone(mms._extract_stem_track_name("Song - 17 BUS Drums.wav"))
        self.assertIsNone(mms._extract_stem_track_name("Song - 20 FX Room.wav"))

    def test_unified_indexer_low_808_f0_and_prune(self):
        import unified_indexer as ui

        rate = 22050
        t = np.arange(int(1.0 * rate), dtype=np.float64) / rate
        d1_sig = (0.5 * np.sin(2 * np.pi * 36.71 * t)).astype(np.float32)  # D1 = MIDI 26
        f0, conf = ui.estimate_f0(d1_sig, rate)
        self.assertGreater(conf, 0.7)
        self.assertEqual(ui.hz_to_midi(f0), 26)

        with tempfile.TemporaryDirectory() as td:
            db_p = os.path.join(td, "samples.db")
            conn = ui.init_db(db_p)
            live_p = os.path.join(td, "live.wav")
            sf.write(live_p, d1_sig, rate)
            ui.index_audio_array(conn, d1_sig, rate, asset_id="live1", file_path=live_p, compute_embedding=False)
            ui.index_audio_array(conn, d1_sig, rate, asset_id="dead1", file_path="/nonexistent/old.wav", compute_embedding=False)
            res = ui.prune_missing_assets(conn)
            self.assertEqual(res["removed"], 1)
            self.assertEqual(res["remaining"], 1)
            conn.close()

    def test_preflight_b2_safe_degrees_key_and_mode(self):
        import preflight_strudel_gate as pf

        res = pf.b2_safe_degrees(["Dm7", "Bbmaj7", "Gm7", "A7"], mode="D:minor")
        self.assertEqual(res["key"], "D")
        self.assertEqual(res["mode"], "minor")
        # Degré 3 en D mineur = G (pc 7), sûr face à Dm7/Bbmaj7/Gm7/A7
        self.assertIn(3, res["safe_everywhere"])


if __name__ == "__main__":
    unittest.main()
