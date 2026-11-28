#!/usr/bin/env python3
"""Phase 9 Lot 2 — tests d'acceptation du pipeline SFZ :
`sfz_render.py` (MIDI expressif + cache SHA-256 + repli gracieux si sfizz absent, mock du
binaire en CI), intégration `render_sfz_stems_for_blueprint`, hygiène d'indexation SFZ
(merry-orks banni des rôles mélodiques, headroom-piano/jRhodes3c indexés avec famille),
sélection SFZ privilégiée pour un intent acoustique."""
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
PROD_DIR = os.path.join(ROOT, "mcp-servers", "ai-studio-prod")
for _p in (SCRIPTS, INDEX_DIR, PROD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import sfz_render  # noqa: E402
import unified_indexer as ui  # noqa: E402

SR = 22050


def _write_wav(path: str, samples: np.ndarray, sr: int = SR) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, np.asarray(samples, dtype=np.float32), sr)
    return path


def _piano_like(dur: float = 1.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    env = np.exp(-t / 0.6)
    sig = sum((0.4 / h) * np.sin(2 * np.pi * 261.63 * h * t) for h in range(1, 6))
    return (0.6 * sig * env).astype(np.float32)


class TestSfizzDetection(unittest.TestCase):
    def test_sfizz_absent_graceful(self):
        with mock.patch.object(sfz_render, "sfizz_binary", return_value=None):
            self.assertFalse(sfz_render.sfizz_available())
            res = sfz_render.render_track_sfz(
                {"role": "chords", "notes": [{"grid_beat": 0.0, "duration_beats": 1.0, "pitch": 60, "velocity": 100}]},
                sfz_path="/tmp/fake.sfz", cache_dir=tempfile.mkdtemp())
            self.assertFalse(res["ok"])
            self.assertFalse(res["available"])

    def test_check_render_workers_in_verify_install(self):
        from verify_install import check_render_workers
        w = check_render_workers(ROOT)
        self.assertIn("sfizz_available", w)
        self.assertIn("vst_available", w)


class TestTrackMidi(unittest.TestCase):
    def test_build_track_midi_expressive(self):
        import mido
        track_ir = {"role": "chords", "notes": [
            {"grid_beat": 0.0, "duration_beats": 1.0, "pitch": 60, "velocity": 100,
             "expression": {"timing_offset_beats": 0.01, "velocity_delta": 10, "gate_scale": 0.9}},
            {"grid_beat": 1.0, "duration_beats": 1.0, "pitch": 64, "velocity": 90},
        ]}
        with tempfile.TemporaryDirectory() as td:
            mid = os.path.join(td, "t.mid")
            sfz_render.build_track_midi(track_ir, 128.0, mid, role="chords")
            m = mido.MidiFile(mid)
            msgs = [msg for tr in m.tracks for msg in tr]
            note_ons = [msg for msg in msgs if msg.type == "note_on" and msg.velocity > 0]
            ccs = [msg for msg in msgs if msg.type == "control_change"]
            self.assertEqual(len(note_ons), 2)
            self.assertTrue(all(1 <= msg.velocity <= 127 for msg in note_ons))
            self.assertTrue(any(c.control == 64 for c in ccs))

    def test_velocity_clamped(self):
        onset, dur, pitch, vel = sfz_render._norm_note(
            {"grid_beat": 0.0, "duration_beats": 1.0, "pitch": 60, "velocity": 200,
             "expression": {"velocity_delta": 50}})
        self.assertEqual(vel, 127)


class TestRenderTrackSfzMocked(unittest.TestCase):
    def _fake_sfizz(self, out_wav: str, sr: int = 48000) -> None:
        t = np.arange(int(0.5 * sr)) / sr
        sig = 0.5 * np.sin(2 * np.pi * 220 * t) * np.exp(-t)
        sf.write(out_wav, sig.astype(np.float32), sr)

    def test_render_with_mocked_binary_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            sfz_path = os.path.join(td, "bank.sfz")
            with open(sfz_path, "w") as fh:
                fh.write("<region> sample=kick.wav lokey=0 hikey=127\n")
            bin_path = os.path.join(td, "sfizz_render")
            with open(bin_path, "w") as fh:
                fh.write("#!/bin/sh\n")
            os.chmod(bin_path, 0o755)
            calls = {"n": 0}

            def fake_run(cmd, capture_output=True, text=True, timeout=None):
                calls["n"] += 1
                out = cmd[cmd.index("--wav") + 1]
                self._fake_sfizz(out)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            import subprocess
            track_ir = {"role": "chords", "notes": [
                {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 60, "velocity": 100}]}
            with mock.patch.object(sfz_render, "sfizz_binary", return_value=bin_path), \
                 mock.patch.object(sfz_render.subprocess, "run", side_effect=fake_run):
                res = sfz_render.render_track_sfz(track_ir, sfz_path, bpm=128.0, total_beats=4.0,
                                                  sample_rate=48000, cache_dir=os.path.join(td, "cache"))
                self.assertTrue(res["ok"], res)
                self.assertFalse(res["cache_hit"])
                self.assertTrue(os.path.isfile(res["wav_path"]))
                info = sf.info(res["wav_path"])
                self.assertEqual(info.samplerate, 48000)
                self.assertIn("PCM_24", info.subtype)
                expected_dur = 4.0 * 60.0 / 128.0 + 3.0
                self.assertAlmostEqual(info.duration, expected_dur, places=1)
                res2 = sfz_render.render_track_sfz(track_ir, sfz_path, bpm=128.0, total_beats=4.0,
                                                   sample_rate=48000, cache_dir=os.path.join(td, "cache"))
                self.assertTrue(res2["cache_hit"])
                self.assertEqual(calls["n"], 1)
                self.assertLessEqual(res["peak_dbfs"], -3.0)

    def test_render_failure_graceful(self):
        with tempfile.TemporaryDirectory() as td:
            sfz_path = os.path.join(td, "bank.sfz")
            with open(sfz_path, "w") as fh:
                fh.write("<region> sample=x.wav\n")
            bin_path = os.path.join(td, "sfizz_render")
            with open(bin_path, "w") as fh:
                fh.write("#!/bin/sh\nexit 3\n")
            os.chmod(bin_path, 0o755)
            import subprocess

            def fake_run(cmd, capture_output=True, text=True, timeout=None):
                return subprocess.CompletedProcess(cmd, 3, "", "boom")

            with mock.patch.object(sfz_render, "sfizz_binary", return_value=bin_path), \
                 mock.patch.object(sfz_render.subprocess, "run", side_effect=fake_run):
                res = sfz_render.render_track_sfz({"role": "lead", "notes": []}, sfz_path,
                                                  cache_dir=os.path.join(td, "cache"))
                self.assertFalse(res["ok"])
                self.assertTrue(res["available"])
                self.assertIn("boom", res["error"])


class TestBlueprintStemIntegration(unittest.TestCase):
    def test_render_sfz_stems_for_blueprint(self):
        with tempfile.TemporaryDirectory() as td:
            sfz_path = os.path.join(td, "Intimate Piano.sfz")
            with open(sfz_path, "w") as fh:
                fh.write("<region> sample=p.wav lokey=0 hikey=127\n")
            bp = {
                "bpm": 128.0, "seed": 4207,
                "tracks": [
                    {"name": "Chords", "role": "chords", "source_type": "sfz", "sfz_path": sfz_path, "mixer_track": 5},
                    {"name": "Kick", "role": "drums", "source_type": "sample", "sample_path": "/tmp/k.wav", "mixer_track": 1},
                ],
            }
            sir = {"tracks": {"Chords": {"role": "chords", "notes": [
                {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 50, "velocity": 90},
                {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 53, "velocity": 90},
                {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 57, "velocity": 90}]}}}
            with mock.patch.object(sfz_render, "sfizz_binary", return_value=None):
                rep = sfz_render.render_sfz_stems_for_blueprint(td, bp, score_ir=sir)
                self.assertFalse(rep["available"])
                self.assertEqual(len(rep["skipped"]), 1)
                self.assertEqual(rep["skipped"][0]["reason"], "sfizz_render_not_installed")


class TestSfzIndexingHygiene(unittest.TestCase):
    def _db(self, td: str) -> sqlite3.Connection:
        db = os.path.join(td, "samples.db")
        return ui.init_db(db)

    def test_schema_v3_columns_and_hygiene_rules(self):
        with tempfile.TemporaryDirectory() as td:
            conn = self._db(td)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(sound_assets)").fetchall()}
            for c in ("instrument_family", "allowed_roles_json", "is_multisampled", "pleasantness_score"):
                self.assertIn(c, cols)
            fam, roles, ms = ui.sfz_instrument_family(os.path.join(ROOT, "soundbanks", "sfz", "merry-orks", "ork_vocals.sfz"))
            self.assertEqual(fam, "vocal_sfx")
            self.assertEqual(roles, ["fx"])
            fam2, roles2, _ = ui.sfz_instrument_family(os.path.join(ROOT, "soundbanks", "sfz", "headroom-piano", "Intimate Piano.sfz"))
            self.assertEqual(fam2, "piano")
            self.assertIn("keys", roles2)
            ok, _ = ui.asset_allowed_for_role({"allowed_roles_json": json.dumps(["fx"])}, "pad")
            self.assertFalse(ok)
            ok, _ = ui.asset_allowed_for_role({"allowed_roles_json": json.dumps(["keys", "pad", "lead"])}, "keys")
            self.assertTrue(ok)
            conn.close()

    def test_merry_orks_banned_from_melodic_roles(self):
        with tempfile.TemporaryDirectory() as td:
            conn = self._db(td)
            merry = os.path.join(ROOT, "soundbanks", "sfz", "merry-orks", "ork_vocals.sfz")
            piano = os.path.join(ROOT, "soundbanks", "sfz", "headroom-piano", "Intimate Piano.sfz")
            for path, role in ((merry, "pad"), (piano, "keys")):
                fam, roles, ms = ui.sfz_instrument_family(path)
                ui.index_audio_array(
                    conn, _piano_like(0.1), 22050,
                    asset_id="t_" + os.path.basename(path), file_path=path,
                    source_type="sfz_instrument", role_category=role,
                    instrument_family=fam, allowed_roles=roles, is_multisampled=ms,
                    compute_embedding=False)
            rows = [dict(r) for r in conn.execute("SELECT * FROM sound_assets WHERE source_type='sfz_instrument'")]
            self.assertEqual(len(rows), 2)
            melodic = ui.filter_role_compatible(rows, "pad")
            paths = [r["file_path"] for r in melodic]
            self.assertNotIn(merry, paths)
            self.assertIn(piano, paths)
            conn.close()

    def test_prefer_sfz_for_intent_excludes_vocal_sfx(self):
        import palette_selector as ps
        with tempfile.TemporaryDirectory() as td:
            conn = self._db(td)
            merry = os.path.join(ROOT, "soundbanks", "sfz", "merry-orks", "ork_dialogue.sfz")
            piano = os.path.join(ROOT, "soundbanks", "sfz", "headroom-piano", "Headroom Piano.sfz")
            for path, role, warmth in ((merry, "pad", 99.0), (piano, "keys", 50.0)):
                fam, roles, ms = ui.sfz_instrument_family(path)
                ui.index_audio_array(
                    conn, _piano_like(0.1), 22050,
                    asset_id="p_" + os.path.basename(path), file_path=path,
                    source_type="sfz_instrument", role_category=role,
                    instrument_family=fam, allowed_roles=roles, is_multisampled=ms,
                    compute_embedding=False)
                conn.execute("UPDATE sound_assets SET ac_warmth=?, ac_depth=50, ac_roughness=5 WHERE asset_id=?",
                             (warmth, "p_" + os.path.basename(path)))
            conn.commit()
            pref = ps.prefer_sfz_for_intent(conn, "dark melodic trap piano strings moody rap")
            self.assertIsNotNone(pref)
            for key in ("harmony", "lead"):
                if key in pref:
                    self.assertNotIn("merry-orks", pref[key]["file_path"])
            conn.close()


class TestFetchCuratedSfz(unittest.TestCase):
    def test_dry_run_no_network(self):
        import fetch_curated_sfz as fcs
        with tempfile.TemporaryDirectory() as td:
            results = [fcs.fetch_pack(p, td, dry_run=True) for p in fcs.CURATED_SFZ_PACKS]
            self.assertTrue(all(r["status"] == "dry-run" for r in results))
            self.assertTrue(all(r["license"] in ("CC0-1.0", "MIT", "BSD-2-Clause", "BSD-3-Clause") for r in results))

    def test_pack_without_checksum_refused(self):
        import fetch_curated_sfz as fcs
        with tempfile.TemporaryDirectory() as td:
            res = fcs.fetch_pack({"id": "x", "license": "CC0-1.0", "url": "https://example.invalid/x.zip", "sha256": ""}, td)
            self.assertEqual(res["status"], "skipped_no_checksum")


if __name__ == "__main__":
    unittest.main()
