#!/usr/bin/env python3
"""Tests de non-régression — sélection réelle des presets synthés `gl.*` et protection des filtres.

Couvre les 4 causes racines identifiées sur `projects/rap_1min` :
  1. `palette_builder` charge les vrais presets indexés de `synth_presets` (CLAP 512-d,
     centroïde mesuré, tags) au lieu de 3 stubs sans preset ;
  2. `prod_server._resolve_palette` utilise réellement les presets sélectionnés (variés par
     intention et seed, zéro doublon entre pistes) au lieu de tout écraser par le fallback
     statique `pick_gl_plugin` (`Velvet Pad` + `Glass Pluck` identiques sur tous les morceaux) ;
  3. `blueprint_enricher.clamp_cutoff_lpf_floors` et `blueprint_safety` ne forcent PAS le
     filtre interne d'un synthé soustractif (`gl.analog`, `gl.dcosynth`, `gl.warmsynth`,
     `gl.sawswarm`, `gl.twinva`, `gl.wavetable`) à 6500/9000 Hz (ce qui ouvrait les dents de
     scie en grand et rendait Pad et Lead criards) ;
  4. `sample_fit_guard._soft_tonal_params` préserve le filtre d'usine des presets soustractifs
     quand aucun override explicite n'est demandé.
"""
from __future__ import annotations

import copy
import os
import sqlite3
import sys
import tempfile
import unittest

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
AUDIO_INDEX = os.path.join(ROOT, "mcp-servers", "audio-index")
PROD = os.path.join(ROOT, "mcp-servers", "ai-studio-prod")
for _d in (SCRIPTS, AUDIO_INDEX, PROD):
    if _d not in sys.path:
        sys.path.insert(0, _d)


class TestSubtractiveCutoffProtection(unittest.TestCase):
    """Un filtre interne de synthé soustractif (ex. gl.analog 1500/2200 Hz) ne doit JAMAIS
    être relevé à 6500/9000 Hz par `clamp_cutoff_lpf_floors` ni signalé à tort."""

    def test_enricher_preserves_subtractive_cutoffs_and_clamps_additive(self):
        from blueprint_enricher import enrich_blueprint

        bp = {
            "title": "sub_test",
            "key": "D",
            "bpm": 128.0,
            "mix_profile": "trap_rap",
            "emotion_vector": {"valence": -0.55, "tension": 0.68, "energy": 0.75, "depth": 0.72},
            "structure": [
                {"section": "intro", "start_bar": 1, "bars": 4, "energy": 0.4},
                {"section": "chorus", "start_bar": 5, "bars": 8, "energy": 0.85},
            ],
            "tracks": [
                {
                    "name": "pad",
                    "role": "chords",
                    "source_type": "gridline_native",
                    "plugin": "gl.analog",
                    "preset": "Velvet Pad",
                    "plugin_params": {"cutoff_hz": 1500.0, "attack_ms": 240.0, "release_ms": 1200.0},
                },
                {
                    "name": "lead",
                    "role": "lead",
                    "source_type": "gridline_native",
                    "plugin": "gl.analog",
                    "preset": "Glass Pluck",
                    "plugin_params": {"cutoff_hz": 2200.0, "attack_ms": 8.0, "release_ms": 400.0},
                },
                {
                    "name": "counter",
                    "role": "lead",
                    "source_type": "gridline_native",
                    "plugin": "gl.additive",
                    "plugin_params": {"cutoff_hz": 4200.0},
                },
            ],
        }
        out, _rep = enrich_blueprint(bp)
        by_name = {t["name"]: t for t in out["tracks"]}
        self.assertEqual(by_name["pad"]["plugin_params"]["cutoff_hz"], 1500.0)
        self.assertEqual(by_name["lead"]["plugin_params"]["cutoff_hz"], 2200.0)
        self.assertGreaterEqual(by_name["counter"]["plugin_params"]["cutoff_hz"], 9000.0)

    def test_blueprint_safety_no_false_warning_on_subtractive_preset(self):
        from blueprint_safety import blueprint_musical_safety_issues

        bp = {
            "key": "D",
            "bpm": 128.0,
            "tracks": [
                {
                    "name": "pad",
                    "role": "chords",
                    "source_type": "gridline_native",
                    "plugin": "gl.analog",
                    "preset": "Velvet Pad",
                    "plugin_params": {"cutoff_hz": 1500.0},
                },
                {
                    "name": "lead",
                    "role": "lead",
                    "source_type": "gridline_native",
                    "plugin": "gl.analog",
                    "preset": "Glass Pluck",
                    "plugin_params": {"cutoff_hz": 2200.0},
                },
            ],
        }
        issues = blueprint_musical_safety_issues(bp)
        cutoff_warns = [i for i in issues if i.get("code") == "cutoff_below_lpf_floor"]
        self.assertEqual(cutoff_warns, [], f"Faux warnings cutoff sur synthé soustractif: {cutoff_warns}")

    def test_soft_tonal_params_preserves_subtractive_factory_filter(self):
        from sample_fit_guard import _soft_tonal_params

        p = _soft_tonal_params(
            "pad_atmosphere",
            {"attack_ms": 220.0, "release_ms": 1100.0},
            valence=-0.6,
            plugin="gl.dcosynth",
            has_preset=True,
        )
        self.assertNotIn("cutoff_hz", p, "Ne pas injecter cutoff_hz=6500 sur un preset soustractif")


class TestSynthPresetSelection(unittest.TestCase):
    """Sélection réelle depuis `synth_presets` : diversité par intention et seed, zéro doublon."""

    def _has_real_presets_db(self) -> bool:
        from indexer import DEFAULT_DB_PATH

        if not os.path.isfile(DEFAULT_DB_PATH):
            return False
        conn = sqlite3.connect(DEFAULT_DB_PATH)
        try:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='synth_presets'"
            ).fetchone()
            if not row:
                return False
            cnt = conn.execute("SELECT COUNT(*) FROM synth_presets").fetchone()[0]
            return cnt > 0
        finally:
            conn.close()

    def test_palette_builder_loads_indexed_synth_presets(self):
        if not self._has_real_presets_db():
            self.skipTest("table synth_presets absente")
        from indexer import DEFAULT_DB_PATH
        from palette_builder import propose_palettes

        res = propose_palettes(
            mix_profile="trap_rap",
            emotion_vector={"valence": -0.55, "tension": 0.68, "energy": 0.75, "depth": 0.72},
            target_key="D minor",
            roles=["chord_keys", "pad_atmosphere", "lead_melody", "bass_sub", "kick", "snare_clap", "hihat_perc"],
            db_path=DEFAULT_DB_PATH,
            bpm=128.0,
            include_pool=True,
            intent="dark melodic trap piano strings 808 moody rap",
        )
        synth_pool = res.get("synth_pool") or {}
        for r in ("chord_keys", "pad_atmosphere", "lead_melody"):
            self.assertGreaterEqual(len(synth_pool.get(r) or []), 3, f"synth_pool[{r}] trop pauvre")
            for item in synth_pool[r]:
                self.assertTrue(item.get("preset"), f"preset manquant sur {item}")
                pname_l = str(item["preset"]).lower()
                self.assertNotIn("init", pname_l)
                self.assertNotIn("gated", pname_l)
        # Les 3 palettes doivent proposer des presets réels (pas None) sur pad et lead
        pad_presets = set()
        lead_presets = set()
        for pal in res["palettes"]:
            for s in pal["slots"]:
                if s["role"] == "pad_atmosphere" and s["source_type"] == "gridline_native":
                    self.assertTrue(s.get("preset"))
                    pad_presets.add((s["plugin"], s["preset"]))
                if s["role"] == "lead_melody" and s["source_type"] == "gridline_native":
                    self.assertTrue(s.get("preset"))
                    lead_presets.add((s["plugin"], s["preset"]))
        self.assertGreaterEqual(len(pad_presets), 2, f"Pads identiques sur toutes les palettes: {pad_presets}")
        self.assertGreaterEqual(len(lead_presets), 2, f"Leads identiques sur toutes les palettes: {lead_presets}")

    def test_resolve_palette_varies_presets_across_intents_and_seeds(self):
        if not self._has_real_presets_db():
            self.skipTest("table synth_presets absente")
        import prod_server

        def _make_bp(seed: int, prof: str, val: float, intent: str) -> dict:
            return {
                "title": f"test_{seed}",
                "genre": prof,
                "mix_profile": prof,
                "has_drums": True,
                "seed": seed,
                "emotion_vector": {"valence": val, "tension": 0.65, "energy": 0.75, "depth": 0.7},
                "intent": intent,
                "bpm": 128.0,
                "key": "D",
                "harmonic_core": {"key": "D", "mode": "minor"},
                "tracks": [
                    {"name": "chords", "role": "chords", "source_type": "gridline_native", "plugin": "gl.keys", "mixer_track": 1},
                    {"name": "pad", "role": "chords", "source_type": "gridline_native", "plugin": "gl.analog", "mixer_track": 2},
                    {"name": "arp", "role": "counter", "source_type": "gridline_native", "plugin": "gl.additive", "mixer_track": 3},
                    {"name": "lead", "role": "lead", "source_type": "gridline_native", "plugin": "gl.analog", "mixer_track": 4},
                    {"name": "bass", "role": "bass", "source_type": "gridline_native", "plugin": "gl.analog", "mixer_track": 5},
                    {"name": "kick", "role": "drums", "source_type": "gridline_native", "plugin": "gl.kick", "mixer_track": 6},
                ],
            }

        configs = [
            (4207, "trap_rap", -0.55, "dark melodic trap piano strings 808 moody rap"),
            (1407, "trap_rap", -0.75, "cold dark minimal synth pad drone atmospheric dark trap 808 sparse pluck"),
            (2026, "lofi_chill", 0.10, "warm soulful boom bap jazz rap rhodes piano acoustic bass"),
        ]
        signatures = set()
        with tempfile.TemporaryDirectory() as td:
            for seed, prof, val, intent in configs:
                proj = os.path.join(td, f"p_{seed}")
                os.makedirs(proj, exist_ok=True)
                bp = _make_bp(seed, prof, val, intent)
                out = prod_server._resolve_palette(proj, bp, "auto", intent=intent)
                self.assertTrue(out.get("resolved"), out)
                by_name = {t["name"]: t for t in bp["tracks"]}
                chosen_pairs = []
                real_sig = []
                for nm in ("chords", "pad", "arp", "lead"):
                    t = by_name[nm]
                    src_type = t.get("source_type")
                    if src_type == "gridline_native":
                        self.assertTrue(t.get("preset"), f"{nm} sans preset pour {intent}")
                        chosen_pairs.append((t["plugin"], t["preset"]))
                    src_id = os.path.basename(str(t.get("sfz_path") or t.get("sample_path") or t.get("preset") or t.get("plugin") or ""))
                    real_sig.append((src_type, src_id))
                # Zéro doublon de (plugin, preset) entre chords/pad/arp/lead dans un même morceau
                self.assertEqual(len(chosen_pairs), len(set(chosen_pairs)), f"Doublon preset dans {chosen_pairs}")
                signatures.add(tuple(real_sig))
        self.assertGreaterEqual(len(signatures), 3, "Les 3 intentions doivent produire 3 sélections distinctes")

    def test_resolve_palette_synth_fallback_varies_presets(self):
        if not self._has_real_presets_db():
            self.skipTest("table synth_presets absente")
        import prod_server
        from unittest import mock

        def _make_bp(seed: int, prof: str, val: float, intent: str) -> dict:
            return {
                "title": f"syn_{seed}",
                "genre": prof,
                "mix_profile": prof,
                "has_drums": True,
                "seed": seed,
                "emotion_vector": {"valence": val, "tension": 0.65, "energy": 0.75, "depth": 0.7},
                "intent": intent,
                "bpm": 128.0,
                "key": "D",
                "harmonic_core": {"key": "D", "mode": "minor"},
                "tracks": [
                    {"name": "chords", "role": "chords", "source_type": "gridline_native", "plugin": "gl.keys", "mixer_track": 1},
                    {"name": "pad", "role": "chords", "source_type": "gridline_native", "plugin": "gl.analog", "mixer_track": 2},
                    {"name": "arp", "role": "counter", "source_type": "gridline_native", "plugin": "gl.additive", "mixer_track": 3},
                    {"name": "lead", "role": "lead", "source_type": "gridline_native", "plugin": "gl.analog", "mixer_track": 4},
                    {"name": "bass", "role": "bass", "source_type": "gridline_native", "plugin": "gl.analog", "mixer_track": 5},
                    {"name": "kick", "role": "drums", "source_type": "gridline_native", "plugin": "gl.kick", "mixer_track": 6},
                ],
            }

        configs = [
            (4207, "trap_rap", -0.55, "dark melodic trap piano strings 808 moody rap"),
            (1407, "trap_rap", -0.75, "cold dark minimal synth pad drone atmospheric dark trap 808 sparse pluck"),
            (2026, "lofi_chill", 0.10, "warm soulful boom bap jazz rap rhodes piano acoustic bass"),
        ]
        signatures = set()
        # Projet verrouillé sans Samples/ locaux : force le chemin 100 % synth_presets
        with tempfile.TemporaryDirectory() as td, mock.patch("sfz_render.python_sfz_available", return_value=False):
            for seed, prof, val, intent in configs:
                proj = os.path.join(td, f"p_{seed}")
                os.makedirs(os.path.join(proj, "Samples"), exist_ok=True)
                bp = _make_bp(seed, prof, val, intent)
                out = prod_server._resolve_palette(proj, bp, "auto", intent=intent)
                self.assertTrue(out.get("resolved"), out)
                by_name = {t["name"]: t for t in bp["tracks"]}
                chosen_pairs = []
                for nm in ("chords", "pad", "arp", "lead"):
                    t = by_name[nm]
                    self.assertEqual(t.get("source_type"), "gridline_native")
                    self.assertTrue(t.get("preset"), f"{nm} sans preset pour {intent}")
                    chosen_pairs.append((t["plugin"], t["preset"]))
                self.assertEqual(len(chosen_pairs), len(set(chosen_pairs)), f"Doublon preset dans {chosen_pairs}")
                signatures.add(tuple(chosen_pairs))
        self.assertGreaterEqual(len(signatures), 3, "Les 3 intentions synthétiques doivent produire 3 sélections distinctes")


if __name__ == "__main__":
    unittest.main()
