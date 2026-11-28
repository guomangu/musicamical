#!/usr/bin/env python3
"""Phase 9 Lot 2 — rendu headless multi-samplé SFZ via `sfizz_render`.

Licence : `sfztools/sfizz` est BSD-2-Clause — le binaire est invoqué UNIQUEMENT comme
sous-processus externe (CLI) ; aucun code source sfizz n'est copié dans ce dépôt.
Repli gracieux : si aucun binaire `sfizz_render`/`sfizz` n'est installé, `sfizz_available()`
retourne False et `render_track_sfz` renvoie `{"ok": False, "available": False}` sans erreur.

Contrat de `render_track_sfz(track_ir, sfz_path, ...)` (spec §2.1) :
  1. MIDI expressif 480 PPQ depuis `track_ir["notes"]` (grid_beat + timing_offset_beats,
     velocity clamp [1,127], gate_scale ; CC64 sustain avec relâchement 30 ms par changement
     d'accord pour les rôles chords piano/rhodes ; CC11 en arc sur les notes tenues pad/strings) ;
  2. clé de cache SHA-256 (sfz_path + hash_sfz + midi_bytes + sample_rate + tail_seconds) ;
  3. invocation `sfizz_render --sfz ... --midi ... --wav ... --samplerate 48000 --quality 2`,
     puis trim/pad à la longueur exacte + tail, suppression du DC offset, peak ≤ -3 dBFS.

`render_probe(sfz_path)` rend la sonde standardisée 2 mesures @ 120 BPM (Cm7 tenu +
4 notes en D mineur, vélocité 80) utilisée pour l'indexation sémantique réelle (spec §2.3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

SFIZZ_BINARIES = ("sfizz_render", "sfizz")
PPQ = 480
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_TAIL_S = 3.0
PEAK_SAFETY_DBFS = -3.0


def sfizz_binary() -> str | None:
    """Chemin du binaire sfizz disponible (variable d'env prioritaire)."""
    env_bin = os.environ.get("SFIZZ_RENDER_BIN") or os.environ.get("SFIZZ_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for name in SFIZZ_BINARIES:
        p = shutil.which(name)
        if p:
            return p
    return None


def sfizz_available() -> bool:
    return sfizz_binary() is not None


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_note(ev: dict[str, Any]) -> tuple[float, float, int, float]:
    """(onset_beats, duration_beats, pitch, velocity) depuis une note ScoreIR ou plate."""
    expr = ev.get("expression") or {}
    onset = float(ev.get("grid_beat", ev.get("start", 0.0))) + float(expr.get("timing_offset_beats", 0.0))
    dur = float(ev.get("duration_beats", ev.get("length", ev.get("duration", 0.25)))) * float(expr.get("gate_scale", 1.0))
    pitch = int(ev.get("pitch", 60))
    vel = int(round(float(ev.get("velocity", 100)) + float(expr.get("velocity_delta", 0.0))))
    return onset, max(dur, 1.0 / PPQ), pitch, max(1, min(127, vel))


def build_track_midi(
    track_ir: dict[str, Any],
    bpm: float,
    out_path: str,
    role: str = "",
    ppq: int = PPQ,
) -> str:
    """Écrit un fichier .mid temporaire expressif (mido) depuis un extrait de score_ir.json."""
    import mido

    notes_raw = track_ir.get("notes") or track_ir.get("events") or []
    parsed = [_norm_note(ev) for ev in notes_raw if isinstance(ev, dict) and ev.get("pitch") is not None
              and int(ev.get("pitch", -1)) >= 0]
    parsed.sort(key=lambda n: n[0])
    mid = mido.MidiFile(ticks_per_beat=ppq)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tempo = mido.bpm2tempo(float(bpm))
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    role_l = str(role or track_ir.get("role") or "").lower()
    is_chords = any(k in role_l for k in ("chord", "keys", "piano", "rhodes"))
    is_pad = any(k in role_l for k in ("pad", "string", "drone", "atmosphere"))
    events: list[tuple[int, str, Any]] = []
    chord_changes: list[int] = []
    prev_onset = None
    for onset, dur, pitch, vel in parsed:
        on_t = int(round(onset * ppq))
        off_t = int(round((onset + dur) * ppq))
        events.append((on_t, "on", (pitch, vel)))
        events.append((max(off_t, on_t + 1), "off", (pitch, 0)))
        if is_chords and prev_onset is not None and abs(onset - prev_onset) > 1e-6:
            chord_changes.append(on_t)
        prev_onset = onset if prev_onset is None or abs(onset - prev_onset) <= 1e-6 else onset
    if is_chords:
        for ct in chord_changes:
            events.append((ct, "cc64_off", None))
            events.append((ct + max(1, int(0.030 * ppq * float(bpm) / 60.0)), "cc64_on", None))
    if is_pad:
        held = [(o, d, p, v) for o, d, p, v in parsed if d >= 2.0]
        if held:
            t0 = int(round(min(o for o, *_ in held) * ppq))
            t1 = int(round(max(o + d for o, d, *_ in held) * ppq))
            steps = 8
            for i in range(steps + 1):
                t = t0 + (t1 - t0) * i // steps
                val = int(70 + 40 * (i / steps))
                events.append((t, "cc11", max(1, min(127, val))))
    end_beats = max((o + d for o, d, _p, _v in parsed), default=0.0)
    events.append((int(round(end_beats * ppq)) + ppq, "end", None))
    _order = {"cc64_off": 0, "off": 1, "on": 2, "cc11": 3, "cc64_on": 4, "end": 5}
    events.sort(key=lambda e: (e[0], _order.get(e[1], 9)))
    last = 0
    for t, kind, payload in events:
        dt = max(0, t - last)
        last = t
        if kind == "on":
            tr.append(mido.Message("note_on", note=payload[0], velocity=payload[1], time=dt))
        elif kind == "off":
            tr.append(mido.Message("note_off", note=payload[0], velocity=0, time=dt))
        elif kind == "cc64_on":
            tr.append(mido.Message("control_change", control=64, value=127, time=dt))
        elif kind == "cc64_off":
            tr.append(mido.Message("control_change", control=64, value=0, time=dt))
        elif kind == "cc11":
            tr.append(mido.Message("control_change", control=11, value=payload, time=dt))
        else:
            tr.append(mido.MetaMessage("end_of_track", time=dt))
    mid.save(out_path)
    return out_path


def _cache_key(sfz_path: str, midi_bytes: bytes, sample_rate: int, tail_seconds: float) -> str:
    h = hashlib.sha256()
    h.update(os.path.abspath(sfz_path).encode("utf-8"))
    try:
        h.update(_file_sha256(sfz_path).encode("ascii"))
    except Exception:
        h.update(str(os.path.getmtime(sfz_path)).encode("ascii"))
    h.update(midi_bytes)
    h.update(str(int(sample_rate)).encode("ascii"))
    h.update(f"{float(tail_seconds):.3f}".encode("ascii"))
    return h.hexdigest()


def _postprocess_wav(src_wav: str, dst_wav: str, total_s: float, sample_rate: int) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(src_wav, dtype="float64", always_2d=True)
    if sr != sample_rate:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sample_rate), int(sr))
        audio = resample_poly(audio, sample_rate // g, sr // g, axis=0)
        sr = sample_rate
    target = int(round(total_s * sr))
    if audio.shape[0] < target:
        pad = np.zeros((target - audio.shape[0], audio.shape[1]))
        audio = np.vstack([audio, pad])
    else:
        audio = audio[:target]
    audio = audio - audio.mean(axis=0, keepdims=True)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    peak_dbfs = 20.0 * (float(np.log10(peak)) if peak > 1e-9 else -120.0)
    if peak > 10.0 ** (PEAK_SAFETY_DBFS / 20.0):
        audio = audio * (10.0 ** (PEAK_SAFETY_DBFS / 20.0) / peak)
        peak_dbfs = PEAK_SAFETY_DBFS
    os.makedirs(os.path.dirname(os.path.abspath(dst_wav)), exist_ok=True)
    sf.write(dst_wav, audio, sr, subtype="PCM_24")
    return {"duration_s": round(audio.shape[0] / sr, 4), "peak_dbfs": round(peak_dbfs, 2), "sr": sr}


def render_track_sfz(
    track_ir: dict[str, Any],
    sfz_path: str,
    bpm: float = 128.0,
    total_beats: float | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    tail_seconds: float = DEFAULT_TAIL_S,
    seed: int = 0,
    cache_dir: str | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Rend un extrait de piste en stem WAV via sfizz_render (cache SHA-256 déterministe)."""
    if not sfz_path or not os.path.isfile(sfz_path):
        return {"ok": False, "available": sfizz_available(), "error": "sfz_path_missing"}
    binary = sfizz_binary()
    if binary is None:
        return {"ok": False, "available": False, "error": "sfizz_render_not_installed"}
    notes_raw = track_ir.get("notes") or track_ir.get("events") or []
    if not total_beats:
        total_beats = max((_norm_note(ev)[0] + _norm_note(ev)[1] for ev in notes_raw if isinstance(ev, dict)), default=4.0) + 1.0
    total_s = float(total_beats) * 60.0 / float(bpm) + float(tail_seconds)
    cache_dir = cache_dir or os.path.join(ROOT, ".cache", "sfz_render")
    os.makedirs(cache_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sfz midi") as td:
        mid_path = os.path.join(td, "track.mid")
        build_track_midi(track_ir, bpm, mid_path, role=str(track_ir.get("role") or ""))
        with open(mid_path, "rb") as fh:
            midi_bytes = fh.read()
    key = _cache_key(sfz_path, midi_bytes, sample_rate, tail_seconds)
    out_wav = os.path.join(cache_dir, f"{key[:16]}.wav")
    if os.path.isfile(out_wav):
        import soundfile as sf
        info = sf.info(out_wav)
        return {"ok": True, "available": True, "wav_path": out_wav, "cache_hit": True,
                "duration_s": round(float(info.duration), 4), "cache_key": key}
    with tempfile.TemporaryDirectory(prefix="sfz_render_") as td:
        raw_wav = os.path.join(td, "raw.wav")
        mid_path = os.path.join(td, "track.mid")
        build_track_midi(track_ir, bpm, mid_path, role=str(track_ir.get("role") or ""))
        cmd = [binary, "--sfz", os.path.abspath(sfz_path), "--midi", mid_path, "--wav", raw_wav,
               "--samplerate", str(int(sample_rate)), "--quality", "2"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            return {"ok": False, "available": True, "error": "timeout", "cmd": cmd[:2]}
        if proc.returncode != 0 or not os.path.isfile(raw_wav):
            return {"ok": False, "available": True, "error": (proc.stderr or proc.stdout or "sfizz_failed")[:300]}
        post = _postprocess_wav(raw_wav, out_wav, total_s, int(sample_rate))
    return {"ok": True, "available": True, "wav_path": out_wav, "cache_hit": False,
            "cache_key": key, "seed": int(seed), **post}


def render_probe(
    sfz_path: str,
    sample_rate: int = 22050,
    bpm: float = 120.0,
    cache_dir: str | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Sonde standardisée 2 mesures @ 120 BPM : accord Cm7 tenu + 4 notes mélodiques D mineur."""
    track_ir = {
        "role": "probe",
        "notes": [
            {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 48, "velocity": 80},
            {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 51, "velocity": 80},
            {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 55, "velocity": 80},
            {"grid_beat": 0.0, "duration_beats": 2.0, "pitch": 58, "velocity": 80},
            {"grid_beat": 2.0, "duration_beats": 0.5, "pitch": 62, "velocity": 80},
            {"grid_beat": 2.5, "duration_beats": 0.5, "pitch": 65, "velocity": 80},
            {"grid_beat": 3.0, "duration_beats": 0.5, "pitch": 69, "velocity": 80},
            {"grid_beat": 3.5, "duration_beats": 0.5, "pitch": 74, "velocity": 80},
        ],
    }
    return render_track_sfz(track_ir, sfz_path, bpm=bpm, total_beats=4.0,
                            sample_rate=sample_rate, tail_seconds=1.5,
                            cache_dir=cache_dir or os.path.join(ROOT, ".cache", "sfz_probe"),
                            timeout_s=timeout_s)


def render_sfz_stems_for_blueprint(
    project_dir: str,
    blueprint: dict[str, Any],
    score_ir: dict[str, Any] | None = None,
    cache_dir: str | None = None,
    bpm: float | None = None,
) -> dict[str, Any]:
    """Intégration song_builder (spec §2.2) : rend les pistes `source_type == "sfz"` en stems
    WAV 24-bit dans `<projet>/rendered_stems/` et renseigne `rendered_stem` + `muted_source`
    (la piste MIDI source reste conservée pour l'éditabilité Strudel)."""
    proj = os.path.abspath(os.path.expanduser(project_dir))
    out_dir = os.path.join(proj, "rendered_stems")
    os.makedirs(out_dir, exist_ok=True)
    sir = score_ir
    if sir is None:
        sir_path = os.path.join(proj, "score_ir.json")
        if os.path.isfile(sir_path):
            with open(sir_path, encoding="utf-8") as fh:
                sir = json.load(fh)
    sir_tracks = (sir or {}).get("tracks") or {}
    bpm_eff = float(bpm or (blueprint.get("bpm") or 120.0))
    beats = float((blueprint.get("structure") or {}).get("total_beats") or 64.0)
    report: dict[str, Any] = {"rendered": [], "skipped": [], "available": sfizz_available()}
    for tr in blueprint.get("tracks") or []:
        if not isinstance(tr, dict):
            continue
        st = str(tr.get("source_type") or "")
        sfz_path = tr.get("sfz_path") or ""
        if st != "sfz" and not sfz_path:
            continue
        name = str(tr.get("name") or tr.get("role") or "track")
        sir_track = sir_tracks.get(name) or sir_tracks.get(name.lower()) or {}
        track_ir = {"role": tr.get("role") or "", "notes": sir_track.get("notes") or []}
        if not sfz_path:
            report["skipped"].append({"track": name, "reason": "sfz_path_missing"})
            continue
        res = render_track_sfz(track_ir, sfz_path, bpm=bpm_eff, total_beats=beats,
                               cache_dir=cache_dir, seed=int(blueprint.get("seed") or 0))
        if res.get("ok"):
            stem = os.path.join(out_dir, f"{name}_sfz.wav")
            import shutil as _sh
            _sh.copyfile(res["wav_path"], stem)
            tr["source_type"] = "sfz"
            tr["rendered_stem"] = stem
            tr["muted_source"] = True
            report["rendered"].append({"track": name, "stem": stem, "cache_hit": res.get("cache_hit"),
                                       "duration_s": res.get("duration_s")})
        else:
            report["skipped"].append({"track": name, "reason": res.get("error"),
                                      "available": res.get("available")})
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Rendu headless SFZ via sfizz_render (sous-processus externe)")
    ap.add_argument("--sfz", required=True, help="chemin du .sfz")
    ap.add_argument("--notes", default="", help='JSON track_ir ex. {"notes":[{"grid_beat":0,"duration_beats":1,"pitch":60,"velocity":100}]}')
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--beats", type=float, default=4.0)
    ap.add_argument("--samplerate", type=int, default=DEFAULT_SAMPLE_RATE)
    ap.add_argument("--tail", type=float, default=DEFAULT_TAIL_S)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--probe", action="store_true", help="sonde standardisée 2 mesures @ 120 BPM")
    ap.add_argument("--check", action="store_true", help="affiche seulement la disponibilité de sfizz_render")
    args = ap.parse_args()
    if args.check:
        print(json.dumps({"sfizz_binary": sfizz_binary(), "available": sfizz_available()}))
        return 0 if sfizz_available() else 1
    if args.probe:
        res = render_probe(args.sfz, sample_rate=min(args.samplerate, 22050), bpm=120.0, cache_dir=args.cache_dir)
    else:
        track_ir = json.loads(args.notes) if args.notes else {"role": "", "notes": [
            {"grid_beat": 0.0, "duration_beats": 1.0, "pitch": 60, "velocity": 100}]}
        res = render_track_sfz(track_ir, args.sfz, bpm=args.bpm, total_beats=args.beats,
                               sample_rate=args.samplerate, tail_seconds=args.tail,
                               seed=args.seed, cache_dir=args.cache_dir)
    print(json.dumps(res, ensure_ascii=False, default=str))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
