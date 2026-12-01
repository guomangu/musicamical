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


def _cache_key(sfz_path: str, midi_bytes: bytes, sample_rate: int, tail_seconds: float,
               extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(os.path.abspath(sfz_path).encode("utf-8"))
    try:
        h.update(_file_sha256(sfz_path).encode("ascii"))
    except Exception:
        h.update(str(os.path.getmtime(sfz_path)).encode("ascii"))
    h.update(midi_bytes)
    h.update(str(int(sample_rate)).encode("ascii"))
    h.update(f"{float(tail_seconds):.3f}".encode("ascii"))
    if extra:
        h.update(extra.encode("utf-8"))
    return h.hexdigest()


_NOTE_NAME_PC = {
    "c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3, "e": 4, "fb": 4, "e#": 5,
    "f": 5, "f#": 6, "gb": 6, "g": 7, "g#": 8, "ab": 8, "a": 9, "a#": 10, "bb": 10,
    "b": 11, "cb": 11, "b#": 0,
}


def _parse_sfz_note(val: str, default: int = 60) -> int:
    s = str(val or "").strip().lower()
    if not s:
        return default
    try:
        return max(0, min(127, int(float(s))))
    except ValueError:
        pass
    import re
    m = re.match(r"^([a-g][#b]?)(-?\d+)$", s)
    if m:
        pc = _NOTE_NAME_PC.get(m.group(1))
        if pc is not None:
            octv = int(m.group(2))
            return max(0, min(127, (octv + 1) * 12 + pc))
    return default


def _expand_sfz_text(sfz_path: str, *, _seen: set[str] | None = None,
                     _defines: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """Préprocesseur SFZ léger : commentaires `//`, `#define $VAR VAL`, `#include "..."`."""
    import re
    abs_p = os.path.abspath(sfz_path)
    seen = set(_seen or ())
    if abs_p in seen or not os.path.isfile(abs_p):
        return "", dict(_defines or {})
    seen.add(abs_p)
    defines = dict(_defines or {})
    base_dir = os.path.dirname(abs_p)
    root_dir = base_dir
    for _ in range(3):
        if os.path.isdir(os.path.join(root_dir, "Samples")) or os.path.isdir(os.path.join(root_dir, "Data")):
            break
        root_dir = os.path.dirname(root_dir)

    out_chunks: list[str] = []
    with open(abs_p, encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = re.sub(r"//.*$", "", raw_line).strip()
            if not line:
                continue
            # Inline or standalone #define / #include (peuvent cohabiter sur une ligne <region>)
            pos = 0
            # Process #define sequentially on line
            while True:
                m_def = re.search(r"#define\s+(\$[A-Za-z0-9_]+)\s+(\S+)", line[pos:])
                if not m_def:
                    break
                k, v = m_def.group(1), m_def.group(2)
                for dk, dv in sorted(defines.items(), key=lambda kv: -len(kv[0])):
                    v = v.replace(dk, dv)
                defines[k] = v
                line = line[:pos + m_def.start()] + " " + line[pos + m_def.end():]
            for dk, dv in sorted(defines.items(), key=lambda kv: -len(kv[0])):
                line = line.replace(dk, dv)
            # Expand #include "..."
            while True:
                m_inc = re.search(r'#include\s+"([^"]+)"', line)
                if not m_inc:
                    break
                rel = m_inc.group(1).replace("\\", "/")
                cand = os.path.join(base_dir, rel)
                if not os.path.isfile(cand):
                    cand = os.path.join(root_dir, rel)
                inc_txt, defines = _expand_sfz_text(cand, _seen=seen, _defines=defines)
                line = line[:m_inc.start()] + " " + inc_txt + " " + line[m_inc.end():]
            if line.strip():
                out_chunks.append(line.strip())
    return "\n".join(out_chunks), defines


def _parse_sfz_opcodes(body: str) -> dict[str, str]:
    """Parse des opcodes `key=val` en préservant les espaces dans les chemins `sample=...`."""
    import re
    ops: dict[str, str] = {}
    matches = list(re.finditer(r"([A-Za-z0-9_.$]+)=", body))
    for i, m in enumerate(matches):
        k = m.group(1).lower()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        val = body[start:end].strip()
        ops[k] = val
    return ops


def parse_sfz_regions(sfz_path: str) -> dict[str, Any]:
    """Parse un fichier `.sfz` en régions résolues (`sample_abs`, key/vel/amp opcodes)."""
    import re
    txt, _ = _expand_sfz_text(sfz_path)
    if not txt:
        return {"default_path": "", "cc_defaults": {}, "regions": []}
    sfz_dir = os.path.dirname(os.path.abspath(sfz_path))
    headers = list(re.finditer(r"<(control|global|master|group|region|effect)>", txt, flags=re.IGNORECASE))
    default_path = ""
    cc_defaults: dict[int, float] = {7: 100.0, 10: 64.0}
    global_ops: dict[str, str] = {}
    master_ops: dict[str, str] = {}
    group_ops: dict[str, str] = {}
    regions: list[dict[str, Any]] = []
    group_counter = 0

    for i, hm in enumerate(headers):
        sec = hm.group(1).lower()
        body_start = hm.end()
        body_end = headers[i + 1].start() if i + 1 < len(headers) else len(txt)
        ops = _parse_sfz_opcodes(txt[body_start:body_end])
        if sec == "control":
            if "default_path" in ops:
                default_path = ops["default_path"].replace("\\", "/")
            for k, v in ops.items():
                m_cc = re.match(r"^set_(hd)?cc(\d+)$", k)
                if m_cc:
                    try:
                        val = float(v)
                        cc_defaults[int(m_cc.group(2))] = val * 127.0 if m_cc.group(1) else val
                    except ValueError:
                        pass
        elif sec == "global":
            global_ops = dict(ops)
            master_ops = {}
            group_ops = {}
        elif sec == "master":
            master_ops = dict(ops)
            group_ops = {}
        elif sec == "group":
            group_counter += 1
            group_ops = dict(ops)
            group_ops["_group_idx"] = str(group_counter)
        elif sec == "region":
            merged = {**global_ops, **master_ops, **group_ops, **ops}
            raw_sample = str(merged.get("sample") or "").replace("\\", "/").strip()
            if not raw_sample:
                continue
            rel = (default_path + raw_sample) if (default_path and not os.path.isabs(raw_sample)) else raw_sample
            sample_abs = os.path.normpath(os.path.join(sfz_dir, rel))
            if not os.path.isfile(sample_abs):
                # Repli insensible à la casse du dossier Samples/
                alt_rel = raw_sample
                cand2 = os.path.normpath(os.path.join(sfz_dir, alt_rel))
                if os.path.isfile(cand2):
                    sample_abs = cand2
            key_c = merged.get("key")
            lokey = _parse_sfz_note(merged.get("lokey", key_c or "0"), 0)
            hikey = _parse_sfz_note(merged.get("hikey", key_c or "127"), 127)
            keycenter = _parse_sfz_note(merged.get("pitch_keycenter", key_c or str((lokey + hikey) // 2)), 60)
            lovel = int(max(0, min(127, float(merged.get("lovel", 0)))))
            hivel = int(max(0, min(127, float(merged.get("hivel", 127)))))
            # CC filter check (loccN / hiccN)
            cc_ok = True
            for ck, cv in merged.items():
                mlo = re.match(r"^locc(\d+)$", ck)
                mhi = re.match(r"^hicc(\d+)$", ck)
                if mlo:
                    cc_num = int(mlo.group(1))
                    if cc_defaults.get(cc_num, 0.0) < float(cv) - 1e-6:
                        cc_ok = False
                elif mhi:
                    cc_num = int(mhi.group(1))
                    if cc_defaults.get(cc_num, 127.0) > float(cv) + 1e-6:
                        cc_ok = False
            if not cc_ok:
                continue
            vol_db = float(merged.get("volume", 0.0) or 0.0) + float(merged.get("group_volume", 0.0) or 0.0)
            regions.append({
                "sample": sample_abs,
                "lokey": min(lokey, hikey),
                "hikey": max(lokey, hikey),
                "pitch_keycenter": keycenter,
                "lovel": min(lovel, hivel),
                "hivel": max(lovel, hivel),
                "tune_ct": float(merged.get("tune", 0.0) or 0.0),
                "volume_db": vol_db,
                "pan": float(merged.get("pan", 0.0) or 0.0),
                "amp_veltrack": float(merged.get("amp_veltrack", 100.0) or 100.0),
                "ampeg_attack": float(merged.get("ampeg_attack", 0.004) or 0.004),
                "ampeg_hold": float(merged.get("ampeg_hold", 0.0) or 0.0),
                "ampeg_decay": float(merged.get("ampeg_decay", 0.0) or 0.0),
                "ampeg_sustain": float(merged.get("ampeg_sustain", 100.0) or 100.0),
                "ampeg_release": float(merged.get("ampeg_release", 0.45) or 0.45),
                "loop_mode": str(merged.get("loop_mode", "no_loop")).lower(),
                "group_idx": int(merged.get("_group_idx", 0) or 0),
                "group": str(merged.get("group", merged.get("_group_idx", 0))),
            })
    return {"default_path": default_path, "cc_defaults": cc_defaults, "regions": regions}


def python_sfz_available(sfz_path: str | None = None) -> bool:
    """True si le moteur Python SFZ (soundfile + parse_sfz_regions) est opérationnel,
    et — si `sfz_path` est fourni — si ce .sfz référence au moins un sample existant."""
    try:
        import soundfile as _sf  # noqa: F401
        import numpy as _np  # noqa: F401
    except Exception:
        return False
    if sfz_path is None:
        return True
    if not os.path.isfile(sfz_path):
        return False
    try:
        parsed = parse_sfz_regions(sfz_path)
        return any(os.path.isfile(r["sample"]) for r in parsed.get("regions") or [])
    except Exception:
        return False


def _loop_extend_buffer(buf: Any, target_len: int) -> Any:
    """Étend proprement un sample bouclé (crossfade sustain) si la note dépasse sa durée."""
    import numpy as np

    n = buf.shape[0]
    if n >= target_len or n < 256:
        return buf[:target_len] if n >= target_len else buf
    s0 = int(n * 0.35)
    s1 = int(n * 0.85)
    seg = buf[s0:s1]
    if seg.shape[0] < 128:
        return buf
    cf = min(1024, seg.shape[0] // 4)
    out = [buf[:s1]]
    cur_len = s1
    while cur_len < target_len:
        prev = out[-1]
        if cf > 0 and prev.shape[0] >= cf and seg.shape[0] >= cf:
            alpha = np.linspace(0.0, 1.0, cf, dtype=np.float64)[:, None]
            prev[-cf:] = prev[-cf:] * (1.0 - alpha) + seg[:cf] * alpha
            chunk = seg[cf:]
        else:
            chunk = seg
        out.append(chunk)
        cur_len += chunk.shape[0]
    return np.vstack(out)[:target_len]


def render_track_sfz_python(
    track_ir: dict[str, Any],
    sfz_path: str,
    bpm: float = 128.0,
    total_beats: float | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    tail_seconds: float = DEFAULT_TAIL_S,
    seed: int = 0,
    cache_dir: str | None = None,
    apply_polish: bool = True,
) -> dict[str, Any]:
    """Rend une piste MIDI complète en WAV 24-bit depuis les multi-samples SFZ (NumPy/SciPy)."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample, resample_poly
    from math import gcd

    if not sfz_path or not os.path.isfile(sfz_path):
        return {"ok": False, "available": False, "error": "sfz_path_missing"}
    parsed_sfz = parse_sfz_regions(sfz_path)
    regions = [r for r in parsed_sfz.get("regions") or [] if os.path.isfile(r["sample"])]
    if not regions:
        return {"ok": False, "available": False, "error": "sfz_samples_missing"}

    notes_raw = track_ir.get("notes") or track_ir.get("events") or []
    notes = [_norm_note(ev) for ev in notes_raw if isinstance(ev, dict) and ev.get("pitch") is not None
             and int(ev.get("pitch", -1)) >= 0]
    notes.sort(key=lambda x: x[0])
    if not total_beats:
        total_beats = max((o + d for o, d, _p, _v in notes), default=4.0) + 1.0
    total_s = float(total_beats) * 60.0 / float(bpm) + float(tail_seconds)
    sr = int(sample_rate)

    cache_dir = cache_dir or os.path.join(ROOT, ".cache", "sfz_render")
    os.makedirs(cache_dir, exist_ok=True)
    sig_payload = json.dumps({
        "notes": [(round(o, 4), round(d, 4), p, v) for o, d, p, v in notes],
        "bpm": round(float(bpm), 3),
        "role": str(track_ir.get("role") or ""),
        "polish": bool(apply_polish),
        "n_regions": len(regions),
    }, separators=(",", ":")).encode("utf-8")
    key = _cache_key(sfz_path, sig_payload, sr, tail_seconds, extra="py_sfz_v4")
    out_wav = os.path.join(cache_dir, f"{key[:16]}.wav")
    if os.path.isfile(out_wav):
        info = sf.info(out_wav)
        return {"ok": True, "available": True, "backend": "python_sfz", "wav_path": out_wav,
                "cache_hit": True, "duration_s": round(float(info.duration), 4), "cache_key": key}

    # CC64 sustain pedal simulation on piano/keys chord changes
    role_l = str(track_ir.get("role") or "").lower()
    is_chords = any(k in role_l for k in ("chord", "keys", "piano", "rhodes"))
    beat_to_s = 60.0 / float(bpm)
    unique_onsets = sorted({round(o, 4) for o, _d, _p, _v in notes})

    src_cache: dict[str, np.ndarray] = {}
    pitch_cache: dict[tuple[str, int, float], np.ndarray] = {}

    def _load_src(path: str) -> np.ndarray:
        if path in src_cache:
            return src_cache[path]
        x, s_sr = sf.read(path, dtype="float64", always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        elif x.shape[1] > 2:
            x = x[:, :2]
        if int(s_sr) != sr:
            g = gcd(sr, int(s_sr))
            x = resample_poly(x, sr // g, int(s_sr) // g, axis=0)
        src_cache[path] = x
        return x

    def _pitched_buf(path: str, delta_st: float) -> np.ndarray:
        k = (path, sr, round(delta_st, 3))
        if k in pitch_cache:
            return pitch_cache[k]
        raw = _load_src(path)
        if abs(delta_st) < 1e-3:
            pitch_cache[k] = raw
            return raw
        ratio = 2.0 ** (delta_st / 12.0)
        new_n = max(64, int(round(raw.shape[0] / ratio)))
        shifted = resample(raw, new_n, axis=0)
        pitch_cache[k] = shifted
        return shifted

    out_len = max(1, int(round(total_s * sr)))
    mix = np.zeros((out_len, 2), dtype=np.float64)

    for onset_b, dur_b, pitch, vel in notes:
        cands = [r for r in regions if r["lokey"] <= pitch <= r["hikey"] and r["lovel"] <= vel <= r["hivel"]]
        if not cands:
            cands = [r for r in regions if r["lokey"] <= pitch <= r["hikey"]]
        if not cands:
            cands = regions
        # Une meilleure région par mic-group (ex. Close + Decca) pour préserver la stéréo naturelle
        by_group: dict[str, dict[str, Any]] = {}
        for r in cands:
            gk = str(r.get("group") or "0")
            score = (
                abs(pitch - int(r["pitch_keycenter"])),
                abs(vel - 0.5 * (r["lovel"] + r["hivel"])),
            )
            if gk not in by_group or score < by_group[gk][0]:
                by_group[gk] = (score, r)
        # Pour éviter d'empiler trop de couches si >2 groupes identiques, garder max 2 groupes (Close+Decca)
        chosen_regs = [v[1] for v in list(by_group.values())[:2]]
        group_norm = 1.0 / max(1.0, len(chosen_regs) ** 0.5)

        eff_dur_b = dur_b
        if is_chords and unique_onsets:
            # Soutien pédale douce jusqu'au changement d'accord suivant
            nxt_on = next((u for u in unique_onsets if u > onset_b + 0.08), None)
            if nxt_on is not None:
                eff_dur_b = max(dur_b, min(dur_b + 1.0, nxt_on - onset_b - 0.02))

        onset_idx = int(round(onset_b * beat_to_s * sr))
        if onset_idx >= out_len:
            continue
        hold_s = eff_dur_b * beat_to_s

        for reg in chosen_regs:
            delta_st = float(pitch - int(reg["pitch_keycenter"])) + float(reg["tune_ct"]) / 100.0
            buf = _pitched_buf(reg["sample"], delta_st)
            rel_s = max(0.08, min(1.8, float(reg.get("ampeg_release") or 0.45)))
            need_s = hold_s + rel_s
            need_n = int(round(need_s * sr))
            if "loop" in str(reg.get("loop_mode") or "") and buf.shape[0] < need_n:
                buf = _loop_extend_buffer(buf, need_n)
            play_n = min(buf.shape[0], need_n, out_len - onset_idx)
            if play_n <= 8:
                continue
            seg = buf[:play_n].copy()

            # Attack envelope
            att_n = min(play_n // 3, max(1, int(round(float(reg.get("ampeg_attack") or 0.004) * sr))))
            if att_n > 1:
                seg[:att_n] *= np.linspace(0.0, 1.0, att_n, dtype=np.float64)[:, None]

            # Release envelope after hold_n
            hold_n = min(play_n, int(round(hold_s * sr)))
            rem = play_n - hold_n
            if rem > 4:
                rel_env = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rem, dtype=np.float64)))
                seg[hold_n:play_n] *= rel_env[:, None]
            elif play_n > 32:
                tail_f = min(64, play_n // 4)
                seg[-tail_f:] *= np.linspace(1.0, 0.0, tail_f, dtype=np.float64)[:, None]

            # Gain (velocity curve + SFZ region volume, clamped prudently)
            vt = max(0.0, min(1.0, float(reg.get("amp_veltrack", 100.0)) / 100.0))
            vel_gain = (1.0 - vt) + vt * ((vel / 127.0) ** 1.25)
            reg_db = max(-24.0, min(15.0, float(reg.get("volume_db") or 0.0)))
            gain = (10.0 ** (reg_db / 20.0)) * vel_gain * group_norm * 0.35
            pan = max(-1.0, min(1.0, float(reg.get("pan") or 0.0) / 100.0))
            lg = gain * (1.0 - max(0.0, pan) * 0.5)
            rg = gain * (1.0 + min(0.0, pan) * 0.5)
            seg[:, 0] *= lg
            seg[:, 1] *= rg
            mix[onset_idx:onset_idx + play_n] += seg

    mix = mix - mix.mean(axis=0, keepdims=True)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 1e-9:
        target_peak = 10.0 ** (PEAK_SAFETY_DBFS / 20.0)
        if peak > target_peak or peak < 0.08:
            mix = mix * (target_peak / peak)

    if apply_polish and role_l != "probe" and float(np.max(np.abs(mix))) > 1e-7:
        try:
            from timbre_polish import polish_stem
            pol = polish_stem(mix, sr, role=role_l or "chords", seed=int(seed))
            mix = pol["audio"]
        except Exception:
            pass

    # Stabilisation de phase bas-médiums (200-800 Hz) si les micros stéréo d'une banque SFZ
    # (ex. Headroom Piano Clean binaural/spaced) ont une corrélation < 0.62 -> évite le flou mono/stéréo.
    if role_l != "probe" and mix.shape[1] >= 2 and float(np.max(np.abs(mix))) > 1e-7:
        try:
            from scipy.signal import butter as _sp_b, sosfilt as _sp_sf, sosfiltfilt as _sp_sff
            _sos_lm = _sp_b(4, [200.0, min(800.0, sr * 0.42)], btype="bandpass", fs=sr, output="sos")
            _lm = _sp_sff(_sos_lm, mix, axis=0)
            _den = float(np.sqrt(np.sum(_lm[:, 0] ** 2) * np.sum(_lm[:, 1] ** 2)))
            _corr_lm = float(np.sum(_lm[:, 0] * _lm[:, 1]) / _den) if _den > 1e-12 else 1.0
            if _corr_lm < 0.62:
                _M = 0.5 * (mix[:, 0] + mix[:, 1])
                _S = 0.5 * (mix[:, 0] - mix[:, 1])
                _sos_lp = _sp_b(2, min(750.0, sr * 0.42), btype="lowpass", fs=sr, output="sos")
                _sos_hp = _sp_b(2, min(750.0, sr * 0.42), btype="highpass", fs=sr, output="sos")
                _S_new = 0.20 * _sp_sf(_sos_lp, _S) + 0.85 * _sp_sf(_sos_hp, _S)
                mix = np.column_stack([_M + _S_new, _M - _S_new])
        except Exception:
            pass

    peak_after = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak_after > 1e-9:
        target_peak = 10.0 ** (PEAK_SAFETY_DBFS / 20.0)
        try:
            from gain_staging_lib import measure_active_loudness
            act = measure_active_loudness(mix, sr)
            act_lufs = float(act.get("active_lufs", -120.0))
        except Exception:
            act_lufs = -120.0
        if act_lufs > -80.0 and role_l != "probe":
            # Normaliser à -18 LUFS actif (cohérent avec ANCHOR_PREMASTER_ACTIVE_LUFS=-16), sans clipper
            target_lufs = -18.0
            gain_db = min(28.0, max(-12.0, target_lufs - act_lufs))
            max_safe_gain_db = 20.0 * float(np.log10(max(target_peak / peak_after, 1e-9)))
            gain_db = min(gain_db, max_safe_gain_db)
            mix = mix * (10.0 ** (gain_db / 20.0))
            peak_after = float(np.max(np.abs(mix)))
    peak_dbfs = 20.0 * (float(np.log10(peak_after)) if peak_after > 1e-9 else -120.0)
    if peak_after > 10.0 ** (PEAK_SAFETY_DBFS / 20.0):
        mix = mix * (10.0 ** (PEAK_SAFETY_DBFS / 20.0) / peak_after)
        peak_dbfs = PEAK_SAFETY_DBFS

    sf.write(out_wav, mix.astype(np.float32), sr, subtype="PCM_24")
    return {
        "ok": True,
        "available": True,
        "backend": "python_sfz",
        "wav_path": out_wav,
        "cache_hit": False,
        "cache_key": key,
        "seed": int(seed),
        "duration_s": round(mix.shape[0] / sr, 4),
        "peak_dbfs": round(peak_dbfs, 2),
        "sr": sr,
    }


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
    allow_python_sfz: bool = False,
) -> dict[str, Any]:
    """Rend un extrait de piste en stem WAV via sfizz_render (ou repli Python SFZ si activé)."""
    if not sfz_path or not os.path.isfile(sfz_path):
        return {"ok": False, "available": sfizz_available(), "error": "sfz_path_missing"}
    binary = sfizz_binary()
    if binary is None:
        if allow_python_sfz and python_sfz_available(sfz_path):
            return render_track_sfz_python(
                track_ir, sfz_path, bpm=bpm, total_beats=total_beats,
                sample_rate=sample_rate, tail_seconds=tail_seconds,
                seed=seed, cache_dir=cache_dir,
            )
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
    allow_python_sfz: bool = True,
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
                            timeout_s=timeout_s, allow_python_sfz=allow_python_sfz)


def _blueprint_total_beats(blueprint: dict[str, Any], sir_tracks: dict[str, Any]) -> float:
    ts = blueprint.get("time_signature")
    if isinstance(ts, dict):
        bpb = float(ts.get("numerator") or 4.0)
    elif isinstance(ts, str) and "/" in ts:
        try:
            bpb = float(ts.split("/", 1)[0].strip() or 4.0)
        except Exception:
            bpb = 4.0
    else:
        bpb = 4.0
    struct = blueprint.get("structure")
    beats = 0.0
    if isinstance(struct, list):
        beats = float(sum(int(s.get("bars") or 0) for s in struct if isinstance(s, dict))) * bpb
    elif isinstance(struct, dict):
        beats = float(struct.get("total_beats") or 0.0)
    note_max = 0.0
    for tr in (sir_tracks or {}).values():
        if isinstance(tr, dict):
            for ev in tr.get("notes") or []:
                if isinstance(ev, dict):
                    o, d, _, _ = _norm_note(ev)
                    if o + d > note_max:
                        note_max = o + d
    total = max(beats, note_max)
    return total if total > 0.0 else 64.0


def render_sfz_stems_for_blueprint(
    project_dir: str,
    blueprint: dict[str, Any],
    score_ir: dict[str, Any] | None = None,
    cache_dir: str | None = None,
    bpm: float | None = None,
    allow_python_sfz: bool = False,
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
    beats = _blueprint_total_beats(blueprint, sir_tracks)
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
                               cache_dir=cache_dir, seed=int(blueprint.get("seed") or 0),
                               allow_python_sfz=allow_python_sfz)
        if res.get("ok"):
            stem = os.path.join(out_dir, f"{name}_sfz.wav")
            import shutil as _sh
            _sh.copyfile(res["wav_path"], stem)
            tr["source_type"] = "sfz"
            tr["rendered_stem"] = stem
            tr["muted_source"] = True
            report["rendered"].append({"track": name, "stem": stem, "backend": res.get("backend", "sfizz"),
                                       "cache_hit": res.get("cache_hit"), "duration_s": res.get("duration_s")})
            if not report["available"]:
                report["available"] = True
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
