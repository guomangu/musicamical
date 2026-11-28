#!/usr/bin/env python3
"""Phase 9 Lot 5 — worker ISOLÉ pour synthétiseurs studio open source (Vital / Surge XT).

Contrainte licence (spec §0.4) : Vital et Surge XT sont GPL-3.0 — AUCUN code source GPL
n'est importé ni copié dans ce dépôt. Ce module s'exécute en sous-processus autonome et
invoque UNIQUEMENT un hôte CLI externe installé sur la machine (`carla-single`,
`mrsWatson`, ou binaire désigné par `MUSICAMICAL_VST_HOST`) pour piloter le plugin
VST3/CLAP, via un protocole JSON sur stdout.

Interface CLI standardisée (spec §5.1) :
  python scripts/vst_render_worker.py \
    --plugin-path /usr/lib/vst3/Surge XT.vst3 \
    --preset-path /path/to/Dark_Bell.fxp \
    --midi track.mid --output out.wav --samplerate 48000 --tail 3.0

Repli gracieux : si aucun hôte VST3/CLAP ni plugin n'est présent, le worker répond
`{"available": false}` (exit 0) et le pipeline bascule sur le niveau 2 (SFZ) ou 5 + Polish.
Cache SHA-256 du rendu (clé = plugin + preset + midi + samplerate + tail).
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

HOST_CANDIDATES = ("carla-single", "mrsWatson", "mrswatson")
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_TAIL_S = 3.0


def detect_vst_host() -> str | None:
    """Hôte CLI externe disponible pour piloter un plugin VST3/CLAP (env prioritaire)."""
    env_host = os.environ.get("MUSICAMICAL_VST_HOST")
    if env_host and os.path.isfile(env_host):
        return env_host
    for name in HOST_CANDIDATES:
        p = shutil.which(name)
        if p:
            return p
    return None


def vst3_plugin_dirs() -> list[str]:
    out = []
    for p in ("/usr/lib/vst3", "/usr/local/lib/vst3", "/usr/lib/clap",
              os.path.expanduser("~/.vst3"), os.path.expanduser("~/.clap"),
              os.path.expanduser("~/.local/lib/vst3")):
        if os.path.isdir(p):
            out.append(p)
    return out


def find_plugin(plugin_name: str) -> str | None:
    """Retrouve un .vst3/.clap par nom dans les dossiers standards + env MUSICAMICAL_VST3_DIR."""
    env_dir = os.environ.get("MUSICAMICAL_VST3_DIR")
    dirs = ([env_dir] if env_dir and os.path.isdir(env_dir) else []) + vst3_plugin_dirs()
    needle = plugin_name.lower()
    for d in dirs:
        for dp, _dn, fns in os.walk(d):
            for f in fns:
                if f.lower().endswith((".vst3", ".clap")) and needle in f.lower():
                    return os.path.join(dp, f)
    return None


def vst_available() -> bool:
    return detect_vst_host() is not None


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_vst_preset(
    plugin_path: str,
    preset_path: str | None,
    midi_path: str,
    output_wav: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    tail_seconds: float = DEFAULT_TAIL_S,
    timeout_s: float = 120.0,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Rend un preset VST3 via l'hôte CLI externe (sous-processus isolé, protocole JSON).

    Retourne un dict JSON-sérialisable : {available, ok, output, cache_hit, error?}."""
    host = detect_vst_host()
    if host is None:
        return {"available": False, "ok": False, "error": "no_vst_host"}
    if not plugin_path or not os.path.isfile(plugin_path):
        return {"available": True, "ok": False, "error": "plugin_not_found"}
    if not midi_path or not os.path.isfile(midi_path):
        return {"available": True, "ok": False, "error": "midi_not_found"}
    cache_dir = cache_dir or os.path.join(ROOT, ".cache", "vst_render")
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.sha256()
    key.update(_file_sha256(plugin_path).encode("ascii"))
    if preset_path and os.path.isfile(preset_path):
        key.update(_file_sha256(preset_path).encode("ascii"))
    key.update(_file_sha256(midi_path).encode("ascii"))
    key.update(str(int(sample_rate)).encode("ascii"))
    key.update(f"{float(tail_seconds):.3f}".encode("ascii"))
    ck = key.hexdigest()
    cached = os.path.join(cache_dir, f"{ck[:16]}.wav")
    if os.path.isfile(cached):
        return {"available": True, "ok": True, "output": cached, "cache_hit": True, "cache_key": ck}
    payload = {
        "plugin": os.path.abspath(plugin_path),
        "preset": os.path.abspath(preset_path) if preset_path else None,
        "midi": os.path.abspath(midi_path),
        "output": os.path.abspath(output_wav),
        "samplerate": int(sample_rate),
        "tail": float(tail_seconds),
    }
    with tempfile.TemporaryDirectory(prefix="vst_worker_") as td:
        req = os.path.join(td, "request.json")
        resp = os.path.join(td, "response.json")
        with open(req, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        cmd = [host, req, resp]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            return {"available": True, "ok": False, "error": "timeout"}
        out = output_wav
        if os.path.isfile(resp):
            try:
                with open(resp, encoding="utf-8") as fh:
                    r = json.load(fh)
                out = r.get("output") or out
                if r.get("ok") is False:
                    return {"available": True, "ok": False, "error": str(r.get("error"))[:300]}
            except Exception:
                pass
        if proc.returncode != 0 or not os.path.isfile(out):
            return {"available": True, "ok": False,
                    "error": (proc.stderr or proc.stdout or "host_failed")[:300]}
    os.replace(out, cached) if os.path.abspath(out) != cached else None
    return {"available": True, "ok": True, "output": cached, "cache_hit": False, "cache_key": ck}


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9 Lot 5 — worker VST isolé (sous-processus, protocole JSON)")
    ap.add_argument("--plugin-path", default="")
    ap.add_argument("--plugin", default="", help="nom du plugin à retrouver (ex. 'Surge XT') si --plugin-path vide")
    ap.add_argument("--preset-path", default="")
    ap.add_argument("--midi", default="")
    ap.add_argument("--output", default="")
    ap.add_argument("--samplerate", type=int, default=DEFAULT_SAMPLE_RATE)
    ap.add_argument("--tail", type=float, default=DEFAULT_TAIL_S)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--check", action="store_true", help="affiche la disponibilité (host + dossiers vst3)")
    args = ap.parse_args()
    if args.check:
        print(json.dumps({"host": detect_vst_host(), "available": vst_available(),
                          "vst3_dirs": vst3_plugin_dirs(),
                          "surge_xt": find_plugin("surge"), "vital": find_plugin("vital")}))
        return 0
    plugin_path = args.plugin_path
    if not plugin_path and args.plugin:
        plugin_path = find_plugin(args.plugin) or ""
    if not args.midi or not args.output:
        ap.error("--midi et --output sont requis (hors --check)")
    res = render_vst_preset(plugin_path, args.preset_path or None, args.midi, args.output,
                            sample_rate=args.samplerate, tail_seconds=args.tail,
                            cache_dir=args.cache_dir)
    print(json.dumps(res, ensure_ascii=False, default=str))
    return 0 if res.get("ok") else (0 if not res.get("available") else 2)


if __name__ == "__main__":
    sys.exit(main())
