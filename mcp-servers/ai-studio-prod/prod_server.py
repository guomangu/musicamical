#!/usr/bin/env python3
"""
v4.0 `ai-studio-prod/prod_server.py` — façade MCP de PRODUCTION à 3 outils uniques
(`studio_prepare`, `studio_compose`, `studio_refine`), ~600 tokens de schémas au lieu de
~14 000 pour les 5 serveurs bas niveau. Appelle les fonctions Python en interne (0 token MCP),
écrit `composition.strudel` de façon atomique, chaine automatiquement la compilation complète
+ le master (`auto_master=True`), applique les replis locaux 0-token (lint 2 lignes,
garde-fous ScoreIR, AUTO_SWAP_SAMPLE) avant toute remontée au LLM, et écrit
`<projet>/handoff.txt` (<= 350 tokens) pour des raffinements stateless.

Profil Zed « Production » : ne connecter QUE ce serveur (voir install.sh / .zed/settings.json).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

try:
    _BOOT_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts")
    if _BOOT_SCRIPTS not in sys.path:
        sys.path.insert(0, _BOOT_SCRIPTS)
    from env_loader import load_dotenv
    load_dotenv()  # .env du projet (gitignoré) : les vraies variables d'env priment
except Exception:
    pass

ROOT = os.environ.get("AI_STUDIO_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _sound_source_path(proj: str, bp: dict | None = None) -> str | None:
    """Source de métadonnées samples : catalogue projet si présent, sinon `samples.db`
    racine (SSOT, chantier 1) — résout `catalog_missing = true` de l'audit rap_ombre_134 :
    `musical_safety` s'appuie toujours sur un catalogue réel (`blueprint_safety.load_catalog_index`
    lit directement `sound_assets`)."""
    try:
        from sample_fit_guard import resolve_catalog_path
        cat = resolve_catalog_path(proj, bp=bp or {})
        if cat and os.path.isfile(cat):
            return cat
    except Exception:
        pass
    proj_cat = os.path.join(proj, "samples_catalog.json")
    if os.path.isfile(proj_cat):
        return proj_cat
    try:
        _idx = os.path.join(ROOT, "mcp-servers", "audio-index")
        if _idx not in sys.path:
            sys.path.insert(0, _idx)
        from unified_indexer import DEFAULT_DB_PATH
        if os.path.isfile(DEFAULT_DB_PATH) and os.path.getsize(DEFAULT_DB_PATH) > 0:
            return DEFAULT_DB_PATH
    except Exception:
        pass
    return None
SCRIPTS = os.path.join(ROOT, "scripts")


def _code_sha() -> str:
    try:
        with open(__file__, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:12]
    except Exception:
        return ""


_SELF_SHA_AT_BOOT = _code_sha()


def _server_stale() -> bool:
    """True si prod_server.py a changé sur disque depuis le démarrage du serveur MCP (ex. git pull) :
    le processus en cours tourne encore l'ancien code -> redémarrer la session agent (Zed/Antigravity)."""
    return bool(_SELF_SHA_AT_BOOT) and _code_sha() != _SELF_SHA_AT_BOOT
ANALYZER = os.path.join(ROOT, "mcp-servers", "audio-analyzer")
for _d in (SCRIPTS, ANALYZER):
    if _d not in sys.path:
        sys.path.insert(0, _d)

try:
    from mcp.server.mcpserver import MCPServer
    mcp = MCPServer(name="ai-studio-prod", instructions="Façade production v4.0 : 3 outils (prepare/compose/refine). Tout le reste est local, 0 token.")
    _tool = mcp.tool
except Exception:  # import des helpers de test sans le SDK MCP
    mcp = None

    def _tool():
        def deco(fn):
            return fn
        return deco


PREPARE_LIMIT = 450
HANDOFF_LIMIT = 1400


def _resolve_project_dir(project_dir: str) -> str:
    """Garantit que tout nouveau projet créé par nom court ou chemin relatif (ex. `rap_2min`,
    `./rap_2min`) est rangé dans `<ROOT>/projects/<nom>` et jamais dans un autre dossier.
    Laisse intacts les chemins temporaires (`/tmp/...`, `/var/...`) utilisés par les tests."""
    raw = str(project_dir or "").strip()
    if not raw:
        return os.path.join(ROOT, "projects", "active")
    expanded = os.path.expanduser(raw)
    if os.path.isabs(expanded):
        real = os.path.realpath(expanded)
        # Rediriger un ancien chemin `.../projects/<name>` hors ROOT (sauf /tmp ou /var)
        if not real.startswith(("/tmp/", "/var/")) and not real.startswith(os.path.realpath(ROOT)):
            parts = os.path.normpath(real).split(os.sep)
            if "projects" in parts:
                idx = len(parts) - 1 - parts[::-1].index("projects")
                tail = parts[idx + 1 :]
                if tail:
                    return os.path.join(ROOT, "projects", *tail)
        return os.path.abspath(expanded)
    norm_rel = os.path.normpath(expanded)
    if norm_rel == "projects" or norm_rel.startswith("projects" + os.sep):
        return os.path.abspath(os.path.join(ROOT, norm_rel))
    return os.path.abspath(os.path.join(ROOT, "projects", os.path.basename(norm_rel)))


def _short_id(name: str, n: int = 6) -> str:
    base = os.path.splitext(os.path.basename(str(name)))[0]
    return base[:n]


def format_prepare_compact(prep: dict[str, Any]) -> str:
    """Format tabulaire ultra-dense (<= 450 cars) du retour de studio_prepare."""
    lines = []
    ev = prep.get("emotion_vector") or {}
    valence = prep.get("valence", ev.get("valence"))
    lines.append(
        f"CTX: {prep.get('mix_profile', '?')} | {prep.get('bpm', '?')}bpm | {prep.get('key', '?')} | "
        f"V={valence} | lock={bool(prep.get('user_samples_locked'))}"
        + (" | clap=OFF(dsp_fallback)" if prep.get("clap_off") else "")
    )
    lines.append("PALETTES:")
    for i, p in enumerate((prep.get("palettes") or [])[:3], 1):
        tracks = " ".join(
            f"{t.get('role', '?')}={_short_id(t.get('file') or t.get('name') or '?')}(root={t.get('root_note', '?')})"
            for t in (p.get("tracks") or [])[:6]
        )
        lines.append(f"P{i}({p.get('id', '?')}): {tracks}")
    lines.append("GROOVES_AVAIL: midi_groove_bank (voir scripts/midi_groove_bank.py)")
    out = "\n".join(lines)
    return out[:PREPARE_LIMIT]


def apply_strudel_patch(strudel_path: str, patch: dict[str, Any]) -> str:
    """Applique un patch chirurgical `{"replace_track": "lead", "code": "..."}` au fichier
    composition.strudel (remplace le bloc `$lead:` sans toucher au reste). Retourne le nouveau contenu."""
    with open(strudel_path, encoding="utf-8") as fh:
        src = fh.read()
    track = str(patch.get("replace_track") or "").strip()
    code = str(patch.get("code") or "")
    if not track or not code:
        raise ValueError("patch invalide: {replace_track, code} requis")
    lines = src.split("\n")
    out: list[str] = []
    i = 0
    replaced = False
    header = f"${track}:"
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith(header):
            out.append(f"{header} {code}")
            replaced = True
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("$"):
                i += 1
            continue
        out.append(ln)
        i += 1
    if not replaced:
        out.append(f"{header} {code}")
    new = "\n".join(out)
    with open(strudel_path, "w", encoding="utf-8") as fh:
        fh.write(new if new.endswith("\n") else new + "\n")
    return new


def write_handoff(project_dir: str, report: dict[str, Any]) -> str:
    """Écrit `<projet>/handoff.txt` (<= 350 tokens) : état compact pour raffinements stateless."""
    proj = os.path.abspath(os.path.expanduser(project_dir))
    strudel_path = os.path.join(proj, "composition.strudel")
    sha = ""
    if os.path.isfile(strudel_path):
        with open(strudel_path, "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()[:10]
    fc = report.get("full_coverage") or {}
    ev = report.get("evaluate") or {}
    pf = report.get("preflight") or {}
    pf_checks = pf.get("checks") or {}
    if pf_checks:
        pf_line = (f"preflight={'PASS' if pf.get('passed') else 'FAIL'}"
                   f" gf={pf_checks.get('gap_fill', {}).get('value')}"
                   f" sw={pf_checks.get('stepwise_ratio', {}).get('value')}"
                   f" rest={pf_checks.get('rest_ratio', {}).get('value')}"
                   f" bad_leaps={pf.get('n_bad_leaps')}"
                   f" (0 rendu: scripts/preflight_strudel_gate.py <projet>)")
    else:
        pf_line = "preflight=n/a"
    sg_line = ""
    sg = report.get("sound_guard") or (report.get("palette") or {}).get("sound_guard")
    if isinstance(sg, dict) and sg.get("summary_line"):
        sg_line = str(sg["summary_line"])[:160]
    elif isinstance(sg, str) and sg:
        sg_line = sg[:160]
    ms = report.get("musical_safety") or (report.get("palette") or {}).get("musical_safety")
    ms_line = (
        f"safety={ms.get('errors', 0)}err/{ms.get('warnings', 0)}warn"
        if isinstance(ms, dict) and "errors" in ms
        else ""
    )
    comp_rep = report.get("compile_song") or {}
    rnd_rep = report.get("render") or {}
    pm_ta = ((report.get("probe_mix") or {}).get("timbre_audit") or {})
    if report.get("master"):
        qg = rnd_rep.get("quality_gate_passed")
        master_line = "master=renders/master.wav" + ("" if qg is None else f" gate={'PASS' if qg else 'FAIL'}")
        if qg is False and rnd_rep.get("failed_checks"):
            master_line += f" ({','.join(rnd_rep['failed_checks'][:4])})"
    elif report.get("master_stale"):
        master_line = "master=STALE (ancien fichier present, rendu non effectue)"
    elif comp_rep and not comp_rep.get("ok"):
        master_line = f"master=COMPILE_ERR ({comp_rep.get('stage') or comp_rep.get('rc') or 'failed'})"
    elif rnd_rep and not rnd_rep.get("ok"):
        master_line = f"master=RENDER_GATE_FAIL (rc={rnd_rep.get('rc', '?')})"
    else:
        master_line = "master=n/a (gridline absent ou auto_master off)"
    ta_line = ""
    if pm_ta and not pm_ta.get("passed", True):
        ta_line = f"probe_timbre=WARN(blocking={','.join(pm_ta.get('blocking_tracks') or [])})"
    lines = [
        f"HANDOFF v4 {os.path.basename(proj)}",
        f"strudel=composition.strudel#{sha} seed={report.get('seed', '?')}",
        f"bridge_ok={report.get('ok')} tracks={report.get('n_tracks', '?')} notes={report.get('n_notes', '?')}",
        f"sections={','.join(s.get('name', '?') for s in report.get('sections', []))}",
        f"eval_passed={ev.get('passed')} compile_passed={(report.get('compile') or {}).get('passed')} fc_passed={fc.get('passed')}",
        f"guards={json.dumps(report.get('guards', {}), separators=(',', ':'))}",
        pf_line,
        _palette_line(report) + (f" {ms_line}" if ms_line else ""),
        *([sg_line] if sg_line else []),
        *([str((report.get("bottom_up") or {}).get("summary_line"))] if (report.get("bottom_up") or {}).get("summary_line") else []),
        *([ta_line] if ta_line else []),
        *(["!! RESTART session agent : prod_server.py a changé depuis le démarrage du serveur MCP -> fermer/rouvrir la session (Zed/Antigravity)"] if report.get("stale_server") else []),
        "score_ir=score_ir.json plan=arrangement_plan.json haps=composition.strudel.haps.json",
        master_line,
        "next: studio_refine(delta_json=...) ou strudel_patch={{\"replace_track\":\"lead\",\"code\":\"...\"}}",
    ]
    text = "\n".join(lines)
    if len(text) > HANDOFF_LIMIT:
        text = text[:HANDOFF_LIMIT]
    path = os.path.join(proj, "handoff.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return path


def _palette_line(report: dict[str, Any]) -> str:
    """Ligne compacte `palette=... samples=N theme=...` (observabilité : l'agent voit quels sons réels
    ont été branchés sur les pistes, ou l'erreur silencieuse sinon)."""
    pal = report.get("palette") or {}
    if not pal:
        return "palette=n/a"
    n_avail = pal.get("n_tracks_with_available_samples")
    n_s = pal.get("n_samples", 0)
    line = f"palette={pal.get('palette_id', '?')} samples={n_s}/{n_avail if n_avail else n_s}"
    if pal.get("n_excluded"):
        line += f" rej={int(pal['n_excluded'])}"
    if pal.get("fallback_gate") and pal["fallback_gate"] != "PASS":
        fb = pal.get("fallback_tracks") or []
        names = ",".join(str(f.get("track")) for f in fb[:5])
        line += f" FALLBACK_GATE={pal['fallback_gate']} ({names})"
    if pal.get("theme"):
        line += f" theme={pal.get('theme')}"
    if pal.get("clap_off"):
        line += " clap=OFF(dsp_fallback)"
    if pal.get("error"):
        line += f" err={str(pal['error'])[:60]}"
    return line


def _run_bridge(proj: str, bars: int = 0, seed: int = 0) -> dict[str, Any]:
    import strudel_to_score_ir as bridge
    return bridge.strudel_to_score_ir(proj, run_eval=True, bars=bars, seed=seed)


def _run_preview(proj: str) -> dict[str, Any]:
    """v4.3 (D7) — rendu `preview` rapide : sonde composite 12 mesures (`compile_song.py
    --probe`) rendue si Gridline est présent, puis montage 24 s
    `renders/preview_highlights.wav` (3 x 8 s, crossfade 150 ms) depuis le master ou la sonde.
    Ne rend JAMAIS le morceau complet."""
    out: dict[str, Any] = {"ok": False, "mode": "preview"}
    try:
        compile_song = os.path.join(SCRIPTS, "compile_song.py")
        proc = subprocess.run([sys.executable, compile_song, proj, "--probe", "--no-validate-full"],
                              capture_output=True, text=True, timeout=900)
        try:
            crep = json.loads(proc.stdout)
            out["compile_probe"] = {"ok": crep.get("ok"), "stage": crep.get("stage"), "out": crep.get("out")}
        except Exception:
            out["compile_probe"] = {"ok": proc.returncode == 0, "rc": proc.returncode, "stderr_tail": proc.stderr[-200:]}
        renders_dir = os.path.join(proj, "renders")
        os.makedirs(renders_dir, exist_ok=True)
        source_wav = None
        probe_gridline = os.path.join(proj, "core_probe.gridline")
        if shutil.which("gridline") and os.path.isfile(probe_gridline) and out["compile_probe"].get("ok"):
            ra = os.path.join(SCRIPTS, "render_and_audit.py")
            probe_wav = os.path.join(renders_dir, "preview_probe.wav")
            rproc = subprocess.run([sys.executable, ra, probe_gridline, "-o", probe_wav, "--no-neural"],
                                   capture_output=True, text=True, timeout=600)
            if rproc.returncode == 0 and os.path.isfile(probe_wav):
                source_wav = probe_wav
                out["preview_probe"] = probe_wav
        master_wav = os.path.join(renders_dir, "master.wav")
        if os.path.isfile(master_wav):
            source_wav = master_wav
        if source_wav is not None:
            from preview_lib import build_preview_highlights
            prev = build_preview_highlights(source_wav, os.path.join(renders_dir, "preview_highlights.wav"))
            out.update(prev)
            out["ok"] = bool(prev.get("ok"))
            out["source_wav"] = source_wav
        else:
            out["ok"] = bool(out["compile_probe"].get("ok"))
            out["note"] = "gridline absent : preview = sonde symbolique 12 mesures uniquement (0 rendu audio)"
    except Exception as exc:
        out["error"] = str(exc)[:200]
    return out


ROLE_PLUGIN = {
    "kick": "gl.kick", "snare": "gl.snare", "hihat": "gl.hat", "open_hat": "gl.hat", "ohat": "gl.hat",
    "clap": "gl.clap", "perc": "gl.clap", "rim": "gl.clap",
    "bass": "gl.analog", "chords": "gl.keys", "pad": "gl.keys", "lead": "gl.warmsynth",
    "counter": "gl.keys", "arp": "gl.keys", "arpeggio": "gl.keys", "pluck": "gl.keys",
    "vocals": "gl.sampler", "fx": "gl.wavetable", "drums": "gl.kick", "remix_stem": "gl.sampler",
}


def blueprint_structure(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`structure[*].start_bar` = position CUMULÉE en mesures (base 1) : pour
    I4-V16-C8-V16-C8-B8-O8 -> 1, 5, 21, 29, 45, 53, 61 (cohérent avec arrangement_plan
    base 0 : 0, 4, 20, 28, 44, 52, 60)."""
    out: list[dict[str, Any]] = []
    cursor = 1
    for s in sections or []:
        nb = int(s.get("bars") or 4)
        name = s.get("name") or s.get("section") or "song"
        out.append({"section": str(name), "start_bar": cursor,
                    "bars": nb, "energy": float(s.get("energy") or 0.7)})
        cursor += nb
    return out


def _structure_is_cumulative(structure: list[dict[str, Any]]) -> bool:
    """Détecte l'ancien bug start_bar = i+1 (1, 2, 3...) : non cumulatif si une section
    a plus d'une mesure et que start_bar vaut juste l'index+1 partout."""
    if not structure or len(structure) < 2:
        return True
    if not any(int(s.get("bars") or 0) > 1 for s in structure):
        return True
    return not all(int(s.get("start_bar") or 0) == i + 1 for i, s in enumerate(structure))


def upgrade_blueprint_tracks(bp: dict[str, Any]) -> dict[str, Any]:
    """Mise à niveau non destructive d'un blueprint existant (créé avant les correctifs
    qualité sonore) :
    - archétype explicite sur TOUTES les pistes (y compris batterie) ;
    - `lead`/`counter` en `gl.fm` (timbre métallique/électrique) -> plugin chaud de
      l'archétype calibré (ex. gl.warmsynth filtré) ;
    - `perc`/`rim` cloné sur `gl.hat` -> preset percussif distinct (gl.clap) ;
    - `structure[*].start_bar` recalculé en positions cumulées si l'ancien bug i+1
      est détecté.
    Ne touche jamais aux pistes `sample` (chemins fournis par l'utilisateur)."""
    prof = str(bp.get("mix_profile") or "trap_rap")
    val = float((bp.get("emotion_vector") or {}).get("valence", 0.0))
    from gl_dsl import resolve_archetype
    from score_ir import classify_role
    from timbre_pleasantness import pick_gl_plugin
    _ARCH_ROLE = {"kick": "kick", "snare": "snare", "clap": "snare", "hihat": "hihat", "hat": "hihat",
                  "perc": "perc", "rim": "perc", "bass": "bass", "808": "bass", "sub": "bass",
                  "chords": "chords", "keys": "chords", "piano": "chords", "pad": "pad", "strings": "pad",
                  "lead": "lead", "melody": "lead", "counter": "counter", "arp": "counter",
                  "arpeggio": "counter", "pluck": "counter", "fx": "fx"}
    for tr in bp.get("tracks") or []:
        if not isinstance(tr, dict):
            continue
        name = str(tr.get("name") or "").lower()
        role = str(tr.get("role") or "")
        # Corriger les anciens blueprints où `arp`/`pluck`/`piano` étaient classés `drums`
        if role == "drums" and classify_role(name) != "drums":
            role = classify_role(name)
            tr["role"] = role
        arch_role = next((v for k, v in _ARCH_ROLE.items() if k in name), role)
        arch = resolve_archetype(prof, arch_role, valence=val)
        if arch and not tr.get("archetype"):
            tr["archetype"] = f"{prof}:{arch_role}"
        if tr.get("source_type") == "gridline_native":
            if role in ("lead", "counter") and str(tr.get("plugin")) in ("gl.fm", "gl.pluck"):
                plug = pick_gl_plugin(name or role, prof, val)
                tr["plugin"] = plug["plugin"]
                if plug.get("preset"):
                    tr["preset"] = plug["preset"]
                if plug.get("params"):
                    tr["plugin_params"] = plug["params"]
            if role == "bass" and str(tr.get("plugin")) == "gl.fingerbass":
                plug = pick_gl_plugin("bass", prof, val)
                tr["plugin"] = plug["plugin"]
                if plug.get("preset"):
                    tr["preset"] = plug["preset"]
                if plug.get("params"):
                    tr["plugin_params"] = plug["params"]
            if arch_role == "perc" and str(tr.get("plugin")) == "gl.hat":
                tr["plugin"] = "gl.clap"
            if not tr.get("preset") and arch and arch.get("preset") and tr.get("plugin") == arch.get("plugin"):
                tr["preset"] = str(arch["preset"])
    st = bp.get("structure")
    if isinstance(st, list) and st and not _structure_is_cumulative(st):
        bp["structure"] = blueprint_structure(st)
    return bp


def _ensure_blueprint(proj: str, report: dict[str, Any]) -> dict[str, Any]:
    """v4.1/v4.4 — blueprint minimal VALIDE contre schemas/song_blueprint.schema.json, déduit du Strudel :
    tracks = pistes `$` réellement actives (jamais de piste orpheline à 0 note !), chord_progression =
    grille grid(), motif_cell.apex_midi selon valence, structure = sections du @meta."""
    bp_path = os.path.join(proj, "song_blueprint.json")
    haps_path = os.path.join(proj, "composition.strudel.haps.json")
    haps = {}
    if os.path.isfile(haps_path):
        with open(haps_path, encoding="utf-8") as fh:
            haps = json.load(fh)
    active_haps_tracks = [
        str(name) for name, td in (haps.get("tracks") or {}).items()
        if isinstance(td, dict) and (td.get("events") or [])
    ]
    if os.path.isfile(bp_path):
        with open(bp_path, encoding="utf-8") as fh:
            bp_old = json.load(fh)
        bp_up = upgrade_blueprint_tracks(bp_old)
        # v4.4 : synchroniser les pistes du blueprint avec les pistes réellement actives de haps.json
        # (prévient les pistes fantômes à 0 note comme `pad`/`perc` orphelines qui faussent L2/L4)
        if active_haps_tracks:
            from score_ir import classify_role
            from timbre_pleasantness import pick_gl_plugin
            prof0 = str(bp_up.get("mix_profile") or "trap_rap")
            val0 = float((bp_up.get("emotion_vector") or {}).get("valence", 0.0))
            by_name = {str(t.get("name") or "").lower(): t for t in (bp_up.get("tracks") or []) if isinstance(t, dict)}
            synced = []
            used_mixers: set[int] = set()
            next_m = 1
            for nm in active_haps_tracks:
                if nm.lower() in by_name:
                    tr = by_name[nm.lower()]
                    m = int(tr.get("mixer_track") or 0)
                    if m <= 0 or m in used_mixers:
                        while next_m in used_mixers:
                            next_m += 1
                        tr["mixer_track"] = min(16, next_m)
                    used_mixers.add(int(tr["mixer_track"]))
                    synced.append(tr)
                else:
                    role = classify_role(nm)
                    plug = {"plugin": "gl.sampler", "params": {}} if role == "vocals" else pick_gl_plugin(nm.lower(), prof0, val0)
                    while next_m in used_mixers:
                        next_m += 1
                    tr = {
                        "name": nm, "role": role,
                        "source_type": "vocaloid" if role == "vocals" else "gridline_native",
                        "plugin": plug["plugin"], "plugin_params": plug.get("params") or {},
                        "mixer_track": min(16, next_m),
                    }
                    if plug.get("preset"):
                        tr["preset"] = str(plug["preset"])
                    used_mixers.add(int(tr["mixer_track"]))
                    synced.append(tr)
            # Conserver éventuelle piste vocals/remix_stem ajoutée hors Strudel
            for t in (bp_up.get("tracks") or []):
                if isinstance(t, dict) and str(t.get("role") or "") in ("vocals", "remix_stem"):
                    if str(t.get("name") or "").lower() not in {x["name"].lower() for x in synced}:
                        synced.append(t)
            bp_up["tracks"] = synced
        return bp_up
    meta = haps.get("meta") or {}
    from score_ir import classify_role
    from timbre_pleasantness import pick_gl_plugin
    prof0 = str(meta.get("mix_profile") or "trap_rap")
    val0 = float(meta.get("valence") or 0.0)
    tracks = []
    mixer_track = 1
    # rôle fin par NOM de piste pour les archétypes (kick/snare/hihat/perc ont le rôle
    # générique "drums" via classify_role mais leur archétype est par nom de kit)
    _ARCH_ROLE = {"kick": "kick", "snare": "snare", "clap": "snare", "open_hat": "hihat", "ohat": "hihat",
                  "hihat": "hihat", "hat": "hihat",
                  "perc": "perc", "rim": "perc", "bass": "bass", "808": "bass", "sub": "bass",
                  "chords": "chords", "keys": "chords", "piano": "chords", "pad": "pad", "strings": "pad",
                  "lead": "lead", "melody": "lead", "counter": "counter", "arp": "counter", "arpeggio": "counter",
                  "pluck": "counter", "fx": "fx", "vocal": "lead", "vocals": "lead"}
    from gl_dsl import resolve_archetype
    for name in (active_haps_tracks or list((haps.get("tracks") or {}).keys())):
        role = classify_role(name)
        # v4.1 : archetype calibré (profil, rôle, valence) pour TOUTES les pistes, y compris percussions
        if role == "vocals":
            plug = {"plugin": "gl.sampler", "params": {}}
        else:
            plug = pick_gl_plugin(str(name).lower(), prof0, val0)
        plugin = plug["plugin"]
        lname = str(name).lower()
        arch_role = next((v for k, v in _ARCH_ROLE.items() if k in lname), role)
        arch = resolve_archetype(prof0, arch_role, valence=val0)
        tr = {"name": str(name), "role": role,
              "source_type": "vocaloid" if role == "vocals" else "gridline_native",
              "plugin": plugin, "plugin_params": plug.get("params") or {},
              "mixer_track": mixer_track}
        if plug.get("preset"):
            tr["preset"] = str(plug["preset"])
        if arch:
            tr["archetype"] = f"{prof0}:{arch_role}"
        tracks.append(tr)
        mixer_track = mixer_track + 1 if mixer_track < 16 else 1
    if not tracks:
        tracks = [{"name": "lead", "role": "lead", "source_type": "gridline_native", "plugin": "gl.warmsynth", "mixer_track": 1}]
    progression = [c for c in (meta.get("progression") or []) if c]
    chords = list(dict.fromkeys(progression))[:8] or ["Cm7"]
    NOTE_PC = {"c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3, "e": 4, "f": 5, "f#": 6, "gb": 6, "g": 7, "g#": 8, "ab": 8, "a": 9, "a#": 10, "bb": 10, "b": 11}

    def _root_pc(sym: str) -> int:
        m = __import__("re").match(r"^([A-Ga-g])([#b]?)", str(sym))
        return NOTE_PC.get((m.group(1) + m.group(2)).lower(), 0) if m else 0

    chord_progression = [
        {"bar": i + 1, "symbol": str(c), "bass_midi": 36 + _root_pc(c),
         "voicing_midi": [60 + _root_pc(c), 63 + _root_pc(c), 67 + _root_pc(c)]}
        for i, c in enumerate(chords)
    ]
    valence = float(meta.get("valence") or 0.0)
    sections = meta.get("sections") or [{"name": "song", "bars": 16}]
    structure = blueprint_structure(sections)
    # v4.3 (D2) : V/T/E/D optionnels dans @meta alimentent fidèlement emotion_vector
    ev = {
        "valence": valence,
        "tension": float(meta.get("tension", 0.5)),
        "energy": float(meta.get("energy", 0.7)),
        "depth": float(meta.get("depth", 0.5)),
    }
    bp = {
        "title": os.path.basename(proj),
        "genre": str(meta.get("mix_profile") or "trap_rap"),
        "mix_profile": str(meta.get("mix_profile") or "trap_rap"),
        "has_drums": any(classify_role(n) == "drums" for n in (haps.get("tracks") or {})),
        "seed": int(meta.get("seed") or 42),
        "emotion_vector": ev,
        "intent": str(meta.get("intent") or ""),
        "bpm": float(meta.get("bpm") or 120.0),
        "time_signature": {"numerator": int((meta.get("time_signature") or {}).get("numerator") or 4),
                           "denominator": int((meta.get("time_signature") or {}).get("denominator") or 4)},
        "key": str(meta.get("key") or "C"),
        "harmonic_core": {"key": str(meta.get("key") or "C"), "mode": str(meta.get("mode") or "minor"),
                          "progression_bars": 1, "chord_progression": chord_progression,
                          "motif_cell": {"intervals_from_tonic": [0, 3, 7], "rhythm_beats": [0, 2],
                                         "apex_midi": 67 if valence < -0.2 else 72},
                          "phrase_plan": "A-A'-A''-B"},
        "structure": structure,
        "tracks": tracks,
    }
    # v4.3 (D5) : sectionGrid(...) -> harmonic_core.section_progressions (NarrativeHarmony)
    narr = haps.get("narrative") or {}
    sec_grids = narr.get("section_grids") or {}
    if sec_grids:
        from strudel_to_score_ir import symbol_to_roman, parse_key_tonic_pc, _SECTION_KIND_MAP
        tonic_pc = parse_key_tonic_pc(str(meta.get("key") or "C")) or 0
        prog_by_kind: dict[str, list[str]] = {}
        for sname, syms in sec_grids.items():
            if str(sname).lower() == "default" or not syms:
                continue
            low = str(sname).lower().replace("-", "_").replace(" ", "_")
            kind = _SECTION_KIND_MAP.get(low)
            if kind is None:
                kind = "chorus" if any(k in low for k in ("chorus", "refrain", "drop", "climax", "hook")) else "verse"
            prog_by_kind[kind] = [symbol_to_roman(str(s), tonic_pc) if s else "i" for s in syms]
        if prog_by_kind:
            bp["harmonic_core"]["section_progressions"] = prog_by_kind
    import jsonschema
    with open(os.path.join(ROOT, "schemas", "song_blueprint.schema.json"), encoding="utf-8") as fh:
        jsonschema.validate(bp, json.load(fh))  # échec = bug : le blueprint auto doit être valide
    with open(bp_path, "w", encoding="utf-8") as fh:
        json.dump(bp, fh, ensure_ascii=False, indent=2)
    return bp


_SLOT_FOR = {"kick": "kick", "snare": "snare_clap", "clap": "snare_clap", "hihat": "hihat_perc",
             "hat": "hihat_perc", "open_hat": "hihat_perc", "ohat": "hihat_perc", "openhat": "hihat_perc",
             "perc": "hihat_perc", "rim": "hihat_perc",
             "bass": "bass_sub", "808": "bass_sub", "sub": "bass_sub",
             "chords": "chord_keys", "keys": "chord_keys", "piano": "chord_keys",
             "pad": "pad_atmosphere", "strings": "pad_atmosphere",
             "lead": "lead_melody", "melody": "lead_melody", "counter": "lead_melody",
             "arp": "lead_melody", "arpeggio": "lead_melody", "pluck": "lead_melody", "bell": "lead_melody",
             "fx": "fx"}


def _resolve_palette(proj: str, bp: dict, palette_id: str, intent: str = "",
                     palette_strategy: str = "semantic") -> dict:
    """v4.2 — branche les VRAIS samples de l'index sur les pistes du blueprint, quel que soit
    `palette_id` ("auto" = meilleure palette ; sinon la palette demandée, repli meilleure).
    v4.3 (D1) : `intent` (paramètre ou `@meta intent="..."`) pilote le score composite
    S(p) = α·S_intent + β·S_cohérence + γ·S_couverture − λ·P_fallback de `palette_builder` ;
    sans intent, la sélection retombe sur « max samples » + score (comportement v4.2).
    - Scénario B (dossier `Samples/`/`samples/` projet ou `PROJECT_SAMPLES_DIR`) : verrouillé.
    - Scénario A (aucun dossier projet) : interroge `samples.db` (global) sans verrouiller
      faussement la banque racine, avec repli `<racine>/samples` si la DB est vide.
    - F3 : transmet `note_ranges` (depuis `score_ir.json`) à `propose_palettes`.
    - F6 : affectation de fichier unique par piste (`perc != hihat`, préférence `perc/`).
    - Garde finale `enforce_blueprint_sample_fit` (remplace par alternative saine -> `gl.*`,
      0 blocage) + `summarize_musical_safety` (0 token).
    """
    out: dict[str, Any] = {"palette_id": palette_id, "resolved": False}
    try:
        index_dir = os.path.join(ROOT, "mcp-servers", "audio-index")
        if index_dir not in sys.path:
            sys.path.insert(0, index_dir)
        from audit_project_sources import sample_fallback_gate
        from blueprint_safety import summarize_musical_safety
        from indexer import DEFAULT_DB_PATH, reroute_sample_path
        from palette_builder import propose_palettes
        from sample_fit_guard import (
            TONAL_SLOTS,
            cached_note_ranges_and_catalog,
            enforce_blueprint_sample_fit,
            infer_sample_category,
            note_ranges_by_slot,
            prepare_octave_shifted_sample,
            register_fit,
            resolve_catalog_path,
        )
        from timbre_pleasantness import pick_gl_plugin, pleasantness_gate

        try:
            from env_loader import load_dotenv
            load_dotenv()
        except Exception:
            pass

        # Scénario B (verrouillé) uniquement si l'utilisateur a fourni un dossier Samples/ projet
        # ou un PROJECT_SAMPLES_DIR explicite (§5). La banque racine `<racine>/samples` n'est plus
        # verrouillée comme projet : Scénario A interroge d'abord `samples.db`.
        proj_samples = None
        user_locked = False
        for cand in (os.path.join(proj, "Samples"), os.path.join(proj, "samples")):
            if os.path.isdir(cand):
                proj_samples = cand
                user_locked = True
                break
        if proj_samples is None:
            env_proj = os.environ.get("PROJECT_SAMPLES_DIR")
            if env_proj and os.path.isdir(os.path.expanduser(env_proj)):
                proj_samples = os.path.expanduser(env_proj)
                user_locked = True

        # F3 : calculer les plages de notes réelles depuis score_ir.json (avec cache léger §5)
        cached = cached_note_ranges_and_catalog(proj, bp=bp, slot_for=_SLOT_FOR)
        notes_by_track = cached["notes_by_track"]
        note_ranges = cached["note_ranges"]
        # Éviter de fusionner l'ambitus grave/médium d'arp [49..65] avec celui de lead [62..70]
        # (sinon ambitus > 20 st -> candidate_pool['lead_melody'] vidé avant sélection).
        if notes_by_track and ("lead" in notes_by_track or "melody" in notes_by_track):
            _pal_slot_for = dict(_SLOT_FOR)
            for _ak in ("arp", "arpeggio", "counter", "pluck", "bell"):
                _pal_slot_for[_ak] = "counter_melody"
            note_ranges_pal = {
                k: v for k, v in (note_ranges_by_slot(notes_by_track, _pal_slot_for) or {}).items()
                if k != "counter_melody"
            } or note_ranges
        else:
            note_ranges_pal = note_ranges

        needed_roles: list[str] = []
        for tr in bp.get("tracks", []):
            r_tr = str(tr.get("role") or "")
            if r_tr == "vocals":
                continue
            k_tr = str(tr.get("name") or r_tr).lower()
            sr_tr = _SLOT_FOR.get(k_tr, r_tr)
            if sr_tr in ("kick", "snare_clap", "hihat_perc", "bass_sub", "chord_keys", "pad_atmosphere", "lead_melody") and sr_tr not in needed_roles:
                needed_roles.append(sr_tr)

        common_kw = dict(
            mix_profile=str(bp.get("mix_profile") or "trap_rap"),
            emotion_vector=bp.get("emotion_vector") or {},
            target_key=f"{bp.get('key', 'C')} {bp.get('harmonic_core', {}).get('mode', 'minor')}",
            roles=needed_roles or None,
            db_path=DEFAULT_DB_PATH,
            bpm=float(bp.get("bpm") or 0) or None,
            note_ranges=note_ranges_pal or None,
            include_pool=True,
            intent=str(intent or bp.get("intent") or ""),
            palette_strategy=str(palette_strategy or "semantic"),
        )
        if proj_samples is not None:
            res = propose_palettes(project_samples_dir=proj_samples, user_samples_locked=user_locked, **common_kw)
        else:
            res = propose_palettes(project_samples_dir=None, user_samples_locked=False, **common_kw)
            # Repli automatique vers AI_STUDIO_SAMPLES_DIR / <racine>/samples si samples.db est vide/absent
            has_db_samples = any(
                s.get("source_type") in ("sample", "project_sample") and s.get("filepath")
                for p in (res.get("palettes") or [])
                for s in (p.get("slots") or [])
            )
            if not has_db_samples:
                fallback_dir = None
                env_sdir = os.environ.get("AI_STUDIO_SAMPLES_DIR")
                if env_sdir and os.path.isdir(os.path.expanduser(env_sdir)):
                    fallback_dir = os.path.expanduser(env_sdir)
                elif os.path.isdir(os.path.join(ROOT, "samples")):
                    fallback_dir = os.path.join(ROOT, "samples")
                if fallback_dir:
                    proj_samples = fallback_dir
                    res = propose_palettes(project_samples_dir=fallback_dir, user_samples_locked=False, **common_kw)

        pals = res.get("palettes") or []
        if not pals:
            out["reason"] = "no_palette"
            return out

        def _n_samples(p: dict) -> int:
            return sum(1 for s in (p.get("slots") or [])
                       if s.get("source_type") in ("sample", "project_sample") and s.get("filepath"))

        def _rank(p: dict) -> tuple:
            # v4.3 (D1) : avec intent, le score composite (qui inclut déjà la couverture
            # samples saturante à 85 %) prime ; sinon on garde « max samples » (v4.2).
            if intent or bp.get("intent"):
                return (float(p.get("score") or 0.0), _n_samples(p))
            return (_n_samples(p), float(p.get("score") or 0.0))

        # P1-5 (audit rap_ombre_134 §P1-5/§6) : gate BLOQUANT de palette — toute palette avec
        # score < 0.60, cohérence < 0.60 ou collision Bark > 0.65 est REFUSÉE avant sélection :
        # on relance la recherche sur les palettes restantes (SWAP) ; si aucune ne passe, le
        # pipeline échoue (resolved=False) au lieu d'un rendu PASS forcé sur une palette
        # médiocre (audit : score 0.3805, collision 0.846, PASS). Échappatoire : ALLOW_WEAK_PALETTE=1.
        try:
            import palette_selector as _ps
            _allow_weak = str(os.environ.get("ALLOW_WEAK_PALETTE", "")).lower() in ("1", "true", "yes")

            def _gate_of(p: dict) -> dict:
                return _ps.validate_palette_gate({
                    "S_palette": float(p.get("composite_score") or p.get("score") or 0.0),
                    "M_spectral": float(p.get("spectral_overlap") or 0.0),
                    "max_bark_collision": float(p.get("max_bark_collision") or 0.0),
                })

            if not _allow_weak:
                _passing = [p for p in pals if _gate_of(p)["accepted"]]
                if not _passing:
                    out["palette_gate"] = _gate_of(max(pals, key=_rank))
                    out["reason"] = "palette_gate_rejected: " + "; ".join(out["palette_gate"]["reasons"])
                    return out
                pals = _passing
        except Exception:
            pass
        if palette_id and palette_id != "auto":
            chosen = next((p for p in pals if p.get("palette_id") == palette_id), None) or max(pals, key=_rank)
        else:
            chosen = max(pals, key=_rank)
        try:
            import palette_selector as _ps
            out["palette_gate"] = _ps.validate_palette_gate({
                "S_palette": float(chosen.get("composite_score") or chosen.get("score") or 0.0),
                "M_spectral": float(chosen.get("spectral_overlap") or 0.0),
                "max_bark_collision": float(chosen.get("max_bark_collision") or 0.0),
            })
        except Exception:
            pass
        slots = chosen.get("slots") or []
        role_to_slot = {str(s.get("role")): s for s in slots}
        candidate_pool: dict[str, list[dict[str, Any]]] = res.get("candidate_pool") or {}
        valence = float((bp.get("emotion_vector") or {}).get("valence", 0.0))
        prof = str(bp.get("mix_profile") or "trap_rap")

        # Hauteurs notées des pistes (score_ir.json) : pour les PERCUSSIONS, root_note = hauteur
        # notée du kit (kick=36, snare=38, hihat=42...) et PAS le pitch détecté du one-shot
        notated: dict[str, int] = {}
        for tname, ps in notes_by_track.items():
            if ps:
                notated[str(tname).lower()] = max(set(ps), key=ps.count)

        GM_DRUM = {"kick": 36, "snare": 38, "clap": 39, "hihat": 42, "hat": 42, "open_hat": 46, "ohat": 46, "openhat": 46, "perc": 39, "rim": 37}
        PERC_SLOT_ROLES = {"kick", "snare_clap", "hihat_perc"}

        used_paths: set[str] = set()
        used_centroids: dict[str, float] = {}
        used_families: set[str] = set()
        proj_seed = int(bp.get("seed") or 0)
        eff_intent_l = str(intent or bp.get("intent") or "").lower()
        import re as _re_int
        eff_intent_toks = set(_re_int.findall(r"[a-zàâäéèêëîïôöùûüç0-9]+", eff_intent_l))
        wants_keys_organic = bool(
            eff_intent_toks & {"piano", "rhodes", "keys", "boombap", "boom", "bap", "soul", "soulful", "jazz", "lofi", "felt"}
        ) or (prof in ("lofi_chill", "jazz_acoustic") and not (eff_intent_toks & {"synth", "bell", "pad", "electronic", "drill", "trap"}))
        wants_synth_modern = bool(
            eff_intent_toks & {"trap", "drill", "synth", "synthe", "synthé", "pad", "bell", "cloche", "pluck", "edm", "house", "club", "electronic", "tense", "atmospheric", "strings", "cordes", "ambient", "cinematic", "orchestral"}
        ) or (prof in ("edm_club", "classical_ambient") and not wants_keys_organic)
        wants_bell = bool(eff_intent_toks & {"bell", "cloche", "chime", "glassy", "crystal", "hypnotic"})
        wants_pad = bool(eff_intent_toks & {"pad", "nappe", "atmospheric", "atmosphérique", "ambient", "ethereal", "dreamy", "cloud"})
        wants_strings = bool(eff_intent_toks & {"strings", "cordes", "orchestral", "cinematic", "classical", "epic"}) or (
            prof == "classical_ambient" and not wants_keys_organic
        )
        wants_acoustic_bass = bool(
            (eff_intent_toks & {"acoustic", "jazz", "boombap", "boom", "bap", "soul", "soulful", "finger", "upright", "rock"})
            and not (eff_intent_toks & {"808", "trap", "drill", "slide"})
        )
        wants_808 = bool(eff_intent_toks & {"808", "trap", "drill", "slide", "sub"}) or (
            prof == "trap_rap" and not wants_acoustic_bass
        )

        def _pick_unique_from_pool(slot_role: str, track_key: str) -> dict[str, Any] | None:
            pool_cands = list(candidate_pool.get(slot_role) or [])
            if any(k in track_key for k in ("arp", "counter", "pluck")):
                seen_fp = {str(c.get("filepath") or "") for c in pool_cands}
                for c_alt in (candidate_pool.get("chord_keys") or []):
                    fp_alt = str(c_alt.get("filepath") or "")
                    if fp_alt and fp_alt not in seen_fp:
                        pool_cands.append(c_alt)
                        seen_fp.add(fp_alt)
                # Compléter avec les guitares/plucks propres de samples.db si le plafond plus aigu
                # de chord_keys les a écartés (ex. Acoustic Guitar root=52 pour arp [48..65]).
                if (not user_locked) and ("piano" in used_families or "guitar" in eff_intent_toks or "guitare" in eff_intent_toks) and DEFAULT_DB_PATH and os.path.isfile(str(DEFAULT_DB_PATH)):
                    try:
                        import sqlite3 as _sq_arp
                        _c_arp = _sq_arp.connect(str(DEFAULT_DB_PATH))
                        _c_arp.row_factory = _sq_arp.Row
                        for _rw in _c_arp.execute("""
                            SELECT s.path AS filepath, s.category, d.sample_nature, d.playable_chromatically,
                                   d.recommended_root_midi AS midi_root, d.recommended_fine_tune_ct,
                                   d.duration_s, d.attack_ms, d.centroid_hz, d.phase_corr, d.low_mid_corr,
                                   d.r_harsh, d.roughness, d.peak_harsh_db, d.crest_factor_db
                            FROM samples s
                            JOIN sample_dsp_metrics d ON d.sample_id = s.id
                            WHERE s.category IN ('guitar', 'pluck', 'harp')
                              AND COALESCE(d.hard_reject, 0) = 0
                              AND COALESCE(d.playable_chromatically, 0) = 1
                              AND COALESCE(d.sample_nature, '') = 'mono_oneshot'
                              AND d.recommended_root_midi IS NOT NULL
                              AND COALESCE(d.phase_corr, 0.0) <= 0.992
                            ORDER BY d.duration_s DESC
                            LIMIT 12
                        """):
                            _fp_g = str(_rw["filepath"] or "")
                            if _fp_g and _fp_g not in seen_fp and os.path.isfile(_fp_g):
                                _g_item = dict(_rw)
                                _g_item["source_type"] = "sample"
                                _g_item["role"] = slot_role
                                _g_item["role_score"] = 0.85
                                _g_item["comfort_score"] = 0.88
                                _g_item["intent_match"] = 0.18 if ("guitar" in eff_intent_toks or "guitare" in eff_intent_toks) else 0.08
                                pool_cands.append(_g_item)
                                seen_fp.add(_fp_g)
                        _c_arp.close()
                    except Exception:
                        pass
            if track_key == "kick":
                def _kick_rank(c: dict[str, Any]) -> tuple[int, float]:
                    cat_c = infer_sample_category(c.get("category"), c.get("filepath"))
                    cat_tier = 0 if cat_c == "kick" else (1 if cat_c == "808" else 2)
                    sc = float(c.get("role_score", 0.5)) * 0.6 + float(c.get("comfort_score", 0.5)) * 0.4 + float(c.get("intent_match") or 0.0)
                    return (cat_tier, -sc)

                pool_cands.sort(key=_kick_rank)
            elif track_key in ("perc", "rim"):
                def _perc_rank(c: dict[str, Any]) -> tuple[int, int, float]:
                    fp_l = os.path.basename(str(c.get("filepath") or "")).lower()
                    cat_c = infer_sample_category(c.get("category"), c.get("filepath"))
                    # Éviter les crash/cymbales longues sur un rôle perc/rim rythmique
                    is_crash = 1 if any(w in fp_l for w in ("crash", "cymbal", "swell", "rev")) else 0
                    cat_ok = 0 if cat_c == "perc" else 1
                    sc = float(c.get("role_score", 0.5)) * 0.6 + float(c.get("comfort_score", 0.5)) * 0.4
                    return (is_crash, cat_ok, -sc)

                pool_cands.sort(key=_perc_rank)
            elif track_key in ("snare", "clap"):
                def _snare_rank(c: dict[str, Any]) -> tuple[int, float]:
                    fp_l = os.path.basename(str(c.get("filepath") or "")).lower()
                    is_dirty = 1 if any(w in fp_l for w in ("distort", "crunch", "clip", "noisy", "bitcrush")) else 0
                    sc = float(c.get("role_score", 0.5)) * 0.6 + float(c.get("comfort_score", 0.5)) * 0.4 + float(c.get("intent_match") or 0.0)
                    return (is_dirty, -sc)

                pool_cands.sort(key=_snare_rank)
            elif track_key in ("hihat", "hat"):
                # Un closed hi-hat rapide (croches/rolls) ne doit JAMAIS choisir un Open Hat (long decay métallique !)
                def _is_open_hat(c: dict[str, Any]) -> bool:
                    cat_c = infer_sample_category(c.get("category"), c.get("filepath"))
                    bn = os.path.basename(str(c.get("filepath") or "")).lower()
                    return cat_c == "open_hat" or any(w in bn for w in ("open", "ohat", "crash", "ride", " oh", "_oh", "(oh)"))

                closed_only = [
                    c for c in pool_cands
                    if infer_sample_category(c.get("category"), c.get("filepath")) == "hat" and not _is_open_hat(c)
                ]
                pool_cands = closed_only or [
                    c for c in pool_cands
                    if infer_sample_category(c.get("category"), c.get("filepath")) in ("hat", "open_hat")
                ]
                pool_cands.sort(
                    key=lambda c: (
                        1 if _is_open_hat(c) else 0,
                        -(float(c.get("role_score", 0.5)) * 0.6 + float(c.get("comfort_score", 0.5)) * 0.4),
                    )
                )
            elif track_key in ("open_hat", "ohat", "openhat"):
                # Un open hat dédié privilégie strictement `open_hat/` (jamais un closed hat sec)
                def _is_open_hat2(c: dict[str, Any]) -> bool:
                    cat_c = infer_sample_category(c.get("category"), c.get("filepath"))
                    bn = os.path.basename(str(c.get("filepath") or "")).lower()
                    return cat_c == "open_hat" or "open" in bn or "ohat" in bn

                open_only = [c for c in pool_cands if _is_open_hat2(c)]
                pool_cands = open_only or [
                    c for c in pool_cands
                    if infer_sample_category(c.get("category"), c.get("filepath")) in ("open_hat", "hat")
                ]
                pool_cands.sort(
                    key=lambda c: (
                        0 if _is_open_hat2(c) else 1,
                        -(float(c.get("role_score", 0.5)) * 0.6 + float(c.get("comfort_score", 0.5)) * 0.4),
                    )
                )
            elif slot_role in TONAL_SLOTS:
                # Classement tonal conscient de l'intention, du genre et de `intent_match` (CLAP + lexical) :
                # jamais de Rhodes/piano imposé de force sur Trap/Drill/EDM quand des synthés/bells/pads existent !
                def _tonal_rank(c: dict[str, Any]) -> tuple[int, float]:
                    fp_l = os.path.basename(str(c.get("filepath") or "")).lower()
                    cat_c = infer_sample_category(c.get("category"), c.get("filepath"))
                    att = float(c.get("attack_ms") or 20.0)
                    im = float(c.get("intent_match") or 0.0)
                    is_swell_rev = any(w in fp_l for w in ("swell", "_rev", "reverse"))
                    is_loop_name = (
                        "8bar" in fp_l
                        or "loop" in fp_l
                        or (bool(c.get("is_loop")) and str(c.get("sample_nature") or "") != "mono_oneshot")
                    )
                    is_rhodes = "rhodes" in fp_l
                    is_synth_pad = cat_c in ("synth", "pad") or any(w in fp_l for w in ("synth", "pad", "cloud", "hi str", "string", "pluck", "bell"))
                    is_bell_pluck = any(w in fp_l for w in ("bell", "pluck", "kalimba", "mallet", "chime"))
                    is_inharmonic = str(c.get("sample_nature") or "") == "inharmonic_bell_or_fx" or float(c.get("inharmonicity") or 0.0) > 0.15
                    pref = 2
                    if slot_role == "bass_sub":
                        if wants_acoustic_bass:
                            if cat_c == "bass" or "bass guitar" in fp_l or "finger" in fp_l:
                                pref = 0
                            else:
                                pref = 2
                        elif wants_808:
                            if cat_c == "808" or "808" in fp_l:
                                pref = 0
                            elif cat_c == "bass" and "bass guitar" not in fp_l:
                                pref = 1
                            else:
                                pref = 2
                        else:
                            pref = 0 if cat_c in ("808", "bass") else 1
                    elif "pad" in track_key or "string" in track_key:
                        ch_cent = used_centroids.get("chords") or used_centroids.get("keys") or 0.0
                        c_cent = float(c.get("centroid_hz") or 0.0)
                        same_band = bool(ch_cent > 0 and c_cent > 0 and abs(c_cent - ch_cent) < 150.0)
                        if is_loop_name:
                            pref = 4
                        elif ("pad" in fp_l or "cloud" in fp_l or "sustain" in fp_l or "hi str" in fp_l or "string" in fp_l or cat_c == "pad") and not is_swell_rev:
                            pref = 1 if same_band else 0
                        elif cat_c in ("synth", "vocal", "piano") and not is_swell_rev:
                            pref = 2 if same_band else 1
                        elif "pluck" in fp_l or "bell" in fp_l:
                            pref = 3
                    elif "chord" in track_key or "key" in track_key or "piano" in track_key:
                        if is_swell_rev or is_loop_name or att > 1500.0:
                            pref = 4
                        elif wants_strings and ("hi str" in fp_l or "string" in fp_l or "pad" in fp_l):
                            pref = 0
                        elif wants_synth_modern and not wants_keys_organic:
                            if is_synth_pad and not is_rhodes:
                                pref = 0
                            elif cat_c in ("piano", "guitar") and not is_rhodes and "lead" not in fp_l and "pizz" not in fp_l:
                                pref = 1
                            elif is_rhodes:
                                pref = 2
                        else:
                            if ("rhodes" in fp_l or "piano" in fp_l) and "lead" not in fp_l and "pizz" not in fp_l:
                                pref = 0
                            elif cat_c in ("piano", "guitar"):
                                pref = 1
                            elif "pad" in fp_l or cat_c == "synth":
                                pref = 1 if wants_pad else 2
                    elif any(k in track_key for k in ("arp", "counter", "pluck")):
                        _piano_used = "piano" in used_families
                        if is_swell_rev or is_loop_name or att > 1500.0 or "jrhodes" in fp_l:
                            pref = 5
                        elif wants_bell and is_bell_pluck and att <= 220.0:
                            pref = 0
                        elif _piano_used and cat_c in ("guitar", "harp", "pluck") and att <= 80.0 and float(c.get("duration_s") or 0.5) >= 0.25:
                            pref = 0
                        elif cat_c == "guitar" and att <= 80.0 and float(c.get("duration_s") or 0.5) >= 0.25:
                            pref = 0
                        elif cat_c == "piano" and not is_rhodes and "jrhodes" not in fp_l and att <= 80.0 and float(c.get("duration_s") or 0.5) >= 0.42:
                            pref = 3 if _piano_used else 0
                        elif is_synth_pad and not is_rhodes and att <= 220.0:
                            pref = 1
                        elif is_bell_pluck and att <= 220.0:
                            pref = 2
                        else:
                            pref = 4
                    elif any(k in track_key for k in ("lead", "melody")):
                        if is_swell_rev or is_loop_name or att > 1500.0 or "jrhodes" in fp_l:
                            pref = 5
                        elif wants_synth_modern and not wants_keys_organic:
                            if (wants_bell and is_bell_pluck) or (is_synth_pad and not is_rhodes and att <= 220.0):
                                pref = 0
                            elif "headroom_piano_lead" in fp_l or (cat_c in ("piano", "guitar") and not is_rhodes and att <= 80.0):
                                pref = 1
                            elif is_rhodes:
                                pref = 3
                            elif cat_c == "vocal" and not is_swell_rev:
                                pref = 2
                        else:
                            if "headroom_piano_lead" in fp_l or "lead" in fp_l or "tine" in fp_l or "pizz" in fp_l or cat_c == "guitar":
                                chords_has_rhodes = any("rhodes" in p for p in used_paths)
                                if chords_has_rhodes and is_rhodes:
                                    pref = 2
                                else:
                                    pref = 0
                            elif cat_c == "piano" and "pad" not in fp_l and not is_rhodes and att <= 80.0:
                                pref = 1
                            elif (is_bell_pluck or cat_c == "synth") and "pad" not in fp_l and att <= 80.0:
                                pref = 1 if wants_bell else 3
                            elif cat_c == "vocal" and not is_swell_rev:
                                pref = 3
                    if is_inharmonic or "jrhodes" in fp_l:
                        pref = max(pref, 4)
                    if slot_role in ("chord_keys", "pad_atmosphere", "lead_melody") or any(k in track_key for k in ("arp", "counter", "pluck", "pad", "chord")):
                        try:
                            if float(c.get("phase_corr") or 0.0) > 0.992:
                                pref = max(pref, 4)
                        except Exception:
                            pass
                    bell_bonus = 0.14 if (wants_bell and not is_inharmonic and any(w in fp_l for w in ("bell", "chime"))) else 0.0
                    str_bonus = 0.12 if (wants_strings and any(w in fp_l for w in ("hi str", "string", "pad", "cloud"))) else 0.0
                    sc = float(c.get("role_score", 0.5)) * 0.45 + float(c.get("comfort_score", 0.5)) * 0.30 + im + bell_bonus + str_bonus
                    return (pref, -sc)

                pool_cands.sort(key=_tonal_rank)

            trk_notes = notes_by_track.get(track_key)
            valid_cands: list[tuple[int, dict[str, Any]]] = []
            try:
                from bottom_up_analyzer import _audit_tonal_sample_waveform
            except Exception:
                _audit_tonal_sample_waveform = None
            for idx_c, c in enumerate(pool_cands):
                if c.get("source_type") not in ("sample", "project_sample"):
                    continue
                rp = reroute_sample_path(c.get("filepath"))
                if not rp:
                    continue
                norm = os.path.normpath(os.path.abspath(rp)).lower()
                if norm in used_paths:
                    continue
                if slot_role in TONAL_SLOTS:
                    if c.get("midi_root") is None:
                        continue
                    if trk_notes:
                        _rf_c = register_fit(c.get("midi_root"), trk_notes, c, role=slot_role)
                        if not (_rf_c["ok"] or _rf_c.get("multizone_viable")):
                            continue
                    # Garde audio directe sur la forme d'onde (bloque tout chop multi-notes)
                    if _audit_tonal_sample_waveform is not None and _audit_tonal_sample_waveform(rp, slot_role):
                        continue
                gate_role = track_key if any(k in track_key for k in ("arp", "counter")) else slot_role
                if pleasantness_gate({
                    "r_harsh": c.get("r_harsh"), "roughness": c.get("roughness"),
                    "peak_harsh_db": c.get("peak_harsh_db"), "comfort_score": c.get("comfort_score"),
                    "centroid_hz": c.get("centroid_hz"), "crest_factor_db": c.get("crest_factor_db"),
                    "sample_nature": c.get("sample_nature"), "category": c.get("category"),
                    "inharmonicity": c.get("inharmonicity"), "filepath": rp,
                }, gate_role)["verdict"] == "SWAP":
                    continue
                copied = dict(c)
                copied["filepath"] = rp
                if slot_role in TONAL_SLOTS:
                    tier_k = _tonal_rank(c)[0]
                elif track_key == "kick":
                    tier_k = _kick_rank(c)[0]
                elif track_key in ("perc", "rim"):
                    tier_k = _perc_rank(c)[0] * 10 + _perc_rank(c)[1]
                elif track_key in ("snare", "clap"):
                    tier_k = _snare_rank(c)[0]
                else:
                    tier_k = 0
                valid_cands.append((tier_k, copied))
                if len(valid_cands) >= 4:
                    break
            if not valid_cands:
                return None
            # Diversité déterministe pilotée par le seed du morceau parmi les meilleurs candidats
            # du même rang de préférence (évite que 2 morceaux distincts choisissent les mêmes sons)
            best_tier = valid_cands[0][0]
            top_same_tier = [vc[1] for vc in valid_cands if vc[0] == best_tier][:3]
            if proj_seed and len(top_same_tier) > 1:
                slot_h = int(hashlib.sha256(f"{proj_seed}:{track_key}:{slot_role}".encode("utf-8")).hexdigest()[:8], 16)
                return top_same_tier[slot_h % len(top_same_tier)]
            return top_same_tier[0]

        synth_pool: dict[str, list[dict[str, Any]]] = res.get("synth_pool") or {}
        used_synth_presets: set[tuple[str, str]] = set()
        eff_intent_l = str(intent or bp.get("intent") or "").lower()
        eff_prof_l = str(prof or "trap_rap").lower()

        def _pick_sfz_for_track(slot_role: str, track_key: str) -> str | None:
            """Sélectionne une vraie banque SFZ multi-samplée (`headroom-piano`) pour
            accords (`Intimate Piano.sfz`) et lead piano (`Headroom Piano Clean.sfz`),
            sans varispeed +12 st ni SoundFont orgue 80s."""
            if user_locked or slot_role not in ("chord_keys", "lead_melody"):
                return None
            wants_pure_synth = (
                any(w in eff_intent_l for w in ("synth", "drone", "electronic", "edm", "acid"))
                and not any(w in eff_intent_l for w in ("piano", "keys", "boombap", "jazz", "soul", "lofi"))
            )
            if wants_pure_synth:
                return None
            is_keys_role = slot_role == "chord_keys" or any(k in track_key for k in ("chord", "piano", "key"))
            is_piano_lead = (
                slot_role == "lead_melody"
                and any(k in track_key for k in ("lead", "melody"))
                and any(w in eff_intent_l for w in ("piano", "keys", "melodic", "rap", "intimate", "moody"))
                and not any(w in eff_intent_l for w in ("flute", "bell", "vocal"))
            )
            if not (is_keys_role or is_piano_lead):
                return None
            try:
                from sfz_render import python_sfz_available
            except Exception:
                return None
            sfz_root = os.path.join(ROOT, "soundbanks", "sfz")
            intimate = os.path.join(sfz_root, "headroom-piano", "Intimate Piano.sfz")
            clean_p = os.path.join(sfz_root, "headroom-piano", "Headroom Piano Clean.sfz")
            if is_piano_lead and not is_keys_role:
                order = (clean_p, intimate)
            elif valence < -0.2 or any(w in eff_intent_l for w in ("intimate", "dark", "moody", "sad", "sombre", "trap", "rap")):
                order = (intimate, clean_p)
            else:
                order = (clean_p, intimate)
            for cand_sfz in order:
                if python_sfz_available(cand_sfz):
                    return cand_sfz
            return None

        def _pick_unique_synth_preset(slot_role: str, track_key: str) -> dict[str, Any]:
            """Sélectionne un preset indexé unique dans `synth_pool` (jamais deux pistes sur le même)."""
            from gl_dsl import SUBTRACTIVE_SYNTH_PLUGINS
            cands = list(synth_pool.get(slot_role) or [])
            eff_toks = set(re.findall(r"[a-zàâäéèêëîïôöùûüç]+", eff_intent_l))
            scored: list[tuple[float, dict[str, Any]]] = []
            for c in cands:
                plug = str(c.get("plugin") or "")
                preset = str(c.get("preset") or "")
                if not plug or not preset:
                    continue
                if (plug, preset) in used_synth_presets:
                    continue
                if "init" in preset.lower() or "gated" in preset.lower():
                    continue
                sc = float(c.get("role_score", 0.7)) * 0.50 + float(c.get("comfort_score", 0.8)) * 0.30
                sc += float(c.get("intent_match") or 0.0)
                tags_l = f"{plug} {preset} {c.get('tags') or ''} {c.get('timbre_card') or ''}".lower()
                # Match lexical fin sur intention + préférences genre
                tag_words = set(re.findall(r"[a-z0-9]+", tags_l))
                sc += 0.06 * min(4, len(eff_toks & tag_words))
                if track_key in ("arp", "counter") and any(w in tags_l for w in ("arp", "pluck", "nylon", "harp", "pick")):
                    sc += 0.14
                elif track_key == "pad" and any(w in tags_l for w in ("pad", "string", "warm", "velvet", "polar", "breath")):
                    sc += 0.14
                elif track_key == "lead" and any(w in tags_l for w in ("lead", "pluck", "bell", "brass", "nylon", "glass")):
                    sc += 0.12
                if valence < -0.2 and plug in ("gl.additive", "gl.wavetable", "gl.plasma", "gl.pixeltone"):
                    sc -= 0.18
                if valence >= 0.0 and any(w in tags_l for w in ("rhodes", "tine", "warm", "piano", "acoustic")):
                    sc += 0.10
                scored.append((sc, c))
            if scored:
                scored.sort(key=lambda pair: -pair[0])
                top_n = [c for _s, c in scored[: min(3, len(scored))]]
                if proj_seed and len(top_n) > 1:
                    h_idx = int(hashlib.sha256(f"{proj_seed}:{track_key}:{slot_role}".encode("utf-8")).hexdigest()[:8], 16)
                    chosen_p = top_n[h_idx % len(top_n)]
                else:
                    chosen_p = top_n[0]
                plug = str(chosen_p["plugin"])
                preset = str(chosen_p["preset"])
                used_synth_presets.add((plug, preset))
                params = dict((chosen_p.get("gl_dsl_hint") or {}).get("archetype_params") or {})
                if slot_role in TONAL_SLOTS and plug not in SUBTRACTIVE_SYNTH_PLUGINS:
                    from sample_fit_guard import _soft_tonal_params
                    params = _soft_tonal_params(slot_role, params, valence=valence, plugin=plug, has_preset=True)
                return {"plugin": plug, "preset": preset, "params": params}
            return pick_gl_plugin(track_key, prof, valence)

        for tr in bp.get("tracks", []):
            role = str(tr.get("role") or "")
            if role == "vocals":
                continue
            key = str(tr.get("name") or role).lower()
            slot_role = _SLOT_FOR.get(key, role)
            slot = role_to_slot.get(slot_role)
            chosen_slot = slot

            # 0. Banque SFZ multi-samplée réelle en priorité pour accords piano/Rhodes
            sfz_pick = _pick_sfz_for_track(slot_role, key)
            if sfz_pick:
                tr["source_type"] = "sfz"
                tr["sfz_path"] = sfz_pick
                tr["plugin"] = "sfz_render"
                for stale_k in ("preset", "plugin_params", "sample_path", "root_note", "fine_tune_ct", "multizone"):
                    tr.pop(stale_k, None)
                if "piano" in os.path.basename(sfz_pick).lower():
                    used_families.add("piano")
                continue

            # F6 + variété déterministe par seed : éviter le partage de fichier (perc != hihat)
            # et varier proprement les kits (kick/snare/808/hats) entre 2 morceaux de seeds différents
            if (key in ("perc", "rim", "hihat", "hat", "open_hat") or (proj_seed and key in ("kick", "snare", "clap", "bass", "808"))) and candidate_pool.get(slot_role):
                alt_drum = _pick_unique_from_pool(slot_role, key)
                if alt_drum is not None:
                    chosen_slot = alt_drum

            # Priorité absolue aux vrais samples du dossier `samples/` sur les pistes tonales :
            # utiliser le classement musical dédié du pool (808 vs basse acoustique, Rhodes/piano sur
            # boom bap/jazz, synthé/pad/bell/strings sur trap/drill/edm/ambient).
            if slot_role in ("bass_sub", "chord_keys", "pad_atmosphere", "lead_melody") and candidate_pool.get(slot_role):
                alt_ranked = _pick_unique_from_pool(slot_role, key)
                if alt_ranked is not None:
                    chosen_slot = alt_ranked

            need_real_pick = not chosen_slot or chosen_slot.get("source_type") not in ("sample", "project_sample")
            if (not need_real_pick) and slot_role in TONAL_SLOTS and notes_by_track.get(key):
                if chosen_slot.get("midi_root") is None:
                    need_real_pick = True
                else:
                    _rf_sel = register_fit(
                        chosen_slot.get("midi_root"), notes_by_track.get(key), chosen_slot, role=slot_role
                    )
                    if not (_rf_sel["ok"] or _rf_sel.get("multizone_viable")):
                        need_real_pick = True
            if need_real_pick and candidate_pool.get(slot_role):
                alt_real = _pick_unique_from_pool(slot_role, key)
                if alt_real is not None:
                    chosen_slot = alt_real

            rpath = reroute_sample_path(chosen_slot.get("filepath")) if chosen_slot else None
            if rpath and os.path.normpath(os.path.abspath(rpath)).lower() in used_paths:
                alt = _pick_unique_from_pool(slot_role, key)
                if alt is not None:
                    chosen_slot = alt
                    rpath = alt["filepath"]
                else:
                    chosen_slot = None
                    rpath = None

            gate_role_chosen = key if any(k in key for k in ("arp", "counter")) else str((chosen_slot or {}).get("role") or slot_role)
            if (chosen_slot and chosen_slot.get("source_type") in ("sample", "project_sample") and rpath
                    and pleasantness_gate({
                        "r_harsh": chosen_slot.get("r_harsh"), "roughness": chosen_slot.get("roughness"),
                        "peak_harsh_db": chosen_slot.get("peak_harsh_db"), "comfort_score": chosen_slot.get("comfort_score"),
                        "centroid_hz": chosen_slot.get("centroid_hz"), "crest_factor_db": chosen_slot.get("crest_factor_db"),
                        "sample_nature": chosen_slot.get("sample_nature"), "category": chosen_slot.get("category"),
                        "inharmonicity": chosen_slot.get("inharmonicity"), "filepath": rpath,
                    }, gate_role_chosen)["verdict"] != "SWAP"):
                is_perc_track = role == "drums" or key in GM_DRUM or str(chosen_slot.get("role")) in PERC_SLOT_ROLES
                if is_perc_track:
                    rn = notated.get(key) or GM_DRUM.get(key) or chosen_slot.get("midi_root")
                else:
                    rn = chosen_slot.get("midi_root")
                if rn is None:
                    pg = _pick_unique_synth_preset(slot_role, key)
                    tr["source_type"] = "gridline_native"
                    tr["plugin"] = pg["plugin"]
                    if pg.get("preset"):
                        tr["preset"] = str(pg["preset"])
                    else:
                        tr.pop("preset", None)
                    if pg.get("params"):
                        tr["plugin_params"] = pg["params"]
                    for stale_k in ("sample_path", "root_note", "fine_tune_ct"):
                        tr.pop(stale_k, None)
                    continue
                # Auto-dérivation polyphase ±12 st sans artefacts phase-vocoder pour TOUT sample tonal
                # de `samples/` décalé d'une octave (808 C1 -> C2, synth/pad/vocal C5 -> C4, etc.)
                eff_path = rpath
                eff_rn = int(max(0, min(127, int(rn))))
                use_multizone = False
                if not is_perc_track and slot_role in TONAL_SLOTS:
                    rf_t = register_fit(eff_rn, notes_by_track.get(key), chosen_slot, role=slot_role)
                    shift_st = int(rf_t.get("octave_shift_st") or 0)
                    if not rf_t["ok"] and rf_t.get("multizone_viable"):
                        shift_st = int(rf_t.get("multizone_octave_shift_st") or 0)
                        use_multizone = True
                    elif rf_t.get("needs_multizone"):
                        use_multizone = True
                    if shift_st in (-12, 12):
                        derived = prepare_octave_shifted_sample(rpath, proj, eff_rn, shift_st // 12)
                        if derived is not None:
                            eff_path, eff_rn = derived
                tr["source_type"] = "sample"
                tr["sample_path"] = eff_path
                tr["plugin"] = "gl.sampler"
                tr.pop("preset", None)
                tr.pop("plugin_params", None)
                tr["root_note"] = eff_rn
                if use_multizone:
                    tr["multizone"] = True
                else:
                    tr.pop("multizone", None)
                # Ne JAMAIS appliquer fine_tune_ct mélodique sur les percussions non-kick (snare/clap/hihat/perc)
                if is_perc_track and key != "kick":
                    tr["fine_tune_ct"] = 0
                elif chosen_slot.get("recommended_fine_tune_ct"):
                    tr["fine_tune_ct"] = int(chosen_slot["recommended_fine_tune_ct"])
                else:
                    tr.pop("fine_tune_ct", None)
                used_paths.add(os.path.normpath(os.path.abspath(rpath)).lower())
                if not is_perc_track:
                    _cat_u = infer_sample_category(chosen_slot.get("category"), rpath)
                    if _cat_u in ("piano", "guitar", "pad", "synth", "bell"):
                        used_families.add(_cat_u)
                if chosen_slot.get("centroid_hz") is not None:
                    used_centroids[key] = float(chosen_slot["centroid_hz"])
            else:
                pg = _pick_unique_synth_preset(slot_role, key)
                tr["source_type"] = "gridline_native"
                tr["plugin"] = pg["plugin"]
                if pg.get("preset"):
                    tr["preset"] = str(pg["preset"])
                else:
                    tr.pop("preset", None)
                if pg.get("params"):
                    tr["plugin_params"] = pg["params"]  # cutoff/ADSR bornés, appliqués au rendu
                for stale_k in ("sample_path", "root_note", "fine_tune_ct"):
                    tr.pop(stale_k, None)

        # Garde finale (F3/F4/F5/F6) : vérifie cohérence complète du blueprint, substitue sinon gl.*
        cat_path = _sound_source_path(proj, bp={"palette": {"project_samples_dir": proj_samples}})
        guard_rep = enforce_blueprint_sample_fit(
            bp,
            notes_by_track=notes_by_track,
            catalog_path=cat_path,
            pool_by_role=candidate_pool,
            valence=valence,
            mix_profile=prof,
            slot_for=_SLOT_FOR,
            write_diag_dir=proj,
        )

        n_samples = sum(
            1 for tr in (bp.get("tracks") or [])
            if isinstance(tr, dict) and (
                (tr.get("source_type") in ("sample", "loop") and tr.get("sample_path"))
                or (tr.get("source_type") == "sfz" and tr.get("sfz_path"))
            )
        )
        safety_rep = summarize_musical_safety(
            bp, catalog_path=cat_path, notes_by_track=notes_by_track or None, project_dir=proj
        )
        s_max_violations = sum(
            1 for iss in (safety_rep.get("issues") or [])
            if iss.get("code") == "max_semitone_shift_exceeded"
        )

        # Garde-fou anti-fallback-silencieux (P0 + F8)
        allow_fallback = str(os.environ.get("ALLOW_SYNTH_FALLBACK", "")).lower() in ("1", "true", "yes")
        gate_res = sample_fallback_gate(
            bp,
            {"slots": chosen.get("slots") or []},
            slot_for=_SLOT_FOR,
            min_ratio=0.7,
            allow_override=allow_fallback,
            s_max_violations=s_max_violations,
            intent=str(intent or bp.get("intent") or ""),
            timbre_coherence_score=(chosen.get("timbre_coherence") or {}).get("score")
            if isinstance(chosen.get("timbre_coherence"), dict) else None,
        )
        gate_res["n_samples"] = n_samples
        gate_res["sample_coverage_ratio"] = round(
            (n_samples / gate_res["n_tracks_with_available_samples"])
            if gate_res["n_tracks_with_available_samples"] else 1.0,
            3,
        )
        ratio_pass = bool(gate_res["passed"] or allow_fallback or gate_res["n_tracks_with_available_samples"] == 0)
        gate_res["passed"] = bool(ratio_pass and s_max_violations <= 1)
        gate_res["gate"] = "PASS" if gate_res["passed"] else "FAIL"
        p9_gate = str(gate_res.get("fallback_gate_phase9") or "PASS")
        if not allow_fallback and p9_gate in ("WARN", "FAIL"):
            order = {"PASS": 0, "WARN": 1, "FAIL": 2}
            worst = max((gate_res["gate"], p9_gate), key=lambda g: order.get(g, 0))
            gate_res["gate"] = worst
            gate_res["passed"] = worst != "FAIL"
        fallback_tracks = gate_res["fallback_tracks"]
        sel_trace = res.get("selection_trace") or {}
        n_excluded = int(sel_trace.get("total_excluded") or 0)
        ms_compact = {
            "ok": safety_rep.get("ok"),
            "errors": safety_rep.get("errors", 0),
            "warnings": safety_rep.get("warnings", 0),
            "catalog": safety_rep.get("catalog"),
            "catalog_missing": safety_rep.get("catalog_missing", False),
        }
        sg_compact = {
            "status": guard_rep["status"],
            "n_fixed": guard_rep["n_fixed"],
            "summary_line": guard_rep["summary_line"],
        }
        bp["palette"] = {
            "palette_id": chosen.get("palette_id"),
            "score": chosen.get("score"),
            "quality_score": chosen.get("quality_score", chosen.get("score")),
            "composite_score": chosen.get("composite_score"),
            "intent_score": chosen.get("intent_score"),
            "intent": str(intent or bp.get("intent") or ""),
            "clap_coverage": res.get("clap_coverage"),
            "clap_off": bool(res.get("clap_off")),
            "sample_ratio": chosen.get("sample_ratio"),
            "theme": chosen.get("theme"),
            "n_samples": n_samples,
            "n_tracks_with_available_samples": gate_res["n_tracks_with_available_samples"],
            "sample_coverage_ratio": gate_res["sample_coverage_ratio"],
            "fallback_gate": gate_res["gate"],
            "fallback_tracks": fallback_tracks,
            "total_coverage_ratio": gate_res.get("total_coverage_ratio"),
            "melodic_real_timbre_ratio": gate_res.get("melodic_real_timbre_ratio"),
            "native_gl_fallback_ratio": gate_res.get("native_gl_fallback_ratio"),
            "selection_trace": sel_trace,
            "timbre_coherence": chosen.get("timbre_coherence"),
            "project_samples_dir": proj_samples,
            "user_samples_locked": user_locked,
            "sound_guard": sg_compact,
            "musical_safety": ms_compact,
        }
        if gate_res.get("fallback_gate") == "FAIL" or (
            isinstance(chosen.get("timbre_coherence"), dict)
            and float((chosen.get("timbre_coherence") or {}).get("score") or 1.0) < 0.50
        ):
            sg_compact = dict(sg_compact)
            sg_compact["status"] = "FAIL" if gate_res.get("fallback_gate") == "FAIL" else "WARN"
            sg_compact["summary_line"] = str(sg_compact.get("summary_line") or "").replace(
                "sound_guard=OK", f"sound_guard={sg_compact['status']}"
            ) or f"sound_guard={sg_compact['status']}"
            bp["palette"]["sound_guard"] = sg_compact
        out.update({
            "resolved": True,
            "palette_id": chosen.get("palette_id"),
            "intent": str(intent or bp.get("intent") or ""),
            "clap_coverage": res.get("clap_coverage"),
            "clap_off": bool(res.get("clap_off")),
            "n_samples": n_samples,
            "n_tracks_with_available_samples": gate_res["n_tracks_with_available_samples"],
            "sample_coverage_ratio": gate_res["sample_coverage_ratio"],
            "fallback_gate": gate_res["gate"],
            "fallback_tracks": fallback_tracks,
            "theme": chosen.get("theme"),
            "n_excluded": n_excluded,
            "sound_guard": sg_compact,
            "musical_safety": ms_compact,
        })
    except Exception as exc:
        out["error"] = str(exc)[:200]
    return out


def compose_project(project_dir: str, strudel_code: str, palette_id: str = "auto",
                    intent: str = "", palette_strategy: str = "semantic",
                    auto_master: bool = True, auto_prepare: bool = False,
                    render_mode: str = "full",
                    remix_source_path: str | None = None, lyrics_spec: dict | None = None) -> dict[str, Any]:
    """Tour 2 atomique : écrit composition.strudel, évalue (Node headless), compile le pont
    (ScoreIR + garde-fous 0 token), puis enchaîne compile_song + master si auto_master.
    v4.1 : `auto_prepare=True` (Scénario A sans Samples/) résout localement (0 token) un blueprint
    valide ; `remix_source_path` (Scénario C) / `lyrics_spec` (Scénario D) sont consignés dans le blueprint.
    v4.3 : `intent` (ou `@meta intent="..."`) pilote la sélection sémantique de palette (D1) ;
    `render_mode="preview"` valide 100 % du symbolique mais ne rend qu'une sonde/preview (D7)."""
    proj = _resolve_project_dir(project_dir)
    os.makedirs(proj, exist_ok=True)
    strudel_path = os.path.join(proj, "composition.strudel")
    with open(strudel_path, "w", encoding="utf-8") as fh:
        fh.write(strudel_code if strudel_code.endswith("\n") else strudel_code + "\n")

    node = shutil.which("node")
    if not node or not os.path.isdir(os.path.join(SCRIPTS, "node_modules", "@strudel", "core")):
        return {"ok": False, "stage": "strudel_deps",
                "error": "node/@strudel manquants : `cd scripts && npm install` (voir scripts/package.json)"}

    report: dict[str, Any] = {}
    try:
        report = _run_bridge(proj)
    except RuntimeError as exc:
        msg = str(exc)
        if "echoue" in msg or "ERR L" in msg:
            tail = msg[-240:]
            return {"ok": False, "stage": "lint", "error": tail}
        return {"ok": False, "stage": "bridge", "error": msg[-300:]}
    report["palette_id"] = palette_id
    if _server_stale():
        report["stale_server"] = True  # code changé depuis le démarrage du serveur MCP (git pull)
    # v4.3 (D1) : intent déclaré dans l'en-tête @meta (repli déclaratif si l'agent concentre
    # tout dans le code Strudel) : `// @meta 136 C:minor trap_rap V=-0.5 intent="dark hypnotic ..."`
    resolved_intent = str(intent or "")
    if not resolved_intent:
        try:
            with open(os.path.join(proj, "composition.strudel.haps.json"), encoding="utf-8") as fh:
                resolved_intent = str((json.load(fh).get("meta") or {}).get("intent") or "")
        except Exception:
            resolved_intent = ""
    report["intent"] = resolved_intent
    bp = _ensure_blueprint(proj, report)
    # v4.1 : résolution de palette SYSTÉMATIQUE — branche les vrais samples de l'index
    # (samples.db + Samples/ projet) sur les pistes, quel que soit palette_id ("auto" = meilleure)
    report["palette"] = _resolve_palette(proj, bp, palette_id, intent=resolved_intent,
                                         palette_strategy=palette_strategy)
    if isinstance(report["palette"], dict):
        if report["palette"].get("sound_guard"):
            report["sound_guard"] = report["palette"]["sound_guard"]
        if report["palette"].get("musical_safety"):
            report["musical_safety"] = report["palette"]["musical_safety"]
    import jsonschema
    with open(os.path.join(ROOT, "schemas", "song_blueprint.schema.json"), encoding="utf-8") as fh:
        jsonschema.validate(bp, json.load(fh))
    with open(os.path.join(proj, "song_blueprint.json"), "w", encoding="utf-8") as fh:
        json.dump(bp, fh, ensure_ascii=False, indent=2)
    if auto_prepare:
        bp["auto_prepared"] = True
        report["auto_prepare"] = True
    if remix_source_path:
        bp["scenario"] = "C"
        bp["remix_source_path"] = remix_source_path
    if lyrics_spec:
        bp["scenario"] = "D"
        bp["lyrics_spec"] = lyrics_spec
    if bp.get("scenario") or bp.get("auto_prepared"):
        with open(os.path.join(proj, "song_blueprint.json"), "w", encoding="utf-8") as fh:
            json.dump(bp, fh, ensure_ascii=False, indent=2)

    # Boucle d'analyse hiérarchique ascendante (du plus petit au plus grand : Sons -> Accords -> Pistes -> Morceau)
    try:
        from bottom_up_analyzer import run_bottom_up_loop
        bu_pre = run_bottom_up_loop(proj, auto_fix=True, max_iterations=2, write_report=True)
        report["bottom_up"] = {
            "passed": bu_pre.get("passed"),
            "levels_passed": bu_pre.get("levels_passed"),
            "total_fixes": bu_pre.get("total_fixes"),
            "summary_line": bu_pre.get("summary_line"),
        }
    except Exception:
        pass

    master = None
    render_mode = str(render_mode or "full")
    report["render_mode"] = render_mode
    if render_mode == "preview" and report.get("ok"):
        # v4.3 (D7) : mode preview rapide — validation symbolique/timbrale 100 % à coût nul,
        # puis sonde composite 12 mesures (compile_song --probe) et montage 24 s
        # (preview_lib.build_preview_highlights) au lieu du rendu complet 2-3 min.
        report["preview"] = _run_preview(proj)
        if report["preview"].get("ok"):
            report["master"] = None
            report["handoff"] = write_handoff(proj, report)
            return report
    if auto_master and report.get("ok"):
        # Fast 8-bar probe mixage via math_mix_solver -> gain_staging_overrides.json avant build complet
        bp_full_path = os.path.join(proj, "song_blueprint.json")
        bp_meta: dict[str, Any] = {}
        if os.path.isfile(bp_full_path):
            try:
                with open(bp_full_path, encoding="utf-8") as fh:
                    bp_meta = json.load(fh) or {}
            except Exception:
                bp_meta = {}
        eff_prof = str(bp_meta.get("mix_profile") or bp_meta.get("genre") or "trap_rap")
        eff_ev = bp_meta.get("emotion_vector") or {}
        try:
            from math_mix_solver import solve_probe_and_write_overrides
            report["probe_mix"] = solve_probe_and_write_overrides(
                proj,
                mix_profile=eff_prof,
                bpm=float(bp_meta.get("bpm") or 120.0),
                valence=float(eff_ev.get("valence", 0.0)),
                energy=float(eff_ev.get("energy", 0.7)),
                depth=float(eff_ev.get("depth", 0.5)),
            )
        except Exception as exc_pm:
            report["probe_mix"] = {"ok": False, "error": str(exc_pm)[:180]}

        compile_song = os.path.join(SCRIPTS, "compile_song.py")
        proc = subprocess.run([sys.executable, compile_song, proj], capture_output=True, text=True, timeout=900)
        try:
            crep = json.loads(proc.stdout)
            report["compile_song"] = {
                "ok": crep.get("ok"),
                "stage": crep.get("stage"),
                "rc": proc.returncode,
            }
        except Exception:
            report["compile_song"] = {
                "ok": proc.returncode == 0,
                "rc": proc.returncode,
                "stderr_tail": (proc.stderr or proc.stdout or "")[-220:],
            }
        if shutil.which("gridline") and report["compile_song"].get("ok"):
            ra = os.path.join(SCRIPTS, "render_and_audit.py")
            sec_counts: dict[str, int] = {}
            sec_parts: list[str] = []
            for s in (report.get("sections") or []):
                if not isinstance(s, dict):
                    continue
                nm = str(s.get("name") or "Sec").strip() or "Sec"
                sec_counts[nm] = sec_counts.get(nm, 0) + 1
                label = f"{nm}{sec_counts[nm]}" if nm in ("verse", "chorus") else nm
                b0 = int(s.get("start_bar", 0)) + 1
                b1 = b0 + max(1, int(s.get("bars", 4))) - 1
                sec_parts.append(f"{label}:{b0}-{b1}")
            secs_spec = ",".join(sec_parts)
            ra_cmd = [
                sys.executable, ra, os.path.join(proj, "projet.gridline"),
                "-o", os.path.join(proj, "renders", "master.wav"),
                "--profile", eff_prof,
                "--mp3", "--auto-fix", "--max-passes", "2", "--no-neural",
            ]
            if os.path.isfile(bp_full_path):
                ra_cmd.extend(["--blueprint", bp_full_path])
            if secs_spec:
                ra_cmd.extend(["--sections", secs_spec])
            rproc = subprocess.run(ra_cmd, capture_output=True, text=True, timeout=1800)
            master_wav = os.path.join(proj, "renders", "master.wav")
            master = master_wav if (rproc.returncode == 0 and os.path.isfile(master_wav)) else None
            qg_passed: bool | None = None
            failed_checks: list[str] = []
            ah_path = os.path.join(proj, "renders", "autofix_history.json")
            if os.path.isfile(ah_path):
                try:
                    with open(ah_path, encoding="utf-8") as fh:
                        ah = json.load(fh) or {}
                    qg_passed = ah.get("final_passed")
                    last_p = (ah.get("passes") or [{}])[-1]
                    qg_obj = (last_p.get("quality_gate") or {})
                    checks = (qg_obj.get("checks") or {})
                    failed_checks = list(qg_obj.get("failures") or [k for k, v in checks.items() if isinstance(v, dict) and v.get("passed") is False])
                except Exception:
                    pass
            if qg_passed is None and rproc.stdout.strip():
                try:
                    ra_sum = json.loads(rproc.stdout)
                    qg = ra_sum.get("quality_gate") or {}
                    if "passed" in qg:
                        qg_passed = bool(qg["passed"])
                    failed_checks = list(qg.get("failures") or [k for k, v in (qg.get("checks") or {}).items() if isinstance(v, dict) and v.get("passed") is False])
                except Exception:
                    pass
            report["render"] = {
                "ok": rproc.returncode == 0,
                "rc": rproc.returncode,
                "wav_exists": os.path.isfile(master_wav),
                "quality_gate_passed": qg_passed,
                "failed_checks": failed_checks,
                "stderr_tail": (rproc.stderr or "")[-220:] if rproc.returncode != 0 else "",
            }
            if os.path.isfile(master_wav):
                try:
                    from bottom_up_analyzer import run_bottom_up_loop
                    bu_post = run_bottom_up_loop(proj, auto_fix=False, max_iterations=1, write_report=True)
                    report["bottom_up"] = {
                        "passed": bu_post.get("passed"),
                        "levels_passed": bu_post.get("levels_passed"),
                        "total_fixes": bu_post.get("total_fixes"),
                        "summary_line": bu_post.get("summary_line"),
                    }
                except Exception:
                    pass

    # F10 : si aucun rendu frais n'a eu lieu, purger les anciens renders/master.wav* périmés
    # pour éviter d'écouter un faux master d'une session ou source précédente.
    if master is None:
        renders_dir = os.path.join(proj, "renders")
        stale_candidates = [
            os.path.join(renders_dir, "master.wav"),
            os.path.join(renders_dir, "master.wav.origin.json"),
            os.path.join(renders_dir, "master.mp3"),
        ]
        stale_left = False
        for sp in stale_candidates:
            if os.path.isfile(sp):
                try:
                    os.remove(sp)
                except OSError:
                    stale_left = True
        if stale_left or os.path.isfile(os.path.join(renders_dir, "master.wav")):
            report["master_stale"] = True

    report["master"] = master
    report["handoff"] = write_handoff(proj, report)
    return report


def refine_project(project_dir: str, delta_json: dict | None = None, strudel_patch: dict | None = None,
                   semantic_patch: dict | None = None, export_mp3: bool = True) -> dict[str, Any]:
    """Tour 3b quasi gratuit : delta_json (mix), strudel_patch (2-4 lignes Strudel),
    ou v4.1 semantic_patch micro-tokens sur le ScoreIR ({"lead": {"oct": -1, "rests": "+15%"}},
    {"section": "chorus", "ops": {"energy": "+2dB"}}), puis revalidation sonore (F11) + handoff.txt."""
    proj = _resolve_project_dir(project_dir)
    report: dict[str, Any] = {"ok": True, "project_dir": proj}
    strudel_path = os.path.join(proj, "composition.strudel")
    notes_changed = False
    if strudel_patch:
        if not os.path.isfile(strudel_path):
            return {"ok": False, "stage": "no_strudel", "error": strudel_path}
        apply_strudel_patch(strudel_path, strudel_patch)
        report["patched"] = strudel_patch.get("replace_track")
        try:
            rep = _run_bridge(proj)
            report.update({k: rep.get(k) for k in ("ok", "n_tracks", "n_notes", "guards", "evaluate", "compile", "full_coverage", "sections", "seed")})
            notes_changed = True
        except RuntimeError as exc:
            return {"ok": False, "stage": "lint", "error": str(exc)[-240:]}
    if semantic_patch:
        import strudel_to_score_ir as bridge
        patch_result = bridge.apply_score_ir_patch(proj, semantic_patch)
        report["semantic_patch"] = patch_result
        if not patch_result.get("ok"):
            return report
        notes_changed = True

    # F11 : après tout patch modifiant les notes/registres, revalider le blueprint avec
    # enforce_blueprint_sample_fit (évite un S_max hors cap après `lead oct +1` par ex.)
    bp_path = os.path.join(proj, "song_blueprint.json")
    if notes_changed and os.path.isfile(bp_path):
        try:
            from blueprint_safety import summarize_musical_safety
            from sample_fit_guard import (
                enforce_blueprint_sample_fit,
                notes_by_track_from_score_ir,
                resolve_catalog_path,
            )
            with open(bp_path, encoding="utf-8") as fh:
                bp = json.load(fh)
            notes_by_track = notes_by_track_from_score_ir(proj)
            cat_path = _sound_source_path(proj, bp=bp)
            guard_rep = enforce_blueprint_sample_fit(
                bp,
                notes_by_track=notes_by_track,
                catalog_path=cat_path,
                slot_for=_SLOT_FOR,
                write_diag_dir=proj,
            )
            safety_rep = summarize_musical_safety(
                bp, catalog_path=cat_path, notes_by_track=notes_by_track or None, project_dir=proj
            )
            report["sound_guard"] = {
                "status": guard_rep["status"],
                "n_fixed": guard_rep["n_fixed"],
                "summary_line": guard_rep["summary_line"],
            }
            report["musical_safety"] = {
                "ok": safety_rep.get("ok"),
                "errors": safety_rep.get("errors", 0),
                "warnings": safety_rep.get("warnings", 0),
                "catalog": safety_rep.get("catalog"),
            }
            if guard_rep["n_fixed"] > 0:
                if isinstance(bp.get("palette"), dict):
                    bp["palette"]["sound_guard"] = report["sound_guard"]
                    bp["palette"]["musical_safety"] = report["musical_safety"]
                with open(bp_path, "w", encoding="utf-8") as fh:
                    json.dump(bp, fh, ensure_ascii=False, indent=2)
        except Exception as exc:
            report["sound_guard_error"] = str(exc)[:120]

    if delta_json:
        with open(os.path.join(proj, "refine_delta.json"), "w", encoding="utf-8") as fh:
            json.dump(delta_json, fh, ensure_ascii=False, indent=2)
        report["delta_json"] = "refine_delta.json (consommé comme user_overrides par math_mix_solver / autofix)"
        if export_mp3 and shutil.which("gridline"):
            ra = os.path.join(SCRIPTS, "render_and_audit.py")
            gp = os.path.join(proj, "projet.gridline")
            if os.path.isfile(gp):
                rproc = subprocess.run([sys.executable, ra, gp, "-o", os.path.join(proj, "renders", "master.wav"), "--mp3"],
                                       capture_output=True, text=True, timeout=1800)
                report["render"] = {"ok": rproc.returncode == 0}
                report["master"] = os.path.join(proj, "renders", "master.wav") if rproc.returncode == 0 else None
    report["handoff"] = write_handoff(proj, report)
    return report


def _summarize(report: dict[str, Any], limit: int = 400) -> str:
    if not report.get("ok"):
        return f"ERR {report.get('stage', '?')}: {str(report.get('error', ''))[:200]}"
    parts = [
        f"OK tracks={report.get('n_tracks', '?')} notes={report.get('n_notes', '?')}",
        f"seed={report.get('seed', '?')}",
        f"guards={json.dumps(report.get('guards', {}), separators=(',', ':'))[:100]}",
        f"eval={ (report.get('evaluate') or {}).get('passed') } fc={(report.get('full_coverage') or {}).get('passed')}",
    ]
    pf = report.get("preflight") or {}
    if pf.get("checks"):
        parts.append(f"gate={'PASS' if pf.get('passed') else 'FAIL'} gf={pf['checks'].get('gap_fill', {}).get('value')} sw={pf['checks'].get('stepwise_ratio', {}).get('value')} rest={pf['checks'].get('rest_ratio', {}).get('value')}")
    ms = report.get("musical_safety") or (report.get("palette") or {}).get("musical_safety")
    if isinstance(ms, dict) and "errors" in ms:
        parts.append(f"safety={ms.get('errors', 0)}err/{ms.get('warnings', 0)}warn")
    sg = report.get("sound_guard") or (report.get("palette") or {}).get("sound_guard")
    if isinstance(sg, dict) and sg.get("status"):
        parts.append(f"guard={sg['status']}" + (f"({sg.get('n_fixed', 0)})" if sg.get("n_fixed") else ""))
    if report.get("master"):
        parts.append("master=renders/master.wav")
    elif report.get("master_stale"):
        parts.append("master=STALE")
    if report.get("patched"):
        parts.append(f"patched=${report['patched']}")
    if report.get("delta_json"):
        parts.append("delta=refine_delta.json")
    if report.get("semantic_patch"):
        parts.append("semantic=" + ",".join(report["semantic_patch"].get("applied", []))[:80])
    parts.append(_palette_line(report))
    if report.get("stale_server"):
        parts.append("!! RESTART session agent (prod_server.py modifié depuis le démarrage du serveur MCP)")
    parts.append("handoff=handoff.txt")
    return " | ".join(parts)[:limit]


def _worker_python() -> str:
    venv_py = os.path.join(ROOT, ".venv", "bin", "python")
    if os.path.isfile(venv_py):
        return venv_py
    return sys.executable or "python3"


def _run_worker(action: str, payload: dict[str, Any], timeout_s: float = 3600.0) -> dict[str, Any] | None:
    """v4.3 (chantier D6 — hot-execution MCP) : exécute l'action dans un worker subprocess
    éphémère (`prod_worker.py`) qui importe le code EXACTEMENT présent sur disque à chaque
    appel → plus de `RESTART session agent` après un `git pull` / `install.sh` (sauf si la
    signature des 3 outils change). Retourne le dict JSON de stdout, ou None si le worker
    échoue (l'appelant retombe en in-process). Désactivable : AI_STUDIO_WORKER=0."""
    if os.environ.get("AI_STUDIO_WORKER", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prod_worker.py")
    if not os.path.isfile(worker):
        return None
    try:
        proc = subprocess.run([_worker_python(), worker],
                              input=json.dumps({"action": action, "payload": payload}, default=str),
                              capture_output=True, text=True, timeout=timeout_s)
        lines = [ln for ln in (proc.stdout or "").strip().splitlines() if ln.strip()]
        if not lines:
            return None
        res = json.loads(lines[-1])
        if isinstance(res, dict) and "ok" in res:
            return res
    except Exception:
        return None
    return None


def prepare_project(project_dir: str, intent: str = "", refs: list[str] | None = None,
                    remix: str | None = None, lyrics: dict | None = None) -> str:
    """Logique métier in-process de `studio_prepare` (aussi appelée par le worker D6)."""
    from audio_analyzer_server import studio_prepare_session
    proj = _resolve_project_dir(project_dir)
    raw = studio_prepare_session(proj, intent, reference_paths=refs,
                                 remix_source_path=remix, lyrics_spec=lyrics)
    try:
        prep = json.loads(raw)
    except Exception:
        return raw[:PREPARE_LIMIT]
    return format_prepare_compact(prep)


@_tool()
def studio_prepare(project_dir: str, intent: str = "", refs: list[str] | None = None,
                   remix: str | None = None, lyrics: dict | None = None) -> str:
    """Tour 1 : contexte + 3 palettes (format tabulaire <=450 cars)."""
    w = _run_worker("prepare", {"project_dir": project_dir, "intent": intent, "refs": refs,
                                "remix": remix, "lyrics": lyrics}, timeout_s=300.0)
    if w is not None and w.get("ok"):
        return str(w.get("result") or "")[:PREPARE_LIMIT]
    return prepare_project(project_dir, intent=intent, refs=refs, remix=remix, lyrics=lyrics)


@_tool()
def studio_compose(project_dir: str, strudel_code: str, palette_id: str = "auto",
                   intent: str = "", palette_strategy: str = "semantic",
                   auto_master: bool = True, auto_prepare: bool = False,
                   render_mode: str = "full",
                   remix_source_path: str | None = None, lyrics_spec: dict | None = None) -> str:
    """Tour 2 atomique : strudel -> ScoreIR + garde-fous 0 token -> blueprint valide (auto_prepare,
    0 token, Scénario A) -> master. `intent=` (ou @meta intent="...") = sélection sémantique de
    palette ; `render_mode="preview"` = validation complète + sonde 12 mesures sans rendu full.
    Scénarios C/D : remix_source_path / lyrics_spec consignés dans le blueprint. Retour <=400 cars."""
    w = _run_worker("compose", {"project_dir": project_dir, "strudel_code": strudel_code,
                                "palette_id": palette_id, "intent": intent,
                                "palette_strategy": palette_strategy, "auto_master": auto_master,
                                "auto_prepare": auto_prepare, "render_mode": render_mode,
                                "remix_source_path": remix_source_path, "lyrics_spec": lyrics_spec},
                    timeout_s=3600.0)
    if w is not None and w.get("ok"):
        return str(w.get("result") or "")[:400]
    report = compose_project(project_dir, strudel_code, palette_id=palette_id, intent=intent,
                             palette_strategy=palette_strategy, auto_master=auto_master,
                             auto_prepare=auto_prepare, render_mode=render_mode,
                             remix_source_path=remix_source_path, lyrics_spec=lyrics_spec)
    return _summarize(report)


@_tool()
def studio_refine(project_dir: str, delta_json: dict | None = None, strudel_patch: dict | None = None,
                  semantic_patch: dict | None = None, export_mp3: bool = True) -> str:
    """Tour 3b : delta_json (mix), strudel_patch {replace_track, code}, ou semantic_patch
    {"lead": {"oct": -1, "rests": "+15%"}} / {"section": "chorus", "ops": {"energy": "+2dB"}} (20-40 tokens).
    Retour compact <=400 cars + handoff.txt."""
    w = _run_worker("refine", {"project_dir": project_dir, "delta_json": delta_json,
                               "strudel_patch": strudel_patch, "semantic_patch": semantic_patch,
                               "export_mp3": export_mp3}, timeout_s=3600.0)
    if w is not None and w.get("ok"):
        return str(w.get("result") or "")[:400]
    report = refine_project(project_dir, delta_json=delta_json, strudel_patch=strudel_patch,
                            semantic_patch=semantic_patch, export_mp3=export_mp3)
    return _summarize(report)


if __name__ == "__main__":
    if mcp is None:
        raise SystemExit("SDK mcp indisponible : installer requirements.txt")
    mcp.run(transport="stdio")
