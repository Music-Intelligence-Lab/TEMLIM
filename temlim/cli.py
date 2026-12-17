"""TEMLIM command line (run from the repository root).

  python -m temlim app                         performer app
  python -m temlim demo --mode perform --midi winmm      live dashboard (both hands, tokens, chords, rest lanes)
  python -m temlim take --mode perform         a take from the terminal (gloves)
  python -m temlim take --mode teach --replay <take> --speed 1 --midi winmm
  python -m temlim train --kept --name my_model
  python -m temlim library list | models | keep <take> | discard <take> | restore <take>
  python -m temlim ble-test --seconds 60       LIVE3 link check (both gloves)
  python -m temlim latency analyze --wav tap.wav --label accent
Recording protocol (docs/recording_protocol.md):
  ... freeze                      is the method the frozen one?
  ... plan --words A=8 B=7 C=10   scripts and the command list for the whole recording session
  ... take --mode perform --model trained --script Perform_1 --midi winmm
  ... check <take>                acceptance check of a take
  ... annotate <take>             ground truth from the script and the rests of the take
  ... results                     all tables and figures (experiments/run_results.py)
Modes: record | teach | perform | adapt  (see temlim/session.py). MIDI: dry-run (default), winmm (Windows, loopMIDI)
or coremidi (macOS, virtual source TEMLIM).
"""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def resolve_model(lib, name):
    if name is None:
        cands = [m for m in lib.models() if m["name"] == "factory"] or lib.models()
        return cands[0]["path"] if cands else None
    p = Path(name)
    if p.exists():
        return p
    q = lib.root / "models" / f"{name}.npz"
    if q.exists():
        return q
    raise FileNotFoundError(f"model '{name}' not found (library: {[m['name'] for m in lib.models()]})")


def resolve_take(lib, name):
    p = Path(name)
    if p.is_dir():
        return p
    for where in ("takes", "inbox", "trash"):
        q = lib.root / where / name
        if q.is_dir():
            return q
    hits = [f for where in ("takes", "inbox") for f in (lib.root / where).iterdir() if f.is_dir() and name in f.name]
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"take '{name}' not found" + (f" (ambiguous: {[h.name for h in hits]})" if hits else ""))


def resolve_script(name):
    from temlim.paths import EVALUATION_ROOT
    p = Path(name)
    if not p.exists():
        p = EVALUATION_ROOT / "scripts" / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"script '{name}' not found (run: python -m temlim plan, or give a .json path)")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_take(a):
    from temlim import freeze
    from temlim.library import Library
    from temlim.session import MODES, Session
    lib = Library()
    model = resolve_model(lib, a.model) if MODES[a.mode]["letters"] and not a.fresh_encoder else None
    src = "gloves" if a.replay is None else "replay"
    script = resolve_script(a.script) if a.script else None
    label = a.label or (script["take"] if script else "")
    s = Session(a.mode, model, source=src, replay=a.replay, midi=a.midi, speed=a.speed, label=label, library=lib,
                teach_from_scratch=a.fresh_encoder, bootstrap_strokes=a.bootstrap_strokes or freeze.BOOTSTRAP_STROKES,
                calibrate_gyro=(src == "gloves" and not a.no_gyro_calibration))
    print(f"[take] mode {a.mode} ({MODES[a.mode]['title']}), model {model}, source {src}, MIDI {s.midi_mode}")
    print(f"[take] {MODES[a.mode]['help']}")
    if not s.freeze.get("as_frozen"):
        print(f"[take] WARNING: method {s.freeze.get('id')} is not the frozen method {s.freeze.get('frozen_id')} (python -m temlim freeze)")
    if script is not None:
        from temlim.eval.protocol import cue_sheet
        (s.folder / "script.json").write_text(json.dumps(script, indent=1), encoding="utf-8")
        print("\n" + cue_sheet(script) + "\n")
    s.start()
    if src == "gloves" and s.link is not None and s.link.calibrate:
        print("[take] gyro calibration: put both gloves on the table and keep them STILL (about 5 s) ...", flush=True)
        t_cal = time.time()
        state, text = s.link.calibration_state()
        while state == "pending" and time.time() - t_cal < 90 and s.error is None:
            time.sleep(0.2)
            state, text = s.link.calibration_state()
        if state != "ok":
            print(f"[take] gyro calibration {'FAILED: ' + text if state == 'failed' else 'timed out'}; take aborted, no data")
            try:
                s.stop()
            except Exception:
                pass
            raise SystemExit(1)
        print(f"[take] gyro calibration ok: {text}")
        lib.write_meta(s.folder, gyro_calibration=[h.stats["calibration"] for h in s.link.hands])
    if src == "gloves":
        print("[take] hold both hands still for 3 s (rest pose), then perform. Press Enter to stop.")
        stopper = threading.Thread(target=lambda: input(), daemon=True)
        stopper.start()
        t0 = time.time()
        was_down = False
        while stopper.is_alive() and s.error is None and (a.seconds is None or time.time() - t0 < a.seconds):
            time.sleep(1.0)
            st = s.status()
            down = any(not (l['connected'] and not l['stale']) for l in (st['link'] or []))
            if not a.status and not (down and not was_down):
                was_down = down
                continue                  # keep the cue sheet on screen: print only link drops unless --status
            was_down = down
            links = " | ".join(f"{l['name']} {'OK' if l['connected'] and not l['stale'] else 'RECONNECTING'} "
                               f"lat p50 {l['latency_ms_p50'] or 0:.0f} ms gaps {l['gaps']}" for l in (st['link'] or []))
            print(f"  {st['phase'][:28]:28s} strokes {st['strokes']:4d} letters {st['k']:2d} chord {st['chord']:6s} "
                  f"key {st['key']:9s} {links}", flush=True)
        folder, summ = s.stop()
    else:
        if a.speed > 0:
            print(f"[take] replaying {a.replay} at {a.speed}x (Ctrl+C to stop)")
        try:
            folder, summ = s.wait()
        except KeyboardInterrupt:
            folder, summ = s.stop()
    voc = summ.get("letters") or {}
    cm = (summ.get("compute_ms") or {}).get("stroke") or {}
    print(f"[take] {summ['duration_s']:.0f} s, {summ['strokes']} strokes, letters {voc.get('k', 0)} (born {voc.get('births', 0)}, "
          f"expired {voc.get('expiries', 0)}), chords {summ['chords']}, key changes {summ['modulations']}, "
          f"stroke compute p50 {cm.get('p50', 0):.1f} ms p99 {cm.get('p99', 0):.1f} ms, MIDI {summ['midi']['counts']}")
    if summ.get('error'):
        raise RuntimeError(f"{summ['error']}; partial take preserved in {folder}")
    from temlim.eval.qc import print_check
    print_check(folder)
    decision = a.decide
    if decision is None:
        decision = input("Keep this take in the library? [y]es / [n]o (moves it to trash): ").strip().lower()[:1]
    if decision in ("y", "k"):
        dest = lib.keep(folder, rating=a.rating, notes=a.notes, use_for_training=not a.no_train)
        print(f"[take] kept: {dest}")
        if a.mode in ("teach", "adapt") and a.save_model:
            print(f"[take] vocabulary saved as model: {s.save_vocabulary_as_model(a.save_model)}")
        if script is not None:
            _annotate(dest, a)
    else:
        print(f"[take] discarded to {lib.discard(folder)} (restore with: python -m temlim library restore <name>)")


def _annotate(folder, a):
    from temlim.eval.protocol import AnnotationMismatch, annotate
    from temlim.eval.qc import print_check
    try:
        st = annotate(folder, min_hold=getattr(a, "min_hold", None) or 1.0, skip_first=getattr(a, "skip_first", 0) or 0,
                      skip_last=getattr(a, "skip_last", 0) or 0, merged=getattr(a, "merged", None) or (),
                      drop=getattr(a, "drop", None) or (),
                      join=[tuple(int(x) for x in r.split("-")) for r in (getattr(a, "join", None) or ())])
        print(f"[annotate] {Path(folder).name}: {sum(len(s['occurrences']) for s in st['sections'])} occurrences in "
              f"{len(st['sections'])} sections -> structure.json")
        print_check(folder)
        return True
    except AnnotationMismatch as exc:
        print(f"[annotate] NOT annotated.\n{exc}")
        return False


def cmd_annotate(a):
    from temlim.library import Library
    lib = Library()
    ok = _annotate(resolve_take(lib, a.name), a)
    if not ok:
        raise SystemExit(1)


def cmd_check(a):
    from temlim.eval.qc import print_check
    from temlim.library import Library
    lib = Library()
    names = a.names or [t["name"] for t in lib.takes()]
    for n in names:
        print_check(resolve_take(lib, n))


def cmd_plan(a):
    """Scripts (JSON + cue sheet) and the ordered command list for one recording session."""
    from temlim import freeze
    from temlim.eval.protocol import cue_sheet, make_script
    from temlim.paths import EVALUATION_ROOT
    words = {}
    for w in a.words:
        k, v = w.split("=")
        words[k] = float(v)
    out = EVALUATION_ROOT / "scripts"
    out.mkdir(parents=True, exist_ok=True)
    cycles = int(round(-(-freeze.BOOTSTRAP_STROKES * 1.15 // sum(words.values()))))     # bootstrap + 15 % margin
    plan = [("Record", "record", {}, "--mode record"),
            ("Perform", "perform", {}, f"--mode perform --model {a.model} --midi winmm"),
            ("PerformLearn", "adapt", {}, f"--mode adapt --model {a.model} --midi winmm"),
            ("TeachSaved", "teach (saved space)", {}, f"--mode teach --model {a.model} --midi winmm"),
            ("TeachFresh", "teach (fresh space)", dict(bootstrap_cycles=cycles, block_reps=0), "--mode teach --fresh-encoder --midi winmm")]
    tt = "python -m temlim"
    lines = [f"# Recording session plan (words {dict(words)}, seed {a.seed}, {a.takes} takes per mode)", "",
             "Every glove take starts with the firmware gyro calibration (automatic, no flag): put both gloves still on the table when "
             "`gyro calibration` prints, and wait for `gyro calibration ok`. A failed calibration aborts the take (no data): repeat the "
             "command. `--no-gyro-calibration` would skip it; do not use it in the session.", ""]
    k = 0
    for letter, name, kw, args in plan:
        lines.append(f"## {name}")
        for i in range(1, a.takes + 1):
            take = f"{letter}_{i}"
            args_ = dict(block_reps=a.block_reps, mixed_spaced=a.mixed_spaced, mixed_continuous=a.mixed_continuous, mode=name)
            args_.update(kw)
            sc = make_script(take, words, a.seed + k, **args_)
            k += 1
            if (out / f"{take}.json").exists() and not a.overwrite:
                raise FileExistsError(f"{out / (take + '.json')} exists; scripts are written before the takes and are not "
                                      f"regenerated (use --overwrite only if no take was recorded with them)")
            (out / f"{take}.json").write_text(json.dumps(sc, indent=1), encoding="utf-8")
            (out / f"{take}.txt").write_text(cue_sheet(sc), encoding="utf-8")
            lines.append(f"{tt} take {args} --script {take}")
        if letter == "Record":
            lines += ["", "## train the model on the record takes (label-free)",
                      f"{tt} train --labels " + " ".join(f"Record_{i}" for i in range(1, a.takes + 1)) + f" --name {a.model}"]
        lines.append("")
    lines += ["## results", f"{tt} results", ""]
    (out / "PLAN.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"[plan] scripts and cue sheets in {out}")


def cmd_freeze(a):
    from temlim import freeze
    if a.write:
        fp = freeze.write(a.note or "")
        print(f"[freeze] written {freeze.MANIFEST}: method {fp['id']}")
        return
    cur, ref, diff = freeze.check()
    print(f"[freeze] current method {cur}; frozen method {ref}")
    if diff:
        print("  NOT the frozen method:\n  " + "\n  ".join(diff))
        raise SystemExit(1)
    print("  the method is as frozen")


def cmd_results(a, rest):
    sys.path.insert(0, str(HERE.parent / "experiments"))
    import run_results
    sys.argv = ["run_results.py"] + rest
    run_results.main()


def cmd_train(a):
    from temlim.library import Library
    from temlim.session import train_model
    lib = Library()
    takes = [Path(t) if Path(t).exists() else lib.root / "takes" / t for t in (a.takes or [])]
    if a.labels:
        found = {t["meta"].get("label"): t["folder"] for t in reversed(lib.takes())}
        missing = [l for l in a.labels if l not in found]
        if missing:
            raise FileNotFoundError(f"no kept take with label {missing} (kept labels: {sorted(k for k in found if k)})")
        takes += [found[l] for l in a.labels]
    if a.kept:
        takes += [t["folder"] for t in lib.takes() if t["meta"].get("use_for_training", True)]
    print("[train] takes: " + ", ".join(Path(t).name for t in takes))
    path = train_model(lib, takes, a.sessions, a.name, base_model=resolve_model(lib, a.base_model) if a.base_model else None,
                       seed=a.seed)
    print(f"[train] saved {path}")


def cmd_library(a):
    from temlim.library import Library
    lib = Library()
    if a.action == "list":
        for t in lib.takes(a.where):
            m = t["meta"]
            print(f"{t['name']:52s} strokes {t['strokes'] or 0:5d} {t['duration'] or 0:7.1f} s rating {m.get('rating')} "
                  f"{'train' if m.get('use_for_training') else '     '} "
                  f"{'truth' if (t['folder'] / 'structure.json').exists() else '     '} {m.get('notes', '')}")
    elif a.action == "models":
        for m in lib.models():
            print(f"{m['name']:30s} K {m['meta'].get('k')} dims {m['meta'].get('dims')} strokes {m['meta'].get('train_strokes')} "
                  f"method {(m['meta'].get('freeze') or {}).get('id')} {m['meta'].get('created', '')}")
    elif a.action == "keep":
        print(lib.keep(lib.root / "inbox" / a.name, rating=a.rating))
    elif a.action == "discard":
        print(lib.discard(lib.root / ("inbox" if (lib.root / "inbox" / a.name).exists() else "takes") / a.name))
    elif a.action == "restore":
        print(lib.restore(a.name))


def cmd_ble_test(a):
    from temlim.library import Library
    from temlim.live.ble import GloveLink
    from temlim.paths import EVALUATION_ROOT
    lib = Library()
    n = {0: 0, 1: 0}
    link = GloveLink(lambda h, t, x, host, late: n.__setitem__(h, n[h] + 1), rate_hz=a.rate, batch=a.batch,
                     max_lag_ms=a.max_lag, cache_path=lib.ble_cache)
    link.start()
    t0 = time.time()
    try:
        while time.time() - t0 < a.seconds:
            time.sleep(2)
            for l in link.status():
                st = l["status"] or {}
                print(f"{l['name']}: {'connected' if l['connected'] else 'DOWN':9s} samples {l['samples']:6d} "
                      f"gaps {l['gaps']} ({l['gap_samples']} samples) resent {l['resent']} reconnects {l['reconnects']} "
                      f"latency p50 {l['latency_ms_p50'] or 0:.1f} p95 {l['latency_ms_p95'] or 0:.1f} ms | fw: battery "
                      f"{st.get('battery')}% queue {st.get('queue_high')} dropped {st.get('dropped')} retries "
                      f"{st.get('retries')} conn {st.get('conn_interval_us')} us mtu {st.get('mtu')}", flush=True)
    finally:
        link.stop()
    out = EVALUATION_ROOT / "ble_tests"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"ble_test_{time.strftime('%Y%m%d-%H%M%S')}{'_' + a.label if a.label else ''}.json"
    f.write_text(json.dumps(link.status(), indent=1, default=str))
    print(f"[ble-test] saved {f}")
    if any(count == 0 for count in n.values()):
        raise RuntimeError(f'BLE test failed: no usable samples from both gloves; counts={n}; see {f}')


def cmd_latency(a):
    from temlim.live.latency import analyze_wav
    from temlim.paths import EVALUATION_ROOT
    r = analyze_wav(a.wav, a.min_gap)
    r.update(label=a.label, wav=str(a.wav), min_gap=a.min_gap)
    print(json.dumps({k: v for k, v in r.items() if k != "all_ms"}, indent=1))
    if not a.no_save:
        out = EVALUATION_ROOT / "latency"
        out.mkdir(parents=True, exist_ok=True)
        f = out / f"{Path(a.wav).stem}{'_' + a.label if a.label else ''}.json"
        f.write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(f"[latency] saved {f} (read by: python -m temlim results)")


def cmd_app(a):
    from temlim.ui.app import main as ui_main
    ui_main()


def cmd_demo(a):
    from temlim.library import Library
    from temlim.session import MODES
    lib = Library()
    a.model_path = resolve_model(lib, a.model) if MODES[a.mode]["letters"] and not a.fresh_encoder else None
    if a.replay is not None and not Path(a.replay).is_dir():
        try:
            a.replay = str(resolve_take(lib, a.replay))
        except FileNotFoundError:
            pass                                   # a development recording name (data/recordings), e.g. P01
    if a.replay is not None and a.speed <= 0:
        raise SystemExit("demo: --speed must be > 0 (the dashboard shows the take as it is played)")
    from temlim.ui.demo import main as demo_main
    raise SystemExit(demo_main(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("app").set_defaults(fn=cmd_app)
    dm = sub.add_parser("demo", help="live dashboard: both hands, segmentation, tokens, chords, rest and control lanes")
    dm.add_argument("--mode", choices=["record", "teach", "perform", "adapt"], default="perform")
    dm.add_argument("--model", default="trained", help="library model name or .npz path")
    dm.add_argument("--fresh-encoder", action="store_true", help="teach: fit the movement space from the initial strokes")
    dm.add_argument("--replay", default=None, help="take folder / take name / development recording instead of the gloves")
    dm.add_argument("--speed", type=float, default=1.0, help="replay speed (1 = real time)")
    dm.add_argument("--loop", action="store_true", help="replay: start the take again when it ends")
    dm.add_argument("--midi", choices=["dry-run", "winmm", "coremidi"], default="dry-run",
                    help="winmm: Windows (loopMIDI); coremidi: macOS (virtual source TEMLIM)")
    dm.add_argument("--label", default="demo")
    dm.add_argument("--window", type=float, default=12.0, help="visible time window (s)")
    dm.add_argument("--fps", type=float, default=30.0)
    dm.add_argument("--light", action="store_true", help="light theme (default dark)")
    dm.add_argument("--fullscreen", action="store_true")
    dm.add_argument("--no-gyro-calibration", action="store_true", help="gloves: skip the firmware gyro calibration")
    dm.add_argument("--discard", action="store_true", help="move each finished take to the trash (default: library inbox)")
    dm.add_argument("--seconds", type=float, default=None, help="close after this many seconds (testing)")
    dm.add_argument("--screenshot", default=None, help="save a screenshot of the window before closing (testing)")
    dm.set_defaults(fn=cmd_demo)
    t = sub.add_parser("take")
    t.add_argument("--mode", choices=["record", "teach", "perform", "adapt"], required=True)
    t.add_argument("--model", default=None, help="library model name or .npz path (default: 'factory', else the first model)")
    t.add_argument('--fresh-encoder', action='store_true', help='teach: fit the movement space from the initial strokes')
    t.add_argument('--bootstrap-strokes', type=int, default=None, help='fresh encoder: initial training strokes (default 96)')
    t.add_argument("--replay", default=None, help="development recording (e.g. P01) or take folder instead of the gloves")
    t.add_argument("--speed", type=float, default=1.0, help="replay speed (1 = real time, 0 = as fast as possible)")
    t.add_argument("--midi", choices=["dry-run", "winmm", "coremidi"], default="dry-run",
                    help="winmm: Windows (loopMIDI); coremidi: macOS (virtual source TEMLIM)")
    t.add_argument("--script", default=None, help="script name from 'plan' (e.g. Perform_1) or a script .json: shown before "
                                                  "the take, stored with it, and used for the ground truth when the take is kept")
    t.add_argument("--label", default="")
    t.add_argument("--no-gyro-calibration", action="store_true",
                   help="skip the firmware gyro calibration (RECALIBRATE_GYRO) that otherwise runs before every glove take")
    t.add_argument("--status", action="store_true", help="print the live status line every second (default: only link drops)")
    t.add_argument("--seconds", type=float, default=None)
    t.add_argument("--decide", choices=["y", "n"], default=None, help="keep (y) or discard (n) without asking")
    t.add_argument("--rating", type=int, default=None)
    t.add_argument("--notes", default="")
    t.add_argument("--no-train", action="store_true", help="keep the take but do not mark it as training material")
    t.add_argument("--save-model", default=None, help="teach/adapt: save the take's vocabulary as this model")
    t.set_defaults(fn=cmd_take)
    an = sub.add_parser("annotate", help="ground truth of a scripted take from its rests")
    an.add_argument("name")
    an.add_argument("--min-hold", type=float, default=1.0, help="shortest rest between occurrences (s)")
    an.add_argument("--skip-first", type=int, default=0, help="active segments before the script starts")
    an.add_argument("--skip-last", type=int, default=0, help="active segments after the script ends")
    an.add_argument("--merged", type=int, nargs="*", default=[],
                    help="segments (index after --skip-first) holding two occurrences performed without a rest")
    an.add_argument("--drop", type=int, nargs="*", default=[],
                    help="segments (index after --skip-first) that belong to no occurrence, e.g. a twitch between two words")
    an.add_argument("--join", nargs="*", default=[], metavar="FIRST-LAST",
                    help="consecutive segments (same index as --drop) that form one continuous section, e.g. 1-3")
    an.set_defaults(fn=cmd_annotate)
    ck = sub.add_parser("check", help="acceptance check of takes (default: all kept takes)")
    ck.add_argument("names", nargs="*")
    ck.set_defaults(fn=cmd_check)
    pl = sub.add_parser("plan", help="scripts and commands for a recording session")
    pl.add_argument("--words", nargs="+", default=["A=8", "B=7", "C=10"], help="word=declared sub-movements")
    pl.add_argument("--seed", type=int, default=20261117)
    pl.add_argument("--takes", type=int, default=3, help="takes per mode")
    pl.add_argument("--model", default="trained", help="name of the model trained on the record takes")
    pl.add_argument("--block-reps", type=int, default=3)
    pl.add_argument("--mixed-spaced", type=int, default=12)
    pl.add_argument("--mixed-continuous", type=int, default=12)
    pl.add_argument("--overwrite", action="store_true")
    pl.set_defaults(fn=cmd_plan)
    fz = sub.add_parser("freeze", help="check the method against FREEZE.json")
    fz.add_argument("--write", action="store_true", help="write FREEZE.json (once)")
    fz.add_argument("--note", default="")
    fz.set_defaults(fn=cmd_freeze)
    sub.add_parser("results", help="tables and figures (arguments are passed to experiments/run_results.py)", add_help=False)
    tr = sub.add_parser("train")
    tr.add_argument("--takes", nargs="*")
    tr.add_argument("--labels", nargs="*", help="kept takes by label, e.g. Record_1 Record_2 Record_3 (the script name is the label)")
    tr.add_argument("--kept", action="store_true", help="all kept takes marked for training")
    tr.add_argument("--sessions", nargs="*", help="development recordings, e.g. F02 F03 P01 P02 F01b T01 T02 T03")
    tr.add_argument("--name", required=True)
    tr.add_argument("--seed", type=int, default=0, help="random state of the prior-covariance estimate")
    tr.add_argument('--base-model', help='keep this model encoder fixed; learn a new vocabulary from selected takes')
    tr.set_defaults(fn=cmd_train)
    lb = sub.add_parser("library")
    lb.add_argument("action", choices=["list", "models", "keep", "discard", "restore"])
    lb.add_argument("name", nargs="?")
    lb.add_argument("--where", default="takes", choices=["takes", "inbox", "trash"])
    lb.add_argument("--rating", type=int, default=None)
    lb.set_defaults(fn=cmd_library)
    b = sub.add_parser("ble-test")
    b.add_argument("--seconds", type=float, default=60)
    b.add_argument("--rate", type=int, default=100)
    b.add_argument("--batch", type=int, default=1)
    b.add_argument("--max-lag", type=int, default=300)
    b.add_argument("--label", default="")
    b.set_defaults(fn=cmd_ble_test)
    lt = sub.add_parser("latency")
    lt.add_argument("action", choices=["analyze"])
    lt.add_argument("--wav", required=True)
    lt.add_argument("--min-gap", type=float, default=0.25)
    lt.add_argument("--label", default="", help="e.g. accent (stored with the result)")
    lt.add_argument("--no-save", action="store_true")
    lt.set_defaults(fn=cmd_latency)
    if len(sys.argv) > 1 and sys.argv[1] == "results":
        return cmd_results(None, sys.argv[2:])
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
