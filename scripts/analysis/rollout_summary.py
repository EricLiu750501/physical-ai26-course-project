"""Short diagnosis of a rollout: success, how each failed block went wrong, and where (layout, lighting, wording).

Reads the per-episode log ``outputs/rollout/<stamp>.jsonl`` written by ``scripts/rollout.py`` and, when the
rollout ran with ``--trace``, its per-step files ``<stamp>.trace/``. Prints a summary of about 30 lines and
saves it as ``<stamp>.summary.txt``; the verdict of every episode goes to ``<stamp>.diagnosis.jsonl``.

Read the summary, not the raw trace. Open single episodes (``--episode N``, about 6 lines) only when the
summary shows something unexplained: an ``unclassified`` count, or a cell or a lighting bin that fails for
no visible reason. Needs only numpy; runs in either venv.

    python scripts/analysis/rollout_summary.py outputs/rollout/<stamp>.jsonl
    python scripts/analysis/rollout_summary.py outputs/rollout/<new>.jsonl --prev outputs/rollout/<old>.jsonl
    python scripts/analysis/rollout_summary.py outputs/rollout/<stamp>.jsonl --episode 17

Block verdicts (need the trace; a succeeded episode has every block ``ok``):

    ok              in the box at the end of the episode
    knocked_out     was in the box at some point, not at the end
    dropped         lifted, then came down away from the box (slipped while carrying)
    missed_box      lifted, then came down (or is left resting high) next to the box, within NEAR_BOX of
                    its rim, but not in it
    held_at_end     still lifted, in the hand, when the episode ended (too slow)
    pushed          never lifted, but moved more than PUSH_XY sideways (knocked by the hand)
    grasp_failed    the hand came down to it (within APPROACH_XY, APPROACH_DZ) but it was never lifted
    not_approached  the hand never came down to it
    unclassified    none of the above: look at this episode

The ``store.py compare`` report says the same per spec cell against the dataset's coverage; this script adds
the failure stage and the lighting / wording splits, and does not need the store.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LIFT_DZ = 0.05  # m above the start height: lifted (same threshold as sm_check.py)
DOWN_DZ = 0.02  # m: back down after a lift
APPROACH_XY = 0.05  # m, hand to block, horizontal ...
APPROACH_DZ = 0.15  # ... with the hand at most this high above the block root (the state machine grasps at +0.02..0.11,
#                     hovers at +0.30 and carries at +0.40, so passing over a block on the way does not count)
PUSH_XY = 0.03  # m of sideways motion without a lift: pushed
SETTLE_S = 0.5  # s: blocks spawn above the table and drop at reset; heights are measured from where they settle
NEAR_BOX = 0.06  # m outside the box's success footprint: still "next to the box"
VERDICTS = ["ok", "knocked_out", "dropped", "missed_box", "held_at_end", "pushed", "grasp_failed",
            "not_approached", "unclassified"]
SHORT = {"blue_block": "blue", "green_block": "green", "red_block": "red"}


def short(name: str) -> str:
    return SHORT.get(name, name)


def read_log(path: Path) -> tuple[dict, list[dict]]:
    header, episodes = {}, []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") == "header":
            header = rec
        elif rec.get("type") == "episode":
            episodes.append(rec)
    return header, episodes


def quat_apply_inverse(q, v):
    w, xyz = q[0], -np.asarray(q[1:], dtype=float)
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


class Box:
    """The box's success footprint, to measure how far outside it a block came down."""

    def __init__(self, meta: dict):
        self.ok = bool(meta.get("box_pose") and meta.get("box_ranges"))
        if self.ok:
            self.pos = np.asarray(meta["box_pose"]["pos"], dtype=float)
            self.rot = meta["box_pose"]["rot"]
            self.ranges = meta["box_ranges"]

    def distance_xy(self, p) -> float:
        """Horizontal distance from the footprint (0 inside it)."""
        if not self.ok:
            return math.nan
        off = quat_apply_inverse(self.rot, np.asarray(p, dtype=float) - self.pos)
        d = [max(lo - off[a], 0.0, off[a] - hi) for a, (lo, hi) in enumerate(self.ranges[:2])]
        return float(math.hypot(*d))


def first(mask: np.ndarray, start: int = 0) -> int | None:
    idx = np.flatnonzero(mask[start:])
    return int(idx[0]) + start if idx.size else None


def diagnose_block(tr, k: int, box: Box, succeeded: bool) -> dict:
    t, pos, ee, inb = tr["t"], tr["obj_pos"][:, k], tr["ee"], tr["in_box"][:, k]
    out = {"verdict": "unclassified"}
    if len(t) == 0:
        out["verdict"] = "ok" if succeeded else "unclassified"
        return out
    i0 = first(t >= SETTLE_S)
    i0 = len(t) - 1 if i0 is None else i0
    rest = pos[i0]
    dz = pos[:, 2] - rest[2]
    moved = np.linalg.norm(pos[:, :2] - rest[:2], axis=1)
    moved[:i0] = 0.0
    hand = np.linalg.norm(ee[:, :2] - pos[:, :2], axis=1)
    i_app = first((hand < APPROACH_XY) & (ee[:, 2] - pos[:, 2] < APPROACH_DZ))
    i_lift = first(dz > LIFT_DZ, i0)
    i_down = first(dz < DOWN_DZ, i_lift) if i_lift is not None else None
    ever_in = bool(inb.any())
    out.update(
        start=[round(float(v), 3) for v in rest],
        final=[round(float(v), 3) for v in pos[-1]],
        max_dz_cm=round(float(dz[i0:].max()) * 100, 1),
        moved_cm=round(float(moved.max()) * 100, 1),
        t_approach=None if i_app is None else round(float(t[i_app]), 1),
        t_lift=None if i_lift is None else round(float(t[i_lift]), 1),
        t_down=None if i_down is None else round(float(t[i_down]), 1),
        t_in_box=None if not ever_in else round(float(t[first(inb)]), 1),
    )
    if succeeded or inb[-1]:
        v = "ok"
    elif ever_in:
        v = "knocked_out"
    elif i_lift is not None:
        if i_down is None and hand[-1] < APPROACH_XY:
            v = "held_at_end"
        elif i_down is None:  # resting high but not in the hand: on the rim, or on another block
            d = box.distance_xy(pos[-1])
            out["down_from_box_cm"] = None if math.isnan(d) else round(d * 100, 1)
            v = "missed_box" if d < NEAR_BOX else "unclassified"
        else:
            d = box.distance_xy(pos[i_down])
            out["down_from_box_cm"] = None if math.isnan(d) else round(d * 100, 1)
            v = "unclassified" if math.isnan(d) else ("missed_box" if d < NEAR_BOX else "dropped")
    elif moved.max() > PUSH_XY:
        v = "pushed"
    elif i_app is not None:
        v = "grasp_failed"
    else:
        v = "not_approached"
    out["verdict"] = v
    return out


def reference_form(instruction: str | None, forms: dict[str, str]) -> str | None:
    if not instruction or not forms:
        return None
    for form, text in forms.items():
        if instruction.strip() == text.strip():
            return form
    return "other"


def diagnose(log_path: Path) -> dict:
    header, episodes = read_log(log_path)
    trace_dir = log_path.with_suffix(".trace")
    meta = {}
    if (trace_dir / "meta.json").exists():
        meta = json.loads((trace_dir / "meta.json").read_text())
    box = Box(meta)
    objects = meta.get("objects") or sorted({n for ep in episodes for n in ep.get("factors", {}).get("object_position", {})})
    runs = []
    for ep in episodes:
        if ep.get("status") not in ("succeeded", "failed"):
            continue
        succeeded = ep["status"] == "succeeded"
        run = {"episode": ep["episode"], "status": ep["status"], "factors": ep.get("factors", {}),
               "form": reference_form(ep.get("instruction"), meta.get("reference_texts", {}))}
        f = trace_dir / f"ep{ep['episode']:05d}.npz"
        if f.exists():
            with np.load(f) as z:
                tr = {k: z[k] for k in ("t", "ee", "obj_pos", "in_box")}
                end_t = float(z["end_t"])
            run["end_t"] = None if math.isnan(end_t) else round(end_t, 1)
            run["blocks"] = {name: diagnose_block(tr, k, box, succeeded) for k, name in enumerate(objects)}
            run["in_box_end"] = len(objects) if succeeded else int(tr["in_box"][-1].sum()) if len(tr["t"]) else 0
        runs.append(run)
    return {"log": str(log_path), "header": header, "meta": meta, "objects": objects, "runs": runs}


def rate(ok: int, n: int) -> str:
    return f"{ok}/{n} ({100 * ok / n:.0f}%)" if n else "0/0"


def bins3(values: list[float]) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    return lo, (hi - lo) / 3 or 1e-9


def gains_text(meta: dict) -> str:
    """The joint damping the rollout ran with. Recordings use 10 on every joint; rollouts did so only since the damping fix."""
    damping = meta.get("joint_damping")
    if not damping:
        return "damping not recorded: from before the course's damping fix (arm 4, gripper 100), superseded"
    values = sorted({round(v, 3) for v in damping})
    return "damping " + "/".join(f"{v:g}" for v in values) + ("" if values == [10.0] else "  WARNING: recordings use 10")


def paired(d: dict, prev: dict, tol: float = 1e-4) -> str:
    """Compare episode by episode when both logs started from the same layouts (same seed and eval file)."""
    old = {r["episode"]: r for r in prev["runs"]}
    both = [(r, old[r["episode"]]) for r in d["runs"] if r["episode"] in old]

    def layout(r: dict) -> dict:
        return r["factors"].get("object_position", {})

    same = [(a, b) for a, b in both if layout(a) and layout(a).keys() == layout(b).keys()
            and all(np.allclose(layout(a)[k][:2], layout(b)[k][:2], atol=tol) for k in layout(a))]
    if len(same) < len(both) or not both:
        return f"  layouts differ from prev ({len(same)} of {len(both)} episodes equal): not a paired comparison"
    c = Counter((a["status"] == "succeeded", b["status"] == "succeeded") for a, b in same)
    return (f"  same {len(same)} layouts as prev: both ok {c[True, True]}, only this {c[True, False]},"
            f" only prev {c[False, True]}, neither {c[False, False]}")


def summarize(d: dict, prev: dict | None = None) -> list[str]:
    runs, objects = d["runs"], d["objects"]
    traced = [r for r in runs if "blocks" in r]
    n, ok = len(runs), sum(r["status"] == "succeeded" for r in runs)
    hdr = d["header"]
    lines = [f"rollout {Path(d['log']).name}  eval_file={Path(hdr.get('eval_file', '?')).name}"
             f"  sha={str(hdr.get('eval_sha256', ''))[:8]}"]
    if d["meta"]:
        lines.append(gains_text(d["meta"]))
    line = f"success {rate(ok, n)}"
    if prev is not None:
        pn, pok = len(prev["runs"]), sum(r["status"] == "succeeded" for r in prev["runs"])
        line += f"   prev {rate(pok, pn)} ({Path(prev['log']).name})"
    lines.append(line)
    if prev is not None:
        lines.append(paired(d, prev))
    if not traced:
        lines.append("no trace (run rollout.py with --trace for failure stages); layout/lighting splits only")
    else:
        lines.append(f"traced {len(traced)}/{n}; blocks in box at the end: "
                     + "  ".join(f"{c}:{v}" for c, v in sorted(Counter(r['in_box_end'] for r in traced).items())))
        times = [r["end_t"] for r in traced if r["status"] == "succeeded" and r.get("end_t") is not None]
        if times:
            lines.append(f"time to success: mean {np.mean(times):.1f} s, max {max(times):.1f} s"
                         f" ({sum(r['status'] == 'failed' for r in traced)} failed episodes ran to the time limit)")
        counts = {name: Counter(r["blocks"][name]["verdict"] for r in traced) for name in objects}
        cols = [v for v in VERDICTS if any(c[v] for c in counts.values())]
        lines.append("block verdicts (per block, all traced episodes):")
        lines.append("  " + f"{'':<7}" + "".join(f"{v:>15}" for v in cols))
        for name in objects:
            lines.append("  " + f"{short(name):<7}" + "".join(f"{counts[name][v]:>15}" for v in cols))
        if prev is not None and any("blocks" in r for r in prev["runs"]):
            pc = Counter(b["verdict"] for r in prev["runs"] if "blocks" in r for b in r["blocks"].values())
            nc = Counter(b["verdict"] for r in traced for b in r["blocks"].values())
            lines.append("  vs prev (all blocks): " + "  ".join(f"{v} {pc[v]}->{nc[v]}" for v in VERDICTS if pc[v] or nc[v]))
        ex = defaultdict(list)
        for r in traced:
            for name, b in r["blocks"].items():
                if b["verdict"] != "ok" and len(ex[b["verdict"]]) < 3:
                    ex[b["verdict"]].append(f"{r['episode']}{short(name)[0]}")
        if ex:
            lines.append("examples (episode+block, open with --episode N): "
                         + "; ".join(f"{v} {','.join(ex[v])}" for v in VERDICTS if ex[v]))
    # Layout: per block, block-level ok (with a trace) or episode success, by start position, 3x3 cells.
    lines.append("by start position, per block (3x3 cells over the observed range; rows y high->low, cols x low->high):")
    for name in objects:
        pts = [(r["factors"].get("object_position", {}).get(name), r) for r in runs]
        pts = [(p, r) for p, r in pts if p]
        if not pts:
            continue
        (x0, dx), (y0, dy) = bins3([p[0] for p, _ in pts]), bins3([p[1] for p, _ in pts])
        cell = defaultdict(lambda: [0, 0])
        for p, r in pts:
            good = r["blocks"][name]["verdict"] == "ok" if "blocks" in r else r["status"] == "succeeded"
            c = (min(int((p[0] - x0) / dx), 2), min(int((p[1] - y0) / dy), 2))
            cell[c][0] += good
            cell[c][1] += 1
        rows = [" ".join(f"{cell[(i, j)][0]}/{cell[(i, j)][1]}".rjust(5) for i in range(3)) for j in (2, 1, 0)]
        lines.append(f"  {short(name):<6} x {x0:.2f}-{x0 + 3 * dx:.2f} y {y0:.2f}-{y0 + 3 * dy:.2f} | " + " | ".join(rows))
    # Lighting and wording: episode success.
    lights = [(r["factors"].get("lighting", {}), r) for r in runs]
    lights = [(next(iter(l.values())), r) for l, r in lights if l]
    for i, label in ((0, "intensity"), (1, "colour temp K")):
        if not lights:
            break
        lo, w = bins3([v[i] for v, _ in lights])
        cell = defaultdict(lambda: [0, 0])
        for v, r in lights:
            c = min(int((v[i] - lo) / w), 2)
            cell[c][0] += r["status"] == "succeeded"
            cell[c][1] += 1
        lines.append(f"by {label}: " + "   ".join(f"{lo + c * w:.0f}-{lo + (c + 1) * w:.0f} {rate(*cell[c])}" for c in range(3)))
    forms = Counter(r["form"] for r in runs if r.get("form"))
    if forms:
        lines.append("by wording: " + "   ".join(
            f"{f} {rate(sum(r['status'] == 'succeeded' for r in runs if r.get('form') == f), c)}" for f, c in sorted(forms.items())))
    if traced:
        unc = [r["episode"] for r in traced if any(b["verdict"] == "unclassified" for b in r["blocks"].values())]
        lines.append(f"unclassified episodes: {unc[:10] if unc else 'none'}")
    return lines


def episode_lines(d: dict, episode: int) -> list[str]:
    run = next((r for r in d["runs"] if r["episode"] == episode), None)
    if run is None:
        return [f"episode {episode}: not in the log (or aborted)"]
    lines = [f"episode {episode}: {run['status']}, end {run.get('end_t')} s, wording {run.get('form')},"
             f" lighting {run['factors'].get('lighting')}"]
    for name, b in run.get("blocks", {}).items():
        lines.append(f"  {short(name):<6} {b['verdict']:<14} start {b.get('start')} final {b.get('final')}"
                     f" max_dz {b.get('max_dz_cm')} cm moved {b.get('moved_cm')} cm | t approach {b.get('t_approach')}"
                     f" lift {b.get('t_lift')} down {b.get('t_down')} in_box {b.get('t_in_box')}"
                     + (f" | came down {b['down_from_box_cm']} cm from box" if "down_from_box_cm" in b else ""))
    if "blocks" not in run:
        lines.append("  no trace for this episode")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log", type=Path, help="outputs/rollout/<stamp>.jsonl")
    ap.add_argument("--prev", type=Path, help="an earlier rollout log to compare against")
    ap.add_argument("--episode", type=int, help="print one episode's timeline instead of the summary")
    args = ap.parse_args()
    d = diagnose(args.log)
    if args.episode is not None:
        print("\n".join(episode_lines(d, args.episode)))
        return 0
    prev = diagnose(args.prev) if args.prev else None
    lines = summarize(d, prev)
    text = "\n".join(lines)
    print(text)
    args.log.with_suffix(".summary.txt").write_text(text + "\n")
    with args.log.with_suffix(".diagnosis.jsonl").open("w") as f:
        for r in d["runs"]:
            f.write(json.dumps({k: v for k, v in r.items() if k != "factors"} | {"factors": r["factors"]}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
