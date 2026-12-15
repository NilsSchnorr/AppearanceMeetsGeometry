"""
p2_match.py — coverage/purity measure per GT stone ("Deckung und Reinheit", 15.12.2026).

Question: is every GT stone reached by one predicted surface, at the right place and
roughly the right size, even if single pixels are wrong? Replaces, on trial, the older
alone / merged / split / undetected measure (p2_eval.separation_status), which says
whether a stone is separated, not whether it is hit. The older measure stays in place
and its files are not touched. Reasons, sketches and limits: vault,
"Methodenentscheidungen", "Deckung und Reinheit".

Definitions
  GT stone   a COCO polygon with at least MIN_STONE (100) visible pixels, rasterised as
             in p2_eval (676 on wall1-4); not a connected area of the GT mask, where
             touching stones merge (663).
  surface    8-connected component of the predicted stone mask, classes not told apart.
             Its size counts only inside the annotated wall (closing of the GT, as for
             the ROI metrics), so that masonry nobody annotated does not cost a stone.
  coverage   ("Deckung")  share of the stone covered by its largest surface
  purity     ("Reinheit") share of that surface lying on this stone
  Each stone gets exactly one status at threshold T (0.75):
    hit       getroffen      coverage >= T and purity >= T
    merged    verschmolzen   coverage >= T, purity < T; the surplus lies mostly on other stones
    overflow  uebergelaufen  coverage >= T, purity < T; the surplus lies mostly beside the stones
    split     zerfallen      no surface reaches T alone, all together do
    partial   unvollstaendig all together cover less than T but at least half
    missing   fehlt          all together cover less than half
  T > 0.5 makes the pairing unique: a surface can hit one stone only, and a stone can be
  hit by one surface only (Hoover et al. 1996, "correct detection").
  In the result tables the columns carry the prefix dr_, because "merged" and "split" of
  the older measure mean something else.

Always reported with it
  surfaces_hit_rate   other direction: share of the predicted surfaces (>= MIN_STONE px
                      inside the wall) that hit a stone
  iou50_*             precision / recall / F1 when a pair counts at IoU > 0.5 (common
                      practice, for comparison with other work)
  dr_hit_rate_tXX     hit rate for T = 0.50 (strictly above) to 0.95

Switch gt_erode_px (default 0 = off): compare with the GT eroded by r px exactly like the
training masks of series E (3x3 square, classes not told apart). Same 676 stones; a stone
that vanishes counts as missing. Results go to files of their own.

Output per run, next to the files of the older measure:
  <run>_match.csv                      per wall, AllWalls, AllWalls_no_wall2; all classes,
                                       per class, and for AllWalls per size quarter
  details/<run>_<wall>_match.csv       one row per stone
  (with gt_erode_px = r: ..._match_gterode<r>.csv)

Re-evaluating everything that has been segmented (no training, no segmentation):
    python -m amg_pipeline.p2_match [queue_config.json] [--gt-erode R] [--only NAME ...] [--force]
Existing results are skipped; afterwards p2_summary is rebuilt.
"""

import argparse
import dataclasses
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

from . import paths
from . import gapmetrics as gm
from . import p2_eval
from .config import make_run_id

T_HIT = 0.75
T_CURVE = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
MIN_STONE = p2_eval.MIN_STONE
STATUS = ("hit", "merged", "overflow", "split", "partial", "missing")
NO_WALL2 = "AllWalls_no_wall2"
_ROWS = 512          # rows per block; keeps the memory for a whole wall small
_GT = {}


# ---------------------------------------------------------------------------
# GT
# ---------------------------------------------------------------------------
def match_gt(cfg, wall, coco_json, gt_erode_px=0, log=print):
    """Stones (label raster, sizes, classes), GT stone mask and wall area of one wall."""
    key = (paths.test_mask_path(cfg, wall), cfg.kernel_radius, coco_json, int(gt_erode_px))
    if key in _GT:
        return _GT[key]
    g = p2_eval._GT_CACHE.get(key[:3])          # reuse what eval_run has already built
    if g is not None and "polygon" in g["units"]:
        mask, roi, (lab, cls) = g["mask"] > 0, g["roi"], g["units"]["polygon"]
    else:
        mask = gm._load_class_mask(paths.test_mask_path(cfg, wall)) > 0
        roi, _ = gm.extract_gaps_via_closing(mask.astype(np.uint8), cfg.kernel_radius)
        lab, cls = p2_eval.polygon_instance_raster(
            coco_json, cfg.ortho_pattern.format(wall=wall), *mask.shape)
    n_diff = int(np.count_nonzero((lab > 0) != mask))
    if n_diff:
        raise ValueError(f"{wall}: polygons and GT mask differ in {n_diff} pixels")
    sizes = np.bincount(lab.ravel(), minlength=len(cls))
    keep = np.flatnonzero(sizes >= MIN_STONE)
    keep = keep[keep > 0]
    lut = np.zeros(len(cls), dtype=np.uint16)
    lut[keep] = np.arange(1, len(keep) + 1)
    units = lut[lab]
    area = roi.astype(bool) | mask
    if gt_erode_px:
        mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                         iterations=int(gt_erode_px)).astype(bool)
        units = np.where(mask, units, 0).astype(np.uint16)
    out = {"units": units, "mask": mask, "area": area, "unit_id": keep, "class_id": cls[keep],
           "pixels": sizes[keep],
           "pixels_ref": np.bincount(units.ravel(), minlength=len(keep) + 1)[1:]}
    _GT[key] = out
    log(f"[match GT] {wall}: {len(keep)} stones" + (f", GT eroded by {gt_erode_px} px" if gt_erode_px else ""))
    return out


# ---------------------------------------------------------------------------
# measure
# ---------------------------------------------------------------------------
def _reaches(x, t):
    return x > 0.5 if t <= 0.5 else x >= t


def classify(coverage, purity, coverage_all, stone_share, t=T_HIT):
    """Status per stone; stone_share = share of the surface lying on any GT stone."""
    c, p = _reaches(coverage, t), _reaches(purity, t)
    other, beside = stone_share - purity, 1.0 - stone_share
    return np.select(
        [c & p, c & (other >= beside), c, _reaches(coverage_all, t), coverage_all >= 0.5],
        ["hit", "merged", "overflow", "split", "partial"], default="missing")


def match_wall(g, pred_stone):
    """Per-stone table of one wall and the number of predicted surfaces."""
    n_lab, lab = cv2.connectedComponents(pred_stone.astype(np.uint8), connectivity=8,
                                         ltype=cv2.CV_32S)
    n_u = len(g["unit_id"])
    size = np.zeros(n_lab, np.int64)        # surface pixels inside the wall area
    on_stone = np.zeros(n_lab, np.int64)    # ... on any GT stone
    ov = np.zeros((n_u + 1) * n_lab, np.int64)
    for y in range(0, lab.shape[0], _ROWS):
        s = slice(y, y + _ROWS)
        l = lab[s]
        size += np.bincount(l[g["area"][s]], minlength=n_lab)
        m = g["mask"][s]
        lm = l[m]
        on_stone += np.bincount(lm, minlength=n_lab)
        ov += np.bincount(g["units"][s][m].astype(np.int64) * n_lab + lm, minlength=ov.size)
    del lab
    ov = ov.reshape(n_u + 1, n_lab)[1:]
    ov[:, 0] = 0
    best = ov.argmax(axis=1)                # largest overlap = largest coverage
    o = ov[np.arange(n_u), best].astype(float)
    ref = g["pixels_ref"].astype(float)
    has = o > 0
    surf = np.where(has, size[best], 0)

    def share(a, b):
        return np.divide(a, b, out=np.zeros(n_u), where=b > 0)

    df = pd.DataFrame({
        "unit_id": g["unit_id"], "class_id": g["class_id"], "pixels": g["pixels"],
        "coverage": share(o, ref), "purity": share(o, surf.astype(float)),
        "iou": share(o, ref + surf - o), "coverage_all": share(ov.sum(axis=1).astype(float), ref),
        "stone_share": share(np.where(has, on_stone[best], 0).astype(float), surf.astype(float)),
        "surface_id": np.where(has, best, 0), "surface_pixels": surf})
    df["status"] = classify(*(df[k].to_numpy() for k in
                              ("coverage", "purity", "coverage_all", "stone_share")))
    # a hit surface that also holds more than half of another stone
    held = np.bincount(np.nonzero(ov > 0.5 * ref[:, None])[1], minlength=n_lab)
    df["swallowed"] = (df["status"] == "hit") & (held[df["surface_id"]] >= 2)
    return df, int(np.count_nonzero(size[1:] >= MIN_STONE))


def _summary_row(df, n_surfaces=None):
    n = len(df)
    out = {"n_stones": n}
    for s in STATUS:
        k = int((df["status"] == s).sum())
        out[f"dr_{s}"] = k
        out[f"dr_{s}_rate"] = k / n if n else np.nan
    out["dr_swallowed"] = int(df["swallowed"].sum())
    c, p = df["coverage"].to_numpy(), df["purity"].to_numpy()
    for t in T_CURVE:
        out[f"dr_hit_rate_t{round(100 * t)}"] = float(np.mean(_reaches(c, t) & _reaches(p, t))) if n else np.nan
    k50 = int((df["iou"] > 0.5).sum())
    out["iou50_recall"] = k50 / n if n else np.nan
    if n_surfaces is not None:
        out["n_surfaces"] = n_surfaces
        out["surfaces_hit_rate"] = out["dr_hit"] / n_surfaces if n_surfaces else 0.0
        out["iou50_precision"] = k50 / n_surfaces if n_surfaces else 0.0
        out["iou50_f1"] = 2 * k50 / (n_surfaces + n) if n_surfaces + n else np.nan
    return out


def _rows(df, n_surfaces, base, size_quarters=False):
    rows = [{**base, "class": "alle", **_summary_row(df, n_surfaces)}]
    for name in ("Ashlar", "Polygonal", "Quarry"):
        sub = df[df["class_id"] == p2_eval.CLASS_ID[name]]
        if len(sub):
            rows.append({**base, "class": name, **_summary_row(sub)})
    if size_quarters and len(df) >= 4:
        q = pd.qcut(df["pixels"].rank(method="first"), 4, labels=False)
        for i in range(4):   # size1 = smallest quarter of the stones
            rows.append({**base, "class": f"size{i + 1}", **_summary_row(df[q == i])})
    return rows


def match_run(cfg, out_dir, coco_json, gt_erode_px=0, force=False, log=print, save_details=True):
    """Measure one run on all cfg.walls. Writes only complete results; returns the table."""
    rid, exp = make_run_id(cfg), cfg.experiment_name
    tag = "_match" + (f"_gterode{int(gt_erode_px)}" if gt_erode_px else "")
    out_csv = os.path.join(out_dir, f"{rid}{tag}.csv")
    if os.path.exists(out_csv) and not force:
        return pd.read_csv(out_csv)
    if not coco_json or not os.path.exists(coco_json):
        raise FileNotFoundError(f"COCO polygons needed, not found: {coco_json}")
    missing = [w for w in cfg.walls if not os.path.exists(paths.segmentation_raw_path(cfg, w))]
    if missing:
        raise FileNotFoundError(f"{exp} {rid}: no raster for {', '.join(missing)}")
    per_wall, rows = {}, []
    base = {"experiment": exp, "run_id": rid, "gt_erode_px": int(gt_erode_px), "threshold": T_HIT}
    for wall in cfg.walls:
        g = match_gt(cfg, wall, coco_json, gt_erode_px, log)
        pred = gm._load_class_mask(paths.segmentation_raw_path(cfg, wall)) > 0
        if pred.shape != g["mask"].shape:
            raise ValueError(f"{exp} {rid} {wall}: shape {pred.shape} vs GT {g['mask'].shape}")
        per_wall[wall] = match_wall(g, pred)
        rows += _rows(*per_wall[wall], {**base, "wall": wall})
    pools = {"AllWalls": list(cfg.walls)}
    if "wall2" in cfg.walls and len(cfg.walls) > 1:
        pools[NO_WALL2] = [w for w in cfg.walls if w != "wall2"]
    for name, walls in pools.items():
        rows += _rows(pd.concat([per_wall[w][0] for w in walls], ignore_index=True),
                      sum(per_wall[w][1] for w in walls), {**base, "wall": name},
                      size_quarters=name == "AllWalls")
    os.makedirs(out_dir, exist_ok=True)
    if save_details:
        det = os.path.join(out_dir, "details")
        os.makedirs(det, exist_ok=True)
        for wall, (df, _) in per_wall.items():
            df.round(6).to_csv(os.path.join(det, f"{rid}_{wall}{tag}.csv"), index=False)
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)        # last: its existence marks the run as done
    a = res[(res["wall"] == "AllWalls") & (res["class"] == "alle")].iloc[0]
    log(f"[match] {exp} {rid}: hit {a['dr_hit']}/{a['n_stones']} ({100 * a['dr_hit_rate']:.1f} %), "
        f"merged {a['dr_merged']}, split {a['dr_split']}, surfaces hit {100 * a['surfaces_hit_rate']:.1f} %")
    return res


# ---------------------------------------------------------------------------
# re-evaluate everything that has been segmented
# ---------------------------------------------------------------------------
def _jobs(q, base, only=None):
    """(config, output folder) of every run and ensemble the P2 summary knows."""
    from . import p2_queue as pq
    root, n_runs = base.experiments_root, int(q.get("n_runs", 5))
    ref = os.path.join(root, pq.SUMMARY, "reference")
    jobs = [(dataclasses.replace(base, experiment_name=e, run_number=r), os.path.join(ref, e))
            for e, rs in ((pq.PAPER_ENS, (1,)), (pq.PAPER_RUNS, range(1, 6))) for r in rs]
    for name, _ in pq.VARIANTS:
        runs = [pq._item_cfg(base, name, r) for r in pq.runs_for(name, n_runs)]
        ens = dataclasses.replace(runs[0], experiment_name=name + pq.ENS_SUFFIX)
        jobs += [(c, os.path.join(paths.experiment_dir(c), "p2_eval"))
                 for c in runs + ([] if name in pq.PROBE_RUNS else [ens])]
    return [j for j in jobs if not only or j[0].experiment_name in only]


def _queue_alive(sum_dir):
    try:
        with open(os.path.join(sum_dir, "heartbeat.txt")) as f:
            return time.time() - float(f.read().split()[0]) < 180
    except Exception:
        return False


def main(argv=None):
    from . import p2_queue as pq, p2_morph
    from skimage.morphology import binary_closing as sk_closing
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Coverage/purity measure for all segmented P2 runs")
    ap.add_argument("cfg", nargs="?",
                    default=os.path.join(repo, "experiments", pq.SUMMARY, "queue_config.json"))
    ap.add_argument("--gt-erode", type=int, default=0, metavar="R")
    ap.add_argument("--only", nargs="*", metavar="NAME")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    q = pq._load_q(a.cfg)
    base, coco = pq._base_config(q), pq._coco(q)
    sum_dir = os.path.join(base.experiments_root, pq.SUMMARY)
    if _queue_alive(sum_dir):
        pq.log("The training queue is still running. Start again when it has finished.")
        return 2
    if coco is None:
        pq.log(f"COCO polygons not found: {q.get('coco_json')}")
        return 2
    gt = gm._load_class_mask(paths.test_mask_path(base, pq._smoke_wall(q, base))) > 0
    same, n_diff = p2_morph.self_check(gt, base.kernel_radius, sk_closing)
    if same:
        p2_morph.patch_evaluators()
    pq.log(f"fast closing {'identical, used' if same else f'differs in {n_diff} px, not used'}")
    done = skipped = failed = 0
    absent = []
    tag = f"_match_gterode{a.gt_erode}.csv" if a.gt_erode else "_match.csv"
    jobs = _jobs(q, base, a.only)
    for i, (c, out_dir) in enumerate(jobs, 1):
        name = f"{c.experiment_name} {make_run_id(c)}"
        if os.path.exists(os.path.join(out_dir, make_run_id(c) + tag)) and not a.force:
            skipped += 1
            continue
        if not all(os.path.exists(paths.segmentation_raw_path(c, w)) for w in c.walls):
            absent.append(name)
            continue
        try:
            match_run(c, out_dir, coco, a.gt_erode, a.force, lambda m: pq.log(f"({i}/{len(jobs)}) {m}"))
            done += 1
        except Exception as e:              # one bad raster must not stop the rest
            failed += 1
            pq._err(sum_dir, f"p2_match {name}", e)
    if not a.gt_erode:
        try:
            pq._job_summary(q, base, None)
        except Exception as e:              # the measurements above are saved either way
            failed += 1
            pq._err(sum_dir, "p2_match summary", e)
    pq.log(f"done: {done} evaluated, {skipped} already there, {failed} failed, "
           f"{len(absent)} without rasters" + (": " + "; ".join(absent) if absent else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
