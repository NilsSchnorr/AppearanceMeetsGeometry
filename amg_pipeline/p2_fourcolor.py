"""
p2_fourcolor.py — component images with four colours ("Vierfaerbung", 22.12.2026).

Question: which stones does the prediction merge? Every connected component of the
predicted stone mask gets one of four colours; neighbouring components never share one,
so two stones side by side in the same colour are one component. The colour itself has no
meaning. Replaces random colours. Reasons and limits: vault, "Methodenentscheidungen",
"Vierfaerbung der Komponentenbilder".

Steps
  components  8-connected, classes not told apart (as in p2_match)
  map         every background pixel goes to its nearest component (cv2, 5x5 distance mask,
              slightly approximate)
  neighbours  components sharing a pixel edge in that map; corners do not count, no maximum
              distance, no minimum size
  colours     four colour theorem: holds if the neighbour graph is planar, which is checked.
              DSATUR order (Brelaz 1979); if no colour is free, two colours are swapped along
              a Kempe chain. A fifth colour is only used after TRIES failed attempts.
  check       number of neighbouring pairs with equal colours (must be 0)

Command line (raster = segmentation PNG, background black):
    python -m amg_pipeline.p2_fourcolor RASTER.png OUT_STEM [--pgw ORTHO.pgw]
writes OUT_STEM.png (opaque, white ground), OUT_STEM_ebene.png (transparent) and .pgw.
Needs networkx (installed with scikit-image).
"""

import argparse
import random
import shutil

import cv2
import networkx as nx
import numpy as np

# Okabe & Ito: blue, sky blue, yellow, vermillion; the rest only if four do not suffice
PALETTE = ("#0072B2", "#56B4E9", "#F0E442", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
ALPHA = 150          # opacity of the overlay, of 255
TRIES = 2000
SEED = 42            # same input, same colours


def components(stone):
    n, lab = cv2.connectedComponents(stone.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    return n - 1, lab


def nearest_map(lab):
    """Label raster without gaps: background pixels take the label of the nearest component."""
    stone = lab > 0
    if not stone.any():
        return lab.copy()
    _, zone = cv2.distanceTransformWithLabels((~stone).astype(np.uint8), cv2.DIST_L2, 5,
                                              labelType=cv2.DIST_LABEL_CCOMP)
    lut = np.zeros(int(zone.max()) + 1, np.int32)
    lut[zone[stone]] = lab[stone]
    return lut[zone]


def neighbour_graph(zones, n):
    m = n + 1
    g = nx.Graph()
    g.add_nodes_from(range(1, m))
    for a, b in ((zones[:, :-1], zones[:, 1:]), (zones[:-1], zones[1:])):
        w = a != b
        x, y = a[w].astype(np.int64), b[w].astype(np.int64)
        g.add_edges_from((int(p // m), int(p % m))
                         for p in np.unique(np.minimum(x, y) * m + np.maximum(x, y)))
    return g


def _attempt(g, k, rng):
    """One pass; returns {component: 0..k-1} or None, and the number of swaps."""
    col, todo, rank, swaps = {}, set(g), {v: rng.random() for v in g}, 0
    while todo:
        v = max(todo, key=lambda u: (len({col[w] for w in g[u] if w in col}), g.degree(u), rank[u]))
        free = [c for c in range(k) if all(col.get(w) != c for w in g[v])]
        if not free:
            pairs = [(a, b) for a in range(k) for b in range(k) if a != b]
            for a, b in rng.sample(pairs, len(pairs)):
                # chain of a/b components hanging on the a-neighbours of v
                chain, stack = set(), [w for w in g[v] if col.get(w) == a]
                while stack:
                    w = stack.pop()
                    if w not in chain:
                        chain.add(w)
                        stack += [x for x in g[w] if col.get(x) in (a, b)]
                if not any(col.get(w) == b and w in chain for w in g[v]):
                    for w in chain:
                        col[w] = a + b - col[w]
                    free, swaps = [a], swaps + 1
                    break
            else:
                return None, swaps
        col[v] = free[0]
        todo.remove(v)
    return col, swaps


def colour_graph(g, tries=TRIES, seed=SEED):
    """Colours 0..k-1 with k = 4, or more if `tries` attempts fail."""
    if not len(g):
        return {}, {"attempts": 0, "swaps": 0}
    for k in range(4, len(g) + 4):
        rng = random.Random(seed)
        for i in range(1, tries + 1):
            col, swaps = _attempt(g, k, rng)
            if col is not None:
                return col, {"attempts": i, "swaps": swaps}
    raise RuntimeError("no colouring found")


def four_colour(stone):
    """Raster of colour numbers (0 = background, 1.. = colours) and a dict with the checks."""
    n, lab = components(stone)
    g = neighbour_graph(nearest_map(lab), n)
    col, info = colour_graph(g)
    lut = np.zeros(n + 1, np.uint8)
    for v, c in col.items():
        lut[v] = c + 1
    info.update(components=n, neighbour_pairs=g.number_of_edges(),
                planar=bool(nx.check_planarity(g)[0]), colours=len(set(col.values())),
                conflicts=sum(col[a] == col[b] for a, b in g.edges))
    if info["conflicts"]:
        raise AssertionError(f"{info['conflicts']} neighbouring pairs share a colour")
    if info["colours"] > 4 or not info["planar"]:
        print(f"WARNING: planar={info['planar']}, {info['colours']} colours; state it in the caption")
    return lut[lab], info


def save_images(code, stem, pgw=None):
    if code.max() > len(PALETTE):
        raise ValueError(f"{code.max()} colours needed, the palette has {len(PALETTE)}")
    rgb = np.array([(255, 255, 255)] + [[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in PALETTE],
                   np.uint8)[code]
    bgr = rgb[:, :, ::-1]
    alpha = np.where(code > 0, ALPHA, 0).astype(np.uint8)
    for path, img in ((f"{stem}.png", bgr), (f"{stem}_ebene.png", np.dstack([bgr, alpha]))):
        if not cv2.imwrite(path, img):
            raise OSError(f"cannot write {path}")
    if pgw:
        shutil.copyfile(pgw, f"{stem}_ebene.pgw")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Component image with four colours")
    ap.add_argument("raster")
    ap.add_argument("out_stem")
    ap.add_argument("--pgw")
    a = ap.parse_args(argv)
    img = cv2.imread(a.raster)
    if img is None:
        raise FileNotFoundError(a.raster)
    code, info = four_colour(img.max(axis=2) > 0)
    save_images(code, a.out_stem, a.pgw)
    print(info)


if __name__ == "__main__":
    main()
