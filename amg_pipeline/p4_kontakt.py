"""
p4_kontakt.py — P4 (21.12.2026): separate stones that touch in the rasterized GT
without a single joint pixel between them.

Problem (vault, `Probleme und Huerden.md`, P4): some COCO polygons lie less than
1 px apart, so after rasterization two stones share an edge or a corner and the
training mask shows them as one area. The class-agnostic erosion in data.py
(3x3 square, r = 1) only separates short contacts.

What this module does, per wall, BEFORE flipping and tiling (section 3 of
01_image_preparation_for_ML/image_preparation_pipeline_P4.ipynb):

  1. instance_raster(): the polygons are rasterized exactly like coco.annToMask
     (same RLE) and painted in JSON order into an instance raster (value k = k-th
     annotation of the wall; a later polygon wins where two overlap). The colour
     mask derived from it is pixel-identical to the published mask (section 3 of
     image_preparation_pipeline.ipynb), which paints colours in the same order.
  2. stone_ranks(): a strict order of the stones. Smaller raster area = higher
     rank; on equal area the higher annotation number wins.
  3. separate(): a stone pixel becomes background iff one of its 8 neighbours
     belongs to a stone of HIGHER rank. One pass over the ORIGINAL raster is
     enough: if two remaining pixels p (stone A) and q (stone B) were still
     8-neighbours, the lower-ranked of the two would have had the other as a
     higher-ranked neighbour and would have been removed. So afterwards no two
     different stones touch, neither over an edge nor over a corner, and only
     pixels that had a neighbour of another stone (contact pixels) change.

Principle: background labels between touching objects ("separation borders",
Ronneberger, Fischer & Brox 2015, U-Net, MICCAI; unverified). The one-sided
removal with a rank order is our own concretisation (21.12.2026); the symmetric
form (both stones lose their contact pixels, 2 px joint) was the alternative.

Everything works in column strips with a 1-px halo, so whole walls fit in RAM;
the result is the same as on the whole raster (the rule only looks at the 3x3
neighbourhood). Pixels outside the image count as background.
"""

import numpy as np
import cv2

_K3 = np.ones((3, 3), np.uint8)   # 8-neighbourhood
STRIP = 4096


# ---------------------------------------------------------------------------
# 1. instance raster, painted like section 3 of the published notebook
def _rle_counts(s):
    """Decompress a COCO RLE string (rleFrString in pycocotools' maskApi.c)."""
    if isinstance(s, str):
        s = s.encode()
    cnts, p = [], 0
    while p < len(s):
        x = k = 0
        more = 1
        while more:
            c = s[p] - 48
            x |= (c & 0x1f) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def _ann_rle(ann, h, w):
    """The RLE that coco.annToMask decodes (COCO.annToRLE)."""
    from pycocotools import mask as mu
    seg = ann["segmentation"]
    if isinstance(seg, list):                      # polygon(s)
        return mu.merge(mu.frPyObjects(seg, h, w))
    if isinstance(seg["counts"], list):            # uncompressed RLE
        return mu.frPyObjects(seg, h, w)
    return seg                                     # compressed RLE


def instance_raster(anns, h, w, paint_ids=None):
    """Instance raster (h, w) of one wall.

    anns:      annotations of the wall in JSON order (= coco.getAnnIds order)
    paint_ids: category ids that get a colour in the mask (CLASS_COLORS keys).
               An annotation of another category paints background (0), as the
               published code paints it black. None = all categories.
    Returns (inst, class_of): inst[y, x] = k (1-based annotation number) or 0;
    class_of[k] = category id of annotation k (class_of[0] = 0).
    The raster is a transposed view of a Fortran-ordered buffer (like the RLE).
    """
    n = len(anns)
    dtype = np.uint16 if n < 65535 else np.uint32
    flat = np.zeros(h * w, dtype=dtype)
    class_of = np.zeros(n + 1, dtype=np.int64)
    for k, a in enumerate(anns, start=1):
        class_of[k] = a["category_id"]
        val = k if (paint_ids is None or a["category_id"] in paint_ids) else 0
        c = np.asarray(_rle_counts(_ann_rle(a, h, w)["counts"]), dtype=np.int64)
        ends = np.cumsum(c)
        starts = ends - c
        for s, e in zip(starts[1::2], ends[1::2]):   # odd runs are ones
            flat[s:e] = val
    return flat.reshape(w, h).T, class_of


def areas(inst, n, strip=STRIP):
    """Raster area (pixels) of every annotation number 0..n (column strips, so a
    whole wall is never cast to 64 bit at once)."""
    h, w = inst.shape
    out = np.zeros(n + 1, dtype=np.int64)
    for x0 in range(0, w, strip):
        out += np.bincount(np.ascontiguousarray(inst[:, x0:x0 + strip]).ravel(), minlength=n + 1)[: n + 1]
    return out


def bboxes(inst, ids, strip=STRIP):
    """Bounding boxes {k: (y0, y1, x0, x1)} (end exclusive) of the stones in ids."""
    h, w = inst.shape
    ids = np.asarray(sorted(set(int(k) for k in ids)), dtype=np.int64)
    if len(ids) == 0:
        return {}
    size = int(ids.max()) + 1
    sel = np.zeros(65536 if inst.dtype == np.uint16 else int(inst.max()) + 1, dtype=bool)
    sel[ids] = True
    y0 = np.full(size, h, np.int64); y1 = np.full(size, -1, np.int64)
    x0 = np.full(size, w, np.int64); x1 = np.full(size, -1, np.int64)
    for a in range(0, w, strip):
        s = np.ascontiguousarray(inst[:, a:a + strip])
        yy, xx = np.nonzero(sel[s])
        if len(yy) == 0:
            continue
        kk = s[yy, xx].astype(np.int64)
        np.minimum.at(y0, kk, yy); np.maximum.at(y1, kk, yy)
        np.minimum.at(x0, kk, xx + a); np.maximum.at(x1, kk, xx + a)
    return {int(k): (int(y0[k]), int(y1[k]) + 1, int(x0[k]), int(x1[k]) + 1) for k in ids if y1[k] >= 0}


def color_mask(inst, class_of, class_colors, lose=None):
    """RGB mask as section 3 writes it; lose = (ys, xs) pixels set to background."""
    h, w = inst.shape
    lut = np.zeros((len(class_of), 3), np.uint8)
    for k in range(1, len(class_of)):
        lut[k] = class_colors.get(int(class_of[k]), (0, 0, 0))
    out = np.empty((h, w, 3), np.uint8)
    for x0 in range(0, w, STRIP):
        x1 = min(w, x0 + STRIP)
        out[:, x0:x1] = lut[np.ascontiguousarray(inst[:, x0:x1])]
    if lose is not None and len(lose[0]):
        out[lose[0], lose[1]] = 0
    return out


# ---------------------------------------------------------------------------
# 2. rank order
def stone_ranks(area):
    """rank[k] for every annotation number (0 = background or not in the raster).

    Smaller area -> higher rank (the smaller stone keeps its contact pixels);
    equal area -> the higher annotation number gets the higher rank.
    Ranks are 1..m for the m stones present in the raster.
    """
    ids = np.nonzero(area[1:])[0] + 1
    order = np.lexsort((ids, -area[ids]))        # ascending rank: large first, then low id
    rank = np.zeros(len(area), dtype=np.int64)
    rank[ids[order]] = np.arange(1, len(ids) + 1)
    if len(ids) >= 65535:
        raise ValueError("more than 65534 stones on one wall")
    return rank.astype(np.uint16)


# ---------------------------------------------------------------------------
# 3. separation
def _strips(w, strip=STRIP):
    for x0 in range(0, w, strip):
        x1 = min(w, x0 + strip)
        yield x0, x1, max(0, x0 - 1), min(w, x1 + 1)


def separate(inst, rank, strip=STRIP):
    """Pixels to set to background: (ys, xs) of every stone pixel with a
    higher-ranked stone among its 8 neighbours (in the original raster)."""
    h, w = inst.shape
    ys, xs = [], []
    for x0, x1, a, b in _strips(w, strip):
        q = rank[np.ascontiguousarray(inst[:, a:b])]
        nb = cv2.dilate(q, _K3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        lose = ((q > 0) & (nb > q))[:, x0 - a:x1 - a]
        yy, xx = np.nonzero(lose)
        ys.append(yy)
        xs.append(xx + x0)
    return np.concatenate(ys), np.concatenate(xs)


def contact_pixels_strip(s):
    """Stone pixels of a C-contiguous id raster s with an 8-neighbour of another stone."""
    s = s.astype(np.uint16, copy=False)
    mx = cv2.dilate(s, _K3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    big = np.where(s > 0, s, np.uint16(65535))
    mn = cv2.erode(big, _K3, borderType=cv2.BORDER_CONSTANT, borderValue=65535)
    return (s > 0) & ((mx > s) | (mn < s))


def contact_pairs(inst, lose=None, strip=STRIP):
    """Touching pairs {(a, b): n_contact_pixel_pairs} over 4- and diagonal
    neighbours, optionally after setting the lose pixels to background.
    Returns (pairs_edge, pairs_corner_only, n_contact_pixels)."""
    h, w = inst.shape
    p4, pd = {}, {}
    n_contact = 0
    if lose is not None:
        ly, lx = lose
        order = np.argsort(lx, kind="stable")
        ly, lx = ly[order], lx[order]
    for x0, x1, a, b in _strips(w, strip):
        s = np.array(inst[:, a:b], dtype=np.uint16, order="C")
        if lose is not None:
            i0, i1 = np.searchsorted(lx, [a, b])
            s[ly[i0:i1], lx[i0:i1] - a] = 0
        n_contact += int(contact_pixels_strip(s)[:, x0 - a:x1 - a].sum())
        sub = s[:, x0 - a:min(b - a, x1 - a + 1)]        # core + 1 column to the right
        lim = x1 - x0                                    # count a pair at its left pixel's column

        def add(d, A, B, xa):
            m = (A > 0) & (B > 0) & (A != B) & (xa < lim)
            if m.any():
                u, c = np.unique(np.stack([np.minimum(A[m], B[m]), np.maximum(A[m], B[m])], 1),
                                 axis=0, return_counts=True)
                for (i, j), cc in zip(u.tolist(), c.tolist()):
                    d[(i, j)] = d.get((i, j), 0) + cc
        X = np.arange(sub.shape[1])[None, :]
        add(p4, sub[:-1, :], sub[1:, :], np.broadcast_to(X, sub[:-1, :].shape))
        add(p4, sub[:, :-1], sub[:, 1:], np.broadcast_to(X[:, :-1], sub[:, :-1].shape))
        add(pd, sub[:-1, :-1], sub[1:, 1:], np.broadcast_to(X[:, :-1], sub[:-1, :-1].shape))
        add(pd, sub[:-1, 1:], sub[1:, :-1], np.broadcast_to(X[:, :-1], sub[:-1, 1:].shape))
    pd_only = {k: v for k, v in pd.items() if k not in p4}
    return p4, pd_only, n_contact


def components_8(inst, k, box, lose=None):
    """Number of 8-connected components of stone k inside its bounding box
    box = (y0, y1, x0, x1), before or after removing the lose pixels."""
    from scipy import ndimage as ndi
    if box is None:
        return 0
    y0, y1, x0, x1 = box
    m = np.array(inst[y0:y1, x0:x1] == k)
    if lose is not None:
        sel = (lose[0] >= y0) & (lose[0] < y1) & (lose[1] >= x0) & (lose[1] < x1)
        m[lose[0][sel] - y0, lose[1][sel] - x0] = False
    return int(ndi.label(m, structure=np.ones((3, 3), bool))[1])


def separate_wall(anns, h, w, paint_ids=None, check=True):
    """Whole step for one wall. Returns (inst, class_of, lose, report)."""
    inst, class_of = instance_raster(anns, h, w, paint_ids)
    n = len(anns)
    area = areas(inst, n)
    rank = stone_ranks(area)
    lose = separate(inst, rank)
    lose_ids = inst[lose[0], lose[1]].astype(np.int64)
    rep = {"stones": int((area[1:] > 0).sum()), "lose_px": int(len(lose[0])),
           "stones_losing": int(len(np.unique(lose_ids)))}
    if check:
        e_b, c_b, n_cont_b = contact_pairs(inst)
        e_a, c_a, n_cont_a = contact_pairs(inst, lose)
        touching = set(e_b) | set(c_b)
        rep.update({
            "pairs_edge_before": len(e_b), "pairs_corner_only_before": len(c_b),
            "stones_touching_before": len({i for p in touching for i in p}),
            "contact_px_before": n_cont_b,
            "pairs_after": len(e_a) + len(c_a), "contact_px_after": n_cont_a,
        })
        # every removed pixel was a contact pixel: count contact pixels of the
        # original raster at the removed positions
        rep["lose_subset_of_contact"] = bool(_all_contact(inst, lose))
        # per stone: area loss and 8-components before/after (only stones that lose pixels)
        lost_per = np.bincount(lose_ids, minlength=n + 1)
        aff = np.nonzero(lost_per)[0]
        rep["lose_per_stone_max"] = int(lost_per.max()) if len(aff) else 0
        rep["lose_per_stone_median"] = float(np.median(lost_per[aff])) if len(aff) else 0.0
        rep["lose_area_pct_max"] = float((lost_per[aff] / area[aff]).max() * 100) if len(aff) else 0.0
        box = bboxes(inst, aff)
        split, vanished = [], []
        for k in aff.tolist():
            if lost_per[k] >= area[k]:
                vanished.append(k)
                continue
            cb, ca = components_8(inst, k, box.get(k)), components_8(inst, k, box.get(k), lose)
            if ca != cb:
                split.append((k, cb, ca))
        rep["stones_vanished"] = vanished
        rep["stones_split"] = split
        rep["touching_pairs_before"] = sorted(touching)
    return inst, class_of, lose, rep


def _all_contact(inst, lose, strip=STRIP):
    h, w = inst.shape
    ly, lx = lose
    ok = True
    for x0, x1, a, b in _strips(w, strip):
        sel = (lx >= x0) & (lx < x1)
        if not sel.any():
            continue
        cp = contact_pixels_strip(np.ascontiguousarray(inst[:, a:b]))
        ok &= bool(cp[ly[sel], lx[sel] - a].all())
    return ok
