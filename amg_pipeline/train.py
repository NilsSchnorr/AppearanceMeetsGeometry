"""
train(config) — trains one model variant for one run and saves the checkpoint
plus a config.json for provenance. Skip-if-exists keyed on the checkpoint path.

Behavior is a faithful extraction of the original training notebooks:
  - same CEDiceLoss (ce_weight from config; 0.5 reproduces the original 0.5/0.5)
  - same Adam(lr, betas=(0.9,0.999), eps=1e-7), grad clipping max_norm=1.0
  - same 90/10 train/val split with random_state=0 (kept FIXED so the split is
    not a source of run-to-run variance — see note below)
  - same equal-class-weights behavior (USE_EQUAL_WEIGHTS=True -> weight=None)

P2 (branch p2-fugen, Nov 2026): if config.uses_p2_loss, training uses
p2_losses.P2Loss (background weight, focal, border weight map, Tversky, clDice)
and the validation loss stays CEDiceLoss. With all P2 fields at their defaults
this module behaves exactly as before (same loss object, same split, same
datasets).

P2 series C (01.12.2026, factor 1280 -> 1024; both defaults = published recipe):
  tile_storage="uint8"  training tiles stay uint8 in RAM (masks as uint8 class
                        indices); each batch becomes float on the device through
                        a 256-entry lookup table of exactly astype("float32") /
                        255.0, in the same contiguous NCHW layout as the
                        float32 path's batches.
  accum_steps=k         the optimizer steps after k DataLoader batches. Each
                        batch loss is scaled by (its tiles / tiles in the group)
                        before backward, then clip + step once per group. With
                        a fixed per-epoch permutation, k consecutive batches of
                        b tiles are exactly the batch of k*b tiles; for
                        CEDiceLoss (and P2Loss without weights or clDice) the
                        gradient equals that of the big batch up to float
                        rounding. clDice and weighted means are normalised per
                        batch, so there it is close, not equal. The last, smaller
                        group of an epoch is scaled by its own tile count.
                        Logged training loss = mean over groups of the summed
                        scaled batch losses. Validation keeps batch_size.
  Also: training stops with an error as soon as a batch loss is not finite
  (FloatingPointError naming epoch and batch); with a finite loss nothing
  changes.

P2 probe C (08.12.2026; default resume_from="" = from scratch, as before):
  resume_from=<experiment>  train on from <experiments_root>/<experiment>/
                        checkpoints/<run_id>/model.pth (the same run) up to
                        n_epochs: weights, Adam state, history and the best-val
                        weights (model_best.pth) are taken over, the epochs
                        continue (e.g. 301..400). The source's config.json must
                        have the same training recipe (fields RESUME_RECIPE and
                        the tile folders), its epoch must be below n_epochs, and
                        only lr_schedule="constant" is allowed (no scheduler
                        state is saved). With a constant learning rate this is
                        the same as one longer run, except for the random order:
                        shuffle and dropout restart from seed + start epoch (the
                        RNG state is not in the checkpoint). Checks run before
                        the tiles are loaded, so a missing source fails at once.

SEEDING (per the agreed plan):
  config.seed drives torch.manual_seed / np.random.seed and reproduces the
  original cudnn settings (deterministic=True alongside benchmark=True, exactly
  as in the originals — intentionally left as-is this round). The DataLoader
  shuffle gets no generator of its own, matching the originals; it draws from the
  global RNG seeded here, so runs with the same seed see the tiles in the same
  order (corrected 22.12.2026; this text used to call the shuffle unseeded). With
  the seed fixed at 42, init, split and tile order are the same in every run, and
  run-to-run variance most likely comes from GPU nondeterminism alone (cuDNN
  benchmark kernel selection). Changing config.seed later turns this into a seed
  sweep with no code change.
"""

import dataclasses
import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from datetime import datetime
from tqdm import tqdm

from .model import MultiUNet, initialize_weights, count_parameters
from .data import (load_training_tiles, encode_masks, make_quarry_oversampling_weights,
                   CLASS_NAMES, CLASS_COLORS_RGB, border_weight_map, tile_roi)
from .augment import PhotometricAugment
from .p2_losses import build_p2_loss
from .config import make_run_id
from . import paths

# P2 (Nov 2026): config fields recorded in the checkpoint for provenance.
P2_FIELDS = ("mask_downsample", "bg_ce_weight", "pixel_loss", "focal_gamma",
             "weight_map", "wmap_w0", "wmap_sigma", "region_loss", "tversky_stone_fp",
             "cldice_lambda", "cldice_iters", "cldice_roi_radius_px", "cldice_scale",
             "mask_erode_px", "mask_erode_kernel")  # series E (14.12.2026)

# Probe C (08.12.2026): what must be equal between a run and the run it trains on from.
RESUME_RECIPE = ("channels", "run_number", "seed", "batch_size", "lr", "img_size", "width_mult",
                 "ce_weight", "use_weighted_sampler", "sampler_weight", "train_fraction", "norm",
                 "photo_aug", "lr_schedule", "accum_steps", "tile_storage", "depth") + P2_FIELDS
RESUME_PATHS = ("ortho_dir", "normalmap_dir", "mask_dir")


def resume_source_dir(config):
    """Checkpoint folder of the same run in the experiment config.resume_from."""
    return os.path.join(config.experiments_root, config.resume_from, "checkpoints",
                        make_run_id(config))


def _check_resume(config):
    """Probe C: everything about the source run that can be checked before the
    tiles are loaded. Returns the source folder, checkpoint path and checkpoint."""
    src_dir = resume_source_dir(config)
    ckpt_path = os.path.join(src_dir, "model.pth")
    cfg_path = os.path.join(src_dir, "config.json")
    where = f"resume_from={config.resume_from!r}"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"{where}: no checkpoint {ckpt_path} (train that run first)")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"{where}: no config.json next to {ckpt_path}")
    if config.lr_schedule != "constant":
        raise NotImplementedError(f"{where} needs lr_schedule='constant' (no scheduler state is saved)")
    with open(cfg_path, encoding="utf-8") as f:
        src = json.load(f)
    defaults = {fl.name: fl.default for fl in dataclasses.fields(type(config))
                if fl.default is not dataclasses.MISSING}
    diffs = []
    for k in RESUME_RECIPE:
        a, b = src.get(k, defaults.get(k)), getattr(config, k)
        if a != b:
            diffs.append(f"{k}: source {a!r} / this run {b!r}")
    for k in RESUME_PATHS:
        a, b = src.get(k, "") or "", getattr(config, k) or ""
        if os.path.normcase(os.path.normpath(a)) != os.path.normcase(os.path.normpath(b)):
            diffs.append(f"{k}: source {a!r} / this run {b!r}")
    if diffs:
        raise ValueError(f"{where}: training recipe differs from the source run: " + "; ".join(diffs))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k in ("model_state_dict", "optimizer_state_dict", "epoch"):
        if k not in ck:
            raise ValueError(f"{where}: {ckpt_path} has no {k!r}")
    if ck.get("img_size") is not None and int(ck["img_size"]) != int(config.img_size):
        raise ValueError(f"{where}: source trained at img_size {ck['img_size']}, this run {config.img_size}")
    start = int(ck["epoch"])
    if start >= config.n_epochs:
        raise ValueError(f"{where}: source is at epoch {start}, n_epochs={config.n_epochs} adds nothing")
    return {"dir": src_dir, "ckpt": ckpt_path, "ck": ck, "start": start}


def _load_resume(res, model, optimizer, history):
    """Probe C: weights + Adam state into the freshly built model/optimizer; the
    source's history and best-val weights. Returns (start_epoch, history, best)."""
    ck = res["ck"]
    model.load_state_dict(ck["model_state_dict"])
    optimizer.load_state_dict(ck["optimizer_state_dict"])  # moves the Adam moments to the device
    start = res["start"]
    old = ck.get("history") or {}
    for k in history:
        v = [float(x) for x in (old.get(k) or [])]
        if len(v) != start:
            print(f"[resume] (note) source history {k!r} has {len(v)} of {start} epochs; padded with NaN")
            v = (v + [float("nan")] * start)[:start]
        history[k] = v
    best = (float("-inf"), -1, None)
    bp = os.path.join(res["dir"], "model_best.pth")
    if ck.get("best_epoch") is not None and os.path.exists(bp):
        bk = torch.load(bp, map_location="cpu", weights_only=False)
        if int(bk.get("epoch", -1)) == int(ck["best_epoch"]):
            best = (float(ck["best_val_iou"]), int(ck["best_epoch"]),
                    {k: v.detach().cpu().clone() for k, v in bk["model_state_dict"].items()})
    if best[2] is None:
        print("[resume] (note) no matching model_best.pth in the source; best-val tracking starts anew")
    del res["ck"]
    return start, history, best


def encode_masks_uint8(masks):
    """encode_masks for tile_storage="uint8": the same mapping (ascending raw
    values -> 0..k-1, as sklearn's LabelEncoder), returned as uint8 through a
    256-entry lookup table, tile by tile, instead of one int64 array (which
    needs ~8 bytes per tile pixel plus LabelEncoder's sorting at 1024 px)."""
    masks = np.asarray(masks)
    if masks.dtype != np.uint8:
        raise TypeError(f"encode_masks_uint8 needs uint8 masks; got {masks.dtype}")
    seen = np.zeros(256, dtype=bool)
    for m in masks:
        seen[m.ravel()] = True
    present = np.flatnonzero(seen)
    lut = np.zeros(256, dtype=np.uint8)
    lut[present] = np.arange(len(present), dtype=np.uint8)
    out = np.empty_like(masks)
    for i, m in enumerate(masks):
        out[i] = lut[m]
    return out


class CEDiceLoss(nn.Module):
    """0.5*CE + 0.5*Dice in the original; ce_weight makes the ratio configurable."""

    def __init__(self, ce_weight=0.5, weight=None, smooth=1e-5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.smooth = smooth
        self.ce_w = ce_weight
        self.dice_w = 1.0 - ce_weight

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        inputs_soft = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        dims = (2, 3)
        intersection = (inputs_soft * targets_one_hot).sum(dims)
        cardinality = inputs_soft.sum(dims) + targets_one_hot.sum(dims)
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1. - dice_score.mean()
        return self.ce_w * ce_loss + self.dice_w * dice_loss


def calculate_iou(predictions, labels, n_classes):
    ious = []
    predictions = torch.argmax(predictions, dim=1)
    for cls in range(n_classes):
        pred_mask = (predictions == cls)
        true_mask = (labels == cls)
        intersection = (pred_mask & true_mask).float().sum()
        union = (pred_mask | true_mask).float().sum()
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection / union
        ious.append(iou.item() if isinstance(iou, torch.Tensor) else iou)
    return np.mean(ious)


def _set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Reproduce the originals' cudnn block verbatim (left as-is this round).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def train(config, force=False):
    """Train one run. Returns a small summary dict. Skips if checkpoint exists."""
    ckpt_path = paths.checkpoint_path(config)
    if os.path.exists(ckpt_path) and not force:
        print(f"[skip-if-exists] checkpoint present, skipping training: {ckpt_path}")
        return {"status": "skipped", "checkpoint": ckpt_path}
    # Probe C (08.12.2026): check the source before loading any tiles
    resume = _check_resume(config) if getattr(config, "resume_from", "") else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _set_seed(config.seed)
    print(f"=== train {paths.checkpoint_dir(config)} | device={device} | seed={config.seed} ===")

    # ---- load + prepare data (verbatim behavior) --------------------------
    images, masks = load_training_tiles(config)
    uint8_tiles = getattr(config, "tile_storage", "float32") == "uint8"
    if uint8_tiles:
        # Series C (01.12.2026): keep uint8; the /255 happens per batch on the device.
        if images.dtype != np.uint8:
            raise TypeError(f"tile_storage='uint8' needs uint8 tiles; loader gave {images.dtype}")
        if config.photo_aug != "none":
            raise NotImplementedError("photo_aug works on float tiles; use tile_storage='float32'")
        masks_enc = encode_masks_uint8(masks)
        del masks
    else:
        masks_enc, _ = encode_masks(masks)
        images = images.astype("float32") / 255.0
    accum = int(getattr(config, "accum_steps", 1))

    # train_fraction: deterministic subsample of training tiles (Step 4).
    # 1.0 reproduces the original (no subsampling).
    if config.train_fraction < 1.0:
        rng = np.random.RandomState(config.seed)
        n_keep = int(round(len(images) * config.train_fraction))
        keep = rng.choice(len(images), size=n_keep, replace=False)
        images, masks_enc = images[keep], masks_enc[keep]
        print(f"train_fraction={config.train_fraction}: using {n_keep}/{len(keep)} tiles")

    # ---- P2 per-tile extras (only when switched on; defaults add nothing) ---
    extra_names, extras = [], []
    if getattr(config, "weight_map", False):
        extra_names.append("wmap")
        extras.append(np.stack([border_weight_map(m, config.wmap_w0, config.wmap_sigma)
                                for m in masks_enc]).astype("float32"))
        print(f"[p2] border weight maps: w0={config.wmap_w0} sigma={config.wmap_sigma} "
              f"| max {extras[-1].max():.2f} | share > 2: {(extras[-1] > 2).mean():.4f}")
    if getattr(config, "region_loss", "dice") == "dice+cldice":
        r_t = int(round(config.cldice_roi_radius_px * config.img_size / config.window_size[0]))
        extra_names.append("roi")
        extras.append(np.stack([tile_roi(m, r_t) for m in masks_enc]).astype("uint8"))
        print(f"[p2] tile ROIs for clDice: radius {r_t} cells "
              f"(= {config.cldice_roi_radius_px} px at full resolution)")
    if extras and config.photo_aug != "none":
        raise NotImplementedError("P2 extras (weight map / ROI) are not combined with photo_aug")

    # train_test_split shuffles by index only, so passing extra arrays leaves the
    # (fixed) split unchanged.
    split = train_test_split(
        images, masks_enc, *extras, test_size=0.1, random_state=0  # split FIXED (see module docstring)
    )
    X_train, X_val, y_train, y_val = split[:4]
    extras_train = [split[4 + 2 * i] for i in range(len(extras))]
    del split, extras

    if uint8_tiles:
        del images, masks_enc  # the split holds copies; keeps the RAM peak low
        X_train_t = torch.from_numpy(X_train)   # (N, H, W, C) uint8, shares memory
        y_train_t = torch.from_numpy(y_train)   # (N, H, W) uint8 class indices
        X_val_t = torch.from_numpy(X_val)
        y_val_t = torch.from_numpy(y_val)
        # exactly the 256 values of astype("float32") / 255.0 (no division on the device:
        # x * (1/255), which CUDA may use for a scalar division, differs in 126 of 256)
        lut = torch.from_numpy(np.arange(256, dtype=np.uint8).astype("float32") / 255.0).to(device)

        def prep(x, y):
            # .contiguous(): plain NCHW like the float32 path's collated batches
            return lut[x.to(device).long()].permute(0, 3, 1, 2).contiguous(), y.to(device).long()
    else:
        X_train_t = torch.FloatTensor(X_train).permute(0, 3, 1, 2)
        y_train_t = torch.LongTensor(y_train)
        X_val_t = torch.FloatTensor(X_val).permute(0, 3, 1, 2)
        y_val_t = torch.LongTensor(y_val)

        def prep(x, y):
            return x.to(device), y.to(device)

    n_classes = config.n_classes
    img_channels = X_train.shape[3]
    assert img_channels == config.channels, (
        f"loaded {img_channels} channels but config says {config.channels}")

    # ---- model / loss / optim --------------------------------------------
    model = MultiUNet(n_channels=img_channels, n_classes=n_classes,
                      width_mult=config.width_mult, norm=config.norm,
                      depth=config.depth).to(device)
    initialize_weights(model)
    if config.uses_p2_loss:
        # P2: variant loss for training; the validation loss stays the published
        # CEDiceLoss so learning curves remain comparable across variants.
        criterion = build_p2_loss(config).to(device)
        val_criterion = CEDiceLoss(ce_weight=config.ce_weight, weight=None)
        print("[p2] loss: " + ", ".join(f"{k}={getattr(config, k)}" for k in P2_FIELDS))
    else:
        criterion = CEDiceLoss(ce_weight=config.ce_weight, weight=None)  # equal weights, as originals
        val_criterion = criterion
        if config.mask_downsample != "nearest":
            er = (f" (mask_erode_px={config.mask_erode_px}, mask_erode_kernel={config.mask_erode_kernel})"
                  if config.mask_downsample == "erode" else "")
            print(f"[p2] mask_downsample={config.mask_downsample}{er} with the published loss")
    optimizer = optim.Adam(model.parameters(), lr=config.lr, betas=(0.9, 0.999), eps=1e-7)
    scheduler = None
    if config.lr_schedule == "cosine":
        # Stage 1 C3: cosine decay from config.lr to ~0 over n_epochs (stepped
        # once per epoch). "constant" leaves the original behavior untouched.
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.n_epochs)
    print(f"params={count_parameters(model):,} | width={config.width_mult} | depth={config.depth} | "
          f"norm={config.norm} | photo_aug={config.photo_aug} | "
          f"lr_schedule={config.lr_schedule} | "
          f"ce/dice={config.ce_weight}/{1-config.ce_weight}")
    if accum != 1 or uint8_tiles:
        print(f"[tiles] img_size={config.img_size} | storage={config.tile_storage} | "
              f"batch {config.batch_size} x accum {accum} = {config.batch_size * accum} tiles per step")

    extras_train_t = [torch.from_numpy(np.ascontiguousarray(e)) for e in extras_train]
    del extras_train
    train_ds = TensorDataset(X_train_t, y_train_t, *extras_train_t)
    if config.photo_aug == "rgb":
        if config.channels in (4, 7):
            # Stage 1 Candidate 2: per-sample photometric jitter on the color
            # channels only (alpha + normals untouched). Wraps ONLY the train
            # split; validation and inference always see clean data.
            train_ds = PhotometricAugment(train_ds)
            print("[photo_aug] on-the-fly RGB jitter active (train split only)")
        else:
            print("[photo_aug] 3ch has no color channels -> no-op (trains as baseline)")
    if config.use_weighted_sampler:
        # Step 3 oversampling: tiles containing quarry (class 3) get sampler_weight,
        # all others 1.0; drawn WITH replacement. num_samples == #train tiles keeps
        # epoch length (and thus step count) identical to the base run. No explicit
        # generator is passed, so the sampler shares the global RNG seeded in
        # _set_seed -- exactly like the shuffle=True path it replaces.
        weights, n_pos, n_tot = make_quarry_oversampling_weights(
            y_train, config.sampler_weight)
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights), replacement=True)
        exposure = (n_pos * config.sampler_weight) / (
            n_pos * config.sampler_weight + (n_tot - n_pos))
        print(f"[oversampling] quarry tiles {n_pos}/{n_tot} "
              f"(natural {n_pos / n_tot:.1%}) | weight={config.sampler_weight} "
              f"-> expected sampled exposure ~{exposure:.1%}")
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                                  shuffle=True)  # no own generator (as originals): global RNG from _set_seed
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t),
                            batch_size=config.batch_size, shuffle=False)

    history = {k: [] for k in ("loss", "val_loss", "accuracy", "val_accuracy",
                               "iou_metric", "val_iou_metric", "lr")}

    # Stage 1 C3: track the best-val-IoU epoch and keep a CPU copy of its
    # weights; saved alongside the final checkpoint as model_best.pth. The
    # paper convention (final-epoch checkpoint) is unchanged — this is
    # instrumentation, evaluated separately via checkpoint_filename.
    best_val_iou, best_epoch, best_state = float("-inf"), -1, None

    # Probe C (08.12.2026): train on from the source run (see module docstring)
    start_epoch = 0
    if resume is not None:
        start_epoch, history, (best_val_iou, best_epoch, best_state) = _load_resume(
            resume, model, optimizer, history)
        _set_seed(config.seed + start_epoch)  # new shuffle/dropout stream for the added epochs
        print(f"[resume] from {resume['ckpt']} at epoch {start_epoch} -> {config.n_epochs} "
              f"| best so far: epoch {best_epoch}, val IoU {best_val_iou:.4f}")

    # Gradient accumulation (series C): groups of `accum` consecutive batches.
    # Batch sizes are fixed (drop_last=False): batch_size each, the last one the
    # rest; a group's tile count scales its batch losses. accum=1 -> as before.
    n_batches = len(train_loader)
    n_tiles = len(train_ds)
    sizes = [config.batch_size] * (n_batches - 1) + [n_tiles - config.batch_size * (n_batches - 1)]
    group_tiles = [sum(sizes[g:g + accum]) for g in range(0, n_batches, accum)]
    n_groups = len(group_tiles)

    print(f"Starting training at {datetime.now():%Y-%m-%d %H:%M:%S}")
    for epoch in range(start_epoch, config.n_epochs):
        model.train()
        tr_loss = tr_correct = tr_total = tr_iou = 0.0
        it = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.n_epochs}") if epoch % 10 == 0 else train_loader
        for bi, batch in enumerate(it):
            data, target = prep(batch[0], batch[1])
            if bi % accum == 0:
                optimizer.zero_grad()
            output = model(data)
            if extra_names:
                kw = {n: b.to(device) for n, b in zip(extra_names, batch[2:])}
                loss = criterion(output, target, **kw)
            else:
                loss = criterion(output, target)
            loss_v = loss.item()
            if not math.isfinite(loss_v):
                raise FloatingPointError(
                    f"training loss is not finite ({loss_v}) in epoch {epoch + 1}/{config.n_epochs}, "
                    f"batch {bi + 1}/{n_batches} -> run stopped, no checkpoint written")
            if accum == 1:
                loss.backward()
            else:
                share = data.shape[0] / group_tiles[bi // accum]
                (loss * share).backward()
                loss_v = loss_v * share
            if (bi + 1) % accum == 0 or bi + 1 == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            tr_loss += loss_v
            _, predicted = torch.max(output.data, 1)
            tr_total += target.numel()
            tr_correct += (predicted == target).sum().item()
            with torch.no_grad():
                tr_iou += calculate_iou(output, target, n_classes)

        model.eval()
        v_loss = v_correct = v_total = v_iou = 0.0
        with torch.no_grad():
            for vx, vy in val_loader:
                data, target = prep(vx, vy)
                output = model(data)
                v_loss += val_criterion(output, target).item()
                _, predicted = torch.max(output.data, 1)
                v_total += target.numel()
                v_correct += (predicted == target).sum().item()
                v_iou += calculate_iou(output, target, n_classes)

        history["loss"].append(tr_loss / n_groups)  # n_groups == len(train_loader) when accum == 1
        history["val_loss"].append(v_loss / len(val_loader))
        history["accuracy"].append(tr_correct / tr_total)
        history["val_accuracy"].append(v_correct / v_total)
        history["iou_metric"].append(tr_iou / len(train_loader))
        history["val_iou_metric"].append(v_iou / len(val_loader))
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if history["val_iou_metric"][-1] > best_val_iou:
            best_val_iou = history["val_iou_metric"][-1]
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

        if scheduler is not None:
            scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"[{epoch+1}/{config.n_epochs}] "
                  f"loss {history['loss'][-1]:.4f}->{history['val_loss'][-1]:.4f} | "
                  f"iou {history['iou_metric'][-1]:.4f}->{history['val_iou_metric'][-1]:.4f}")

    # ---- save checkpoint + provenance ------------------------------------
    os.makedirs(paths.checkpoint_dir(config), exist_ok=True)
    common = {
        "n_classes": n_classes,
        "class_names": CLASS_NAMES,
        "class_colors": CLASS_COLORS_RGB,
        "img_channels": img_channels,
        "width_mult": config.width_mult,
        "depth": config.depth,  # 17.12.2026; older checkpoints have no field = 4
        "norm": config.norm,
        "photo_aug": config.photo_aug,
        "lr_schedule": config.lr_schedule,
        "seed": config.seed,
        "run_number": config.run_number,
        "best_epoch": best_epoch,
        "best_val_iou": best_val_iou,
        "p2": {k: getattr(config, k) for k in P2_FIELDS},
        # series C (01.12.2026): the resolution and batch recipe the weights belong to
        "img_size": config.img_size,
        "model_size": list(config.model_size),
        "batch_size": config.batch_size,
        "accum_steps": accum,
        "tile_storage": getattr(config, "tile_storage", "float32"),
    }
    if resume is not None:  # probe C: provenance of a run trained on from another
        common["resume"] = {"experiment": config.resume_from, "checkpoint": resume["ckpt"],
                            "start_epoch": start_epoch}
    torch.save({
        "epoch": config.n_epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": history["loss"][-1],
        "history": history,
        "selection": "final_epoch",
        **common,
    }, ckpt_path)
    # best-val companion (same schema; loadable via checkpoint_filename)
    best_path = os.path.join(paths.checkpoint_dir(config), "model_best.pth")
    torch.save({
        "epoch": best_epoch,
        "model_state_dict": best_state,
        "history": history,
        "selection": "best_val",
        **common,
    }, best_path)
    config.to_json(paths.config_json_path(config))
    print(f"saved checkpoint -> {ckpt_path}")
    print(f"saved best-val   -> {best_path} (epoch {best_epoch}, val IoU {best_val_iou:.4f})")
    print(f"saved config.json -> {paths.config_json_path(config)}")

    return {"status": "trained", "checkpoint": ckpt_path,
            "final_val_iou": history["val_iou_metric"][-1]}
