"""
Configuration schema for the AppearanceMeetsGeometry orchestration pipeline.

A single RunConfig dataclass carries everything one run needs: which variant,
which run number, the seed, all input paths, and all hyper-parameters. Every
output path is *derived* from the run_id (see paths.py), so nothing is ever
hard-coded and runs can never silently overwrite each other.

FIELD STATUS
------------
Fields are labelled by which review step first needs them:

  LIVE (Step 1, the tilt-corrected normal-map rerun):
    channels, run_number, seed, n_epochs, batch_size, lr,
    experiment_name, experiments_root, all dataset/test paths,
    model_size, window_size, stride, roi_operation, kernel_radius

  LIVE-with-reproducing-default (implemented now, defaulted to reproduce the
  original behavior exactly; later steps just change the value):
    width_mult           -> "base"  (Step 2 sweeps slim/base/wide)
    ce_weight            -> 0.5     (Step 3 shifts the CE/Dice ratio)
    use_weighted_sampler -> False   (Step 3: quarry patch oversampling)
    sampler_weight       -> 3.0     (Step 3: weight for quarry-containing tiles)
    train_fraction       -> 1.0     (Step 4 reduces training data 100/75/50/25%)
    checkpoint_experiment-> ""      (Stage 0 stress test: read checkpoints from
                                     another experiment; "" = this experiment,
                                     reproducing the original behavior)
    norm                 -> "none"  (Stage 1: normalization inside DoubleConv;
                                     "groupnorm" inserts GroupNorm(8) after each
                                     conv. "none" reproduces the original
                                     architecture byte-identically)
    photo_aug            -> "none"  (Stage 1: on-the-fly photometric jitter on
                                     the COLOR channels of training tiles only;
                                     "rgb" enables it (no-op for 3ch). "none"
                                     reproduces the original training exactly)
    lr_schedule          -> "constant" (Stage 1 C3: "cosine" adds cosine decay
                                     of the LR to ~0 over n_epochs. "constant"
                                     reproduces the original training exactly)
    checkpoint_filename  -> "model.pth" (which checkpoint file to LOAD for
                                     segmentation; "model_best.pth" evaluates
                                     the best-val checkpoint written alongside)

  P2 gap/joint experiments (branch p2-fugen, Nov 2026), all defaulted to the
  published recipe: mask_downsample, bg_ce_weight, pixel_loss, focal_gamma,
  weight_map, wmap_w0, wmap_sigma, region_loss, tversky_stone_fp,
  cldice_lambda, cldice_iters, cldice_roi_radius_px, cldice_scale (see p2_losses.py).
  P2 series C (01.12.2026, factor 1280 -> 1024), both defaulted to the published
  recipe: accum_steps (gradient accumulation), tile_storage (training tiles kept
  as uint8 in RAM); see train.py.
  P2 probe C (08.12.2026): resume_from -> "" (train on from the checkpoint of
  the same run in another experiment: weights, Adam state and history; ""
  trains from scratch exactly as before); see train.py.
  P2 series E (14.12.2026, erosion instead of "gap wins"): mask_downsample="erode"
  with mask_erode_px -> 1 and mask_erode_kernel -> "square"; both act only with
  mask_downsample="erode" (otherwise they must stay at their defaults); see
  data.downsample_mask.
  Depth (17.12.2026): depth -> 4 down steps (published U-Net). depth=5 adds one
  more down/up step with twice the channels, so the receptive field doubles
  (252 -> 508 cells); see model.MultiUNet.

  RESERVED (key present + validated, logic intentionally NOT implemented yet;
  setting them raises a clear error so they can't be used by accident):
    eval_type            -> "roi" (Step 5 adds "gap"/"stone_detection"/"basic")
"""

from dataclasses import dataclass, field, asdict
from typing import List, Tuple
import json
import os


@dataclass
class RunConfig:
    # ---- variant / run identity (LIVE) ------------------------------------
    channels: int                      # 3, 4, or 7
    run_number: int                    # 1..n_runs
    experiment_name: str               # e.g. "v2_yaw_corrected"
    experiments_root: str              # absolute path to the experiments/ root

    # ---- training data (LIVE) ---------------------------------------------
    # 3ch ignores ortho_dir; 4ch ignores normalmap_dir; 7ch uses both.
    ortho_dir: str = ""
    normalmap_dir: str = ""
    mask_dir: str = ""

    # ---- test walls (LIVE) ------------------------------------------------
    test_ortho_dir: str = ""
    test_normalmap_dir: str = ""
    test_mask_dir: str = ""
    walls: List[str] = field(default_factory=lambda: ["wall1", "wall2", "wall3", "wall4"])
    # Filenames for each wall are built from these patterns ({wall} is substituted).
    # Defaults match the existing repo naming (note the GT mask reuses the ortho name).
    ortho_pattern: str = "{wall}_png-ortho.png"
    normalmap_pattern: str = "{wall}_DEM_normalmap.png"
    mask_pattern: str = "{wall}_png-ortho.png"

    # ---- training hyper-parameters (LIVE) ---------------------------------
    seed: int = 42
    n_epochs: int = 300
    batch_size: int = 16
    lr: float = 1e-4
    img_size: int = 512

    # ---- segmentation params (LIVE) ---------------------------------------
    model_size: Tuple[int, int] = (512, 512)
    window_size: Tuple[int, int] = (1280, 1280)
    stride: int = 960

    # ---- ROI evaluation params (LIVE) -------------------------------------
    roi_operation: str = "closing"     # "closing" or "dilation"
    kernel_radius: int = 45

    # ---- LIVE-with-reproducing-default ------------------------------------
    width_mult: str = "base"           # Step 2
    ce_weight: float = 0.5             # Step 3; dice weight = 1 - ce_weight
    use_weighted_sampler: bool = False # Step 3: oversample quarry-containing tiles
    sampler_weight: float = 3.0        # Step 3: weight for quarry tiles (1.0 = off)
    train_fraction: float = 1.0        # Step 4
    checkpoint_experiment: str = ""    # Stage 0 stress: checkpoint source ("" = own experiment)
    norm: str = "none"                 # Stage 1: "none" or "groupnorm" (DoubleConv normalization)
    photo_aug: str = "none"            # Stage 1: "none" or "rgb" (train-time color jitter)
    lr_schedule: str = "constant"      # Stage 1 C3: "constant" or "cosine"
    checkpoint_filename: str = "model.pth"  # which checkpoint to load at inference

    # ---- P2 gap/joint experiments (Nov 2026), branch p2-fugen ---------------
    # Every default reproduces the published recipe; train.py only switches to
    # the P2 loss (p2_losses.P2Loss) when one of these differs from its default.
    mask_downsample: str = "nearest"   # "nearest" (paper) | "gap_wins": a target cell is
                                       # background as soon as any source pixel it touches is |
                                       # "erode" (14.12.2026): stones eroded at full resolution,
                                       # then nearest (see mask_erode_px / mask_erode_kernel)
    mask_erode_px: int = 1             # erosion passes (source pixels); only with "erode"
    mask_erode_kernel: str = "square"  # "square" (3x3, 8-neighbours) | "cross" (3x3, 4-neighbours)
    bg_ce_weight: float = 1.0          # CE class weight of Background (stones stay 1.0)
    pixel_loss: str = "ce"             # "ce" (paper) | "focal"
    focal_gamma: float = 2.0
    weight_map: bool = False           # U-Net border weight map (Ronneberger et al. 2015)
    wmap_w0: float = 10.0
    wmap_sigma: float = 5.0            # in target cells (img_size grid)
    region_loss: str = "dice"          # "dice" (paper) | "tversky" | "dice+cldice"
    tversky_stone_fp: float = 0.7      # Tversky weight of "stone on a gap" (bg mirrored: 0.3)
    cldice_lambda: float = 0.5         # share of clDice inside the region term
    cldice_iters: int = 5              # soft-skeleton iterations
    cldice_roi_radius_px: int = 45     # ROI closing radius at full resolution (as evaluation)
    cldice_scale: float = 1.0          # factor on the clDice term only; the Dice share
                                       # (1 - cldice_lambda) stays. 1.0 = as on 20.11.2026 (30.11.2026)
    # Series C (01.12.2026): img_size 1024 needs batch 4 on the GPU and a lighter loader.
    accum_steps: int = 1               # optimizer step after this many DataLoader batches;
                                       # effective batch = batch_size * accum_steps (1 = paper)
    tile_storage: str = "float32"      # "float32" (paper: tiles held as float32 / 255) |
                                       # "uint8": tiles stay uint8 in RAM, / 255 per batch
    # Probe C (08.12.2026): train on from <experiments_root>/<resume_from>/checkpoints/<run_id>/
    # model.pth (same run, same recipe) up to n_epochs; "" = from scratch (paper).
    resume_from: str = ""

    # Depth (17.12.2026): number of down steps of the U-Net; 4 = paper.
    depth: int = 4

    # ---- RESERVED (not implemented yet) -----------------------------------
    eval_type: str = "roi"              # Step 5

    # -----------------------------------------------------------------------
    def __post_init__(self):
        self.validate()

    def validate(self):
        if self.channels not in (3, 4, 7):
            raise ValueError(f"channels must be 3, 4, or 7; got {self.channels}")
        if self.run_number < 1:
            raise ValueError(f"run_number must be >= 1; got {self.run_number}")
        if self.width_mult not in ("slim", "base", "wide"):
            raise ValueError(f"width_mult must be slim/base/wide; got {self.width_mult!r}")
        if not (0.0 <= self.ce_weight <= 1.0):
            raise ValueError(f"ce_weight must be in [0,1]; got {self.ce_weight}")
        if not (0.0 < self.train_fraction <= 1.0):
            raise ValueError(f"train_fraction must be in (0,1]; got {self.train_fraction}")
        if self.roi_operation not in ("closing", "dilation"):
            raise ValueError(f"roi_operation must be closing/dilation; got {self.roi_operation!r}")
        if self.sampler_weight <= 0:
            raise ValueError(f"sampler_weight must be > 0; got {self.sampler_weight}")
        if self.norm not in ("none", "groupnorm"):
            raise ValueError(f"norm must be none/groupnorm; got {self.norm!r}")
        if self.photo_aug not in ("none", "rgb"):
            raise ValueError(f"photo_aug must be none/rgb; got {self.photo_aug!r}")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be constant/cosine; got {self.lr_schedule!r}")
        if not self.checkpoint_filename or not self.checkpoint_filename.endswith(".pth"):
            raise ValueError(f"checkpoint_filename must be a .pth name; got {self.checkpoint_filename!r}")
        # P2 fields
        if self.mask_downsample not in ("nearest", "gap_wins", "erode"):
            raise ValueError(f"mask_downsample must be nearest/gap_wins/erode; got {self.mask_downsample!r}")
        if isinstance(self.mask_erode_px, bool) or not isinstance(self.mask_erode_px, int) \
                or self.mask_erode_px < 1:
            raise ValueError(f"mask_erode_px must be an int >= 1; got {self.mask_erode_px!r}")
        if self.mask_erode_kernel not in ("square", "cross"):
            raise ValueError(f"mask_erode_kernel must be square/cross; got {self.mask_erode_kernel!r}")
        if self.mask_downsample != "erode" and (self.mask_erode_px != 1 or self.mask_erode_kernel != "square"):
            raise ValueError("mask_erode_px / mask_erode_kernel only act with mask_downsample='erode'; "
                             f"got mask_downsample={self.mask_downsample!r}")
        if self.bg_ce_weight <= 0:
            raise ValueError(f"bg_ce_weight must be > 0; got {self.bg_ce_weight}")
        if self.pixel_loss not in ("ce", "focal"):
            raise ValueError(f"pixel_loss must be ce/focal; got {self.pixel_loss!r}")
        if self.region_loss not in ("dice", "tversky", "dice+cldice"):
            raise ValueError(f"region_loss must be dice/tversky/dice+cldice; got {self.region_loss!r}")
        if not (0.0 < self.tversky_stone_fp < 1.0):
            raise ValueError(f"tversky_stone_fp must be in (0,1); got {self.tversky_stone_fp}")
        if not (0.0 <= self.cldice_lambda <= 1.0):
            raise ValueError(f"cldice_lambda must be in [0,1]; got {self.cldice_lambda}")
        if self.wmap_w0 < 0 or self.wmap_sigma <= 0 or self.focal_gamma < 0 or self.cldice_iters < 1:
            raise ValueError("wmap_w0 >= 0, wmap_sigma > 0, focal_gamma >= 0, cldice_iters >= 1 required")
        if not self.cldice_scale > 0:
            raise ValueError(f"cldice_scale must be > 0; got {self.cldice_scale}")
        if self.cldice_scale != 1.0 and self.region_loss != "dice+cldice":
            raise ValueError("cldice_scale only acts with region_loss='dice+cldice'; "
                             f"got region_loss={self.region_loss!r}")
        if isinstance(self.accum_steps, bool) or not isinstance(self.accum_steps, int) \
                or self.accum_steps < 1:
            raise ValueError(f"accum_steps must be an int >= 1; got {self.accum_steps!r}")
        if self.tile_storage not in ("float32", "uint8"):
            raise ValueError(f"tile_storage must be float32/uint8; got {self.tile_storage!r}")
        if not isinstance(self.resume_from, str):
            raise ValueError(f"resume_from must be an experiment name (str); got {self.resume_from!r}")
        if self.resume_from and self.resume_from == self.experiment_name:
            raise ValueError("resume_from must name another experiment than experiment_name")
        if isinstance(self.depth, bool) or self.depth not in (4, 5):
            raise ValueError(f"depth must be 4 (paper) or 5; got {self.depth!r}")
        if self.depth != 4:
            sizes = (self.img_size, *self.model_size)
            if any(int(n) % 2 ** self.depth for n in sizes):
                raise ValueError(f"depth={self.depth} needs img_size/model_size divisible by "
                                 f"{2 ** self.depth}; got {sizes}")
        # Reserved-feature guards: fail loudly rather than silently misbehave.
        if self.eval_type != "roi":
            raise NotImplementedError(
                f"eval_type={self.eval_type!r} is reserved for Step 5 (full statistics "
                "rerun). Only 'roi' is implemented. Leave it as 'roi' for now."
            )

    # ---- convenience ------------------------------------------------------
    @property
    def n_classes(self) -> int:
        return 4

    @property
    def uses_p2_loss(self) -> bool:
        """True iff any P2 loss option differs from the published recipe."""
        return (self.bg_ce_weight != 1.0 or self.pixel_loss != "ce"
                or self.weight_map or self.region_loss != "dice")

    def to_json(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, default=list)

    @classmethod
    def from_json(cls, path: str) -> "RunConfig":
        with open(path) as f:
            d = json.load(f)
        # tuples come back as lists from JSON
        for k in ("model_size", "window_size"):
            if k in d and isinstance(d[k], list):
                d[k] = tuple(d[k])
        return cls(**d)


def make_run_id(config: RunConfig) -> str:
    """
    Derive the parseable run_id from the config.

    Step 1 uses the brief's scheme: "{channels}ch_run{N}".

    Later steps add axes by extending this function (the components are kept
    explicit and ordered so the names stay readable and stable):
      Step 2: prepend width      -> "{width}_{channels}ch_run{N}"  (when != base)
      Step 3: (no run_id change) oversampling/loss variants are isolated by a
              distinct experiment_name; full provenance lives in config.json
      Step 4: append "_frac{pct}" (when train_fraction != 1.0)
      Stage 1: (no run_id change) recipe variants (norm, ...) are isolated by a
              distinct experiment_name, exactly like Step 3
    Only the non-default axes are encoded, so Step-1 ids stay clean.
    """
    parts = []
    if config.width_mult != "base":          # dormant until Step 2
        parts.append(config.width_mult)
    parts.append(f"{config.channels}ch")
    if config.train_fraction != 1.0:         # dormant until Step 4
        parts.append(f"frac{int(round(config.train_fraction * 100))}")
    parts.append(f"run{config.run_number}")
    return "_".join(parts)
