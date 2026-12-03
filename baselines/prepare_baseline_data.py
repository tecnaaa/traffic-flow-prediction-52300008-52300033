#!/usr/bin/env python3
"""
prepare_baseline_data.py
========================

Convert one shared copy of the PeMSD8 benchmark into the input formats that
the official baseline repositories expect, so that every model is trained and
evaluated on exactly the same data and the same chronological split.

Why this script exists
----------------------
The baseline repositories (AGCRN, Graph WaveNet, ...) read data in different
layouts. Rather than modifying any model code, we only re-package the SAME raw
array. This keeps every baseline an unmodified, official implementation.

Source data
-----------
``STAEformer/data/PEMS08/data.npz`` with key ``data`` of shape ``(T, N, 3)``:

    channel 0 : traffic flow (vehicles / 5 min)
    channel 1 : time of day, fraction of the day in [0, 1)
    channel 2 : day of week, integer in [0, 6]

    T = 17856 time steps (62 days x 288 steps/day), N = 170 sensors.

Outputs
-------
1. AGCRN       ->  AGCRN/data/PeMSD8/pems08.npz
                   key ``data``, shape (T, N, 1). AGCRN builds windows and
                   splits (6:2:2) internally, so only the flow channel is needed.

2. Graph WaveNet -> Graph-WaveNet/data/PEMS08/{train,val,test}.npz
                   keys ``x`` (S, 12, N, C) and ``y`` (S, 12, N, C), with
                   C = 2 (flow, time of day) or 3 with ``--add-dow``.
                   Graph-WaveNet/data/sensor_graph/adj_pems08.pkl
                   pickle ``[sensor_ids, sensor_id_to_ind, adj_mx]``.

3. A JSON manifest recording the SHA-256 of the source file, array shapes and
   split sizes, for reproducibility.

Split protocol
--------------
Chronological, no shuffling, input window 12 steps (1 h) -> output window
12 steps (1 h). Split sizes follow the 6:2:2 protocol used by STAEformer. If
``index.npz`` is found next to ``data.npz`` its sizes are used as the
authority; otherwise sizes are computed with the same rounding rule.

Usage (any working directory; paths default to the script's folder)
-------------------------------------------------------------------
    python prepare_baseline_data.py
    python prepare_baseline_data.py --adj path/to/physical_adj_matrix.npy
    python prepare_baseline_data.py --skip-agcrn --add-dow --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

LOG = logging.getLogger("prepare_baseline_data")

# All default paths are resolved relative to this script's folder (``baselines``),
# so the script works no matter which directory it is launched from.
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.resolve()

# Forecasting protocol shared by all models in this study.
IN_STEPS = 12   # 12 x 5 min = 60 min of history
OUT_STEPS = 12  # 12 x 5 min = 60 min of forecast
TRAIN_RATIO, VAL_RATIO = 0.6, 0.2  # test ratio is the remainder (0.2)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def project_path(path: Path) -> str:
    """Return repository-relative paths in the manifest when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file (used for reproducibility)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def load_source(path: Path) -> np.ndarray:
    """Load and validate the raw (T, N, C) array from ``data.npz``."""
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")
    with np.load(path) as archive:
        if "data" not in archive.files:
            raise KeyError(f"Key 'data' missing in {path}; found {archive.files}")
        array = archive["data"]
    if array.ndim != 3 or array.shape[2] < 2:
        raise ValueError(f"Expected shape (T, N, C>=2), got {array.shape}")
    LOG.info("Loaded source %s with shape %s", path, array.shape)
    return array


def split_sizes(num_samples: int, index_path: Optional[Path]) -> Dict[str, int]:
    """Return {train, val, test} sample counts.

    Uses ``index.npz`` when available (authoritative), otherwise the rounding
    rule that reproduces the STAEformer split (10700 / 3567 / 3566 for PeMSD8).
    """
    rule_train = round(num_samples * TRAIN_RATIO)
    rule_val = round(num_samples * VAL_RATIO)
    rule = {
        "train": rule_train,
        "val": rule_val,
        "test": num_samples - rule_train - rule_val,
    }
    if index_path is not None and index_path.is_file():
        with np.load(index_path) as idx:
            sizes = {k: int(idx[k].shape[0]) for k in ("train", "val", "test")}
        if sum(sizes.values()) != num_samples:
            raise ValueError(
                f"index.npz sizes {sizes} do not sum to {num_samples} windows"
            )
        if sizes != rule:
            LOG.warning("index.npz sizes %s differ from rounding rule %s", sizes, rule)
        return sizes
    LOG.info("index.npz not found; using rounding rule %s", rule)
    return rule


def make_windows(series: np.ndarray, start: int, stop: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build sliding windows for sample start indices in ``[start, stop)``.

    Args:
        series: array of shape (T, N, C).
        start, stop: first (inclusive) and last (exclusive) window start index.

    Returns:
        x of shape (S, IN_STEPS, N, C) and y of shape (S, OUT_STEPS, N, C),
        where window ``i`` uses steps ``i .. i+11`` as input and
        ``i+12 .. i+23`` as target.
    """
    starts = np.arange(start, stop)[:, None]
    x = series[starts + np.arange(IN_STEPS)]
    y = series[starts + IN_STEPS + np.arange(OUT_STEPS)]
    return x, y


def guard_overwrite(path: Path, force: bool) -> None:
    """Refuse to overwrite an existing file unless ``--force`` is given."""
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists. Use --force to overwrite.")


# --------------------------------------------------------------------------- #
# Exporters
# --------------------------------------------------------------------------- #
def export_agcrn(raw: np.ndarray, out_dir: Path, force: bool) -> dict:
    """Write the flow channel only, as expected by AGCRN's ``load_dataset.py``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "pems08.npz"
    guard_overwrite(target, force)
    flow = raw[..., 0:1]
    np.savez(target, data=flow)
    LOG.info("AGCRN: wrote %s with shape %s", target, flow.shape)
    return {"path": project_path(target), "shape": list(flow.shape)}


def export_graph_wavenet(
    raw: np.ndarray,
    out_dir: Path,
    sizes: Dict[str, int],
    add_dow: bool,
    force: bool,
) -> dict:
    """Write train/val/test windows in Graph WaveNet's ``.npz`` layout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    channels = [0, 1, 2] if add_dow else [0, 1]
    series = raw[..., channels].astype(np.float32)

    bounds = {}
    cursor = 0
    for name in ("train", "val", "test"):
        bounds[name] = (cursor, cursor + sizes[name])
        cursor += sizes[name]

    report = {}
    for name, (start, stop) in bounds.items():
        target = out_dir / f"{name}.npz"
        guard_overwrite(target, force)
        x, y = make_windows(series, start, stop)
        np.savez_compressed(target, x=x, y=y)
        LOG.info("Graph WaveNet %-5s x=%s y=%s", name, x.shape, y.shape)
        report[name] = {"x": list(x.shape), "y": list(y.shape)}
    return report


def export_adjacency(adj_path: Path, out_dir: Path, force: bool) -> dict:
    """Write the adjacency in Graph WaveNet's pickle layout.

    The matrix is stored as-is (unnormalised); Graph WaveNet applies its own
    normalisation according to ``--adjtype``.
    """
    adj = np.load(adj_path).astype(np.float32)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"Adjacency must be square, got {adj.shape}")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "adj_pems08.pkl"
    guard_overwrite(target, force)
    sensor_ids = [str(i) for i in range(adj.shape[0])]
    id_to_index = {sid: i for i, sid in enumerate(sensor_ids)}
    with target.open("wb") as handle:
        pickle.dump([sensor_ids, id_to_index, adj], handle, protocol=2)
    LOG.info("Adjacency: wrote %s with shape %s", target, adj.shape)
    return {
        "path": project_path(target),
        "source": project_path(adj_path),
        "shape": list(adj.shape),
    }


def find_default_adjacency() -> Optional[Path]:
    """Return the prepared PeMSD8 adjacency when it exists."""
    candidate = BASE_DIR.parent / "data" / "processed" / "PEMS08" / "adjacency.npy"
    return candidate if candidate.is_file() else None


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-package PeMSD8 for the official baseline repositories."
    )
    parser.add_argument("--source", type=Path,
                        default=BASE_DIR / "STAEformer/data/PEMS08/data.npz",
                        help="Raw (T, N, 3) PeMSD8 array.")
    parser.add_argument("--index", type=Path, default=None,
                        help="Optional index.npz (default: next to --source).")
    parser.add_argument("--agcrn-dir", type=Path, default=BASE_DIR / "AGCRN/data/PeMSD8")
    parser.add_argument("--gwn-dir", type=Path, default=BASE_DIR / "Graph-WaveNet/data/PEMS08")
    parser.add_argument("--gwn-adj-dir", type=Path,
                        default=BASE_DIR / "Graph-WaveNet/data/sensor_graph")
    parser.add_argument("--adj", type=Path, default=None,
                        help="Physical adjacency .npy (default: auto-detect).")
    parser.add_argument("--manifest", type=Path,
                        default=BASE_DIR / "prepare_baseline_data_manifest.json")
    parser.add_argument("--add-dow", action="store_true",
                        help="Add day-of-week as a third Graph WaveNet channel.")
    parser.add_argument("--skip-agcrn", action="store_true")
    parser.add_argument("--skip-gwn", action="store_true")
    parser.add_argument("--force", action="store_true", help="Overwrite outputs.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    args = parse_args(argv)

    raw = load_source(args.source)
    num_steps = raw.shape[0]
    num_windows = num_steps - IN_STEPS - OUT_STEPS + 1
    index_path = args.index or args.source.with_name("index.npz")
    sizes = split_sizes(num_windows, index_path)
    LOG.info("Windows: %d  split: %s", num_windows, sizes)

    manifest = {
        "source": project_path(args.source),
        "source_sha256": sha256_of(args.source),
        "source_shape": list(raw.shape),
        "in_steps": IN_STEPS,
        "out_steps": OUT_STEPS,
        "split_sizes": sizes,
    }

    if not args.skip_agcrn:
        manifest["agcrn"] = export_agcrn(raw, args.agcrn_dir, args.force)

    if not args.skip_gwn:
        manifest["graph_wavenet"] = export_graph_wavenet(
            raw, args.gwn_dir, sizes, args.add_dow, args.force
        )
        adj_path = args.adj or find_default_adjacency()
        if adj_path is None:
            LOG.warning("No adjacency found; pass --adj to create adj_pems08.pkl")
        else:
            manifest["graph_wavenet_adjacency"] = export_adjacency(
                adj_path, args.gwn_adj_dir, args.force
            )

    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOG.info("Manifest written to %s", args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())