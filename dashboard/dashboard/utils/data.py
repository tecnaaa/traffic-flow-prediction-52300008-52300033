from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.config import (
    ADJACENCY_FILE,
    DISTANCE_FILE,
    EXPECTED_SENSOR_COUNT,
    PEMS08_FILE,
)


@dataclass(frozen=True)
class DataBundle:
    tensor: np.ndarray | None
    adjacency: np.ndarray | None
    edges: pd.DataFrame
    errors: list[str]


def _file_stamp(path: Path) -> tuple[str, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return str(path), stat.st_mtime_ns, stat.st_size


def _read_tensor(path: Path, errors: list[str]) -> np.ndarray | None:
    if not path.is_file():
        errors.append(f"PeMSD8 tensor not found: {path}.")
        return None

    try:
        with np.load(path, allow_pickle=False) as archive:
            if "data" not in archive:
                errors.append(f"{path.name} must contain a 'data' array.")
                return None
            tensor = np.asarray(archive["data"], dtype=np.float32)
    except (OSError, ValueError, EOFError) as exc:
        errors.append(f"Could not read {path.name}: {exc}")
        return None

    if tensor.ndim != 3 or tensor.shape[1] != EXPECTED_SENSOR_COUNT or tensor.shape[2] < 3:
        errors.append(
            f"{path.name} has shape {tensor.shape}; expected (time, "
            f"{EXPECTED_SENSOR_COUNT}, 3)."
        )
        return None
    if tensor.shape[0] == 0:
        errors.append(f"{path.name} contains no time steps.")
        return None
    return tensor


def _read_edges(path: Path, errors: list[str]) -> pd.DataFrame:
    if not path.is_file():
        errors.append(f"PeMSD8 distance file not found: {path}.")
        return pd.DataFrame(columns=["from", "to", "cost"])

    try:
        edges = pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        errors.append(f"Could not read {path.name}: {exc}")
        return pd.DataFrame(columns=["from", "to", "cost"])

    required = {"from", "to", "cost"}
    missing = sorted(required.difference(edges.columns))
    if missing:
        errors.append(f"{path.name} is missing required columns: {', '.join(missing)}.")
        return pd.DataFrame(columns=["from", "to", "cost"])

    edges = edges[["from", "to", "cost"]].copy()
    for column in ("from", "to", "cost"):
        edges[column] = pd.to_numeric(edges[column], errors="coerce")
    valid = (
        edges["from"].between(0, EXPECTED_SENSOR_COUNT - 1)
        & edges["to"].between(0, EXPECTED_SENSOR_COUNT - 1)
        & edges["from"].mod(1).eq(0)
        & edges["to"].mod(1).eq(0)
        & edges["cost"].ge(0)
    )
    invalid_count = int((~valid).sum())
    if invalid_count:
        errors.append(f"{invalid_count} invalid road-distance rows in {path.name}.")
        edges = edges.loc[valid].copy()
    edges[["from", "to"]] = edges[["from", "to"]].astype(int)
    return edges


def _read_adjacency(path: Path, errors: list[str]) -> np.ndarray | None:
    if not path.is_file():
        errors.append(f"PeMSD8 adjacency not found: {path}.")
        return None
    try:
        adjacency = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    except (OSError, ValueError) as exc:
        errors.append(f"Could not read {path.name}: {exc}")
        return None
    if adjacency.shape != (EXPECTED_SENSOR_COUNT, EXPECTED_SENSOR_COUNT):
        errors.append(
            f"{path.name} has shape {adjacency.shape}; expected "
            f"({EXPECTED_SENSOR_COUNT}, {EXPECTED_SENSOR_COUNT})."
        )
        return None
    return adjacency


@st.cache_data(show_spinner=False)
def _load_data(
    tensor_stamp: tuple[str, int, int] | None,
    edges_stamp: tuple[str, int, int] | None,
    adjacency_stamp: tuple[str, int, int] | None,
) -> DataBundle:
    del tensor_stamp, edges_stamp, adjacency_stamp
    errors: list[str] = []
    tensor = _read_tensor(PEMS08_FILE, errors)
    edges = _read_edges(DISTANCE_FILE, errors)
    adjacency = _read_adjacency(ADJACENCY_FILE, errors)
    return DataBundle(tensor, adjacency, edges, errors)


def load_data() -> DataBundle:
    return _load_data(
        _file_stamp(PEMS08_FILE),
        _file_stamp(DISTANCE_FILE),
        _file_stamp(ADJACENCY_FILE),
    )


def sensor_correlation(tensor: np.ndarray, channel: int = 0) -> pd.DataFrame:
    values = pd.DataFrame(tensor[:, :, channel])
    values.columns = [f"Sensor {index}" for index in range(tensor.shape[1])]
    return values.corr(min_periods=2)
