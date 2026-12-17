from dataclasses import dataclass, field
from zipfile import BadZipFile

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
    errors: tuple[str, ...] = field(default_factory=tuple)


@st.cache_data(show_spinner=False)
def load_data() -> DataBundle:
    errors: list[str] = []
    tensor: np.ndarray | None = None
    adjacency: np.ndarray | None = None
    edges = pd.DataFrame(columns=["from", "to", "cost"])

    try:
        with np.load(PEMS08_FILE, allow_pickle=False) as archive:
            if "data" not in archive.files:
                raise ValueError("The archive does not contain a 'data' array.")
            loaded = np.asarray(archive["data"], dtype=np.float32)
        if (
            loaded.ndim != 3
            or loaded.shape[1] != EXPECTED_SENSOR_COUNT
            or loaded.shape[2] < 3
        ):
            raise ValueError(
                f"Expected data shaped (time, {EXPECTED_SENSOR_COUNT}, 3), "
                f"got {loaded.shape}."
            )
        tensor = loaded
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        errors.append(f"Could not load PeMSD8 data from {PEMS08_FILE}: {error}")

    try:
        loaded_adjacency = np.load(ADJACENCY_FILE, allow_pickle=False)
        expected_shape = (EXPECTED_SENSOR_COUNT, EXPECTED_SENSOR_COUNT)
        if loaded_adjacency.shape != expected_shape:
            raise ValueError(
                f"Expected adjacency shaped {expected_shape}, got {loaded_adjacency.shape}."
            )
        if not np.isfinite(loaded_adjacency).all():
            raise ValueError("Adjacency contains non-finite values.")
        adjacency = loaded_adjacency
    except (OSError, ValueError) as error:
        errors.append(f"Could not load sensor adjacency from {ADJACENCY_FILE}: {error}")

    try:
        loaded_edges = pd.read_csv(DISTANCE_FILE)
        loaded_edges.columns = [str(column).strip().lower() for column in loaded_edges.columns]
        required_columns = {"from", "to", "cost"}
        if not required_columns.issubset(loaded_edges.columns):
            raise ValueError(
                f"Expected columns {sorted(required_columns)}, "
                f"got {list(loaded_edges.columns)}."
            )
        loaded_edges = loaded_edges.loc[:, ["from", "to", "cost"]].copy()
        for column in ("from", "to", "cost"):
            loaded_edges[column] = pd.to_numeric(loaded_edges[column], errors="raise")
        node_ids = loaded_edges[["from", "to"]].to_numpy()
        if (
            not np.isfinite(loaded_edges["cost"].to_numpy()).all()
            or (node_ids < 0).any()
            or (node_ids >= EXPECTED_SENSOR_COUNT).any()
        ):
            raise ValueError("Edge values must be finite and sensor IDs must be in range.")
        edges = loaded_edges
    except (OSError, ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        errors.append(f"Could not load sensor distance edges from {DISTANCE_FILE}: {error}")

    return DataBundle(tensor=tensor, adjacency=adjacency, edges=edges, errors=tuple(errors))
