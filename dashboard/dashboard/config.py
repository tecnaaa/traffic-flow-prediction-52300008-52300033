from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_REPORT_FILE = Path(__file__).resolve().parent / "data" / "pems08_report_metrics.json"
PEMS08_FILE = REPO_ROOT / "data" / "raw" / "PEMS08" / "pems08.npz"
DISTANCE_FILE = REPO_ROOT / "data" / "raw" / "PEMS08" / "distance.csv"
ADJACENCY_FILE = REPO_ROOT / "data" / "processed" / "PEMS08" / "adjacency.npy"

MODEL_OPTIONS = (
    "STGCN (nhóm tự cài đặt)",
    "Graph WaveNet",
    "AGCRN",
    "STGODE",
    "STAEformer",
)

CHANNEL_NAMES = ("Flow", "Occupancy", "Speed")
SAMPLE_MINUTES = 5
EXPECTED_SENSOR_COUNT = 170
