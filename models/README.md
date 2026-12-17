# Project STGCN run guide

Run commands from the repository root. The project training entry point is
`train_stgcn.py`; it uses the flow tensor and physical adjacency prepared from
PeMSD8.

## Environment

Create the project environment and install the basic dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas
```

Install PyTorch for the machine's CPU/CUDA setup using the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/),
then activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Prepare PeMSD8

The raw files live in `data/raw/PEMS08/`. Build the flow-only input and
physical graph:

```powershell
python scripts\prepare_pems08.py --channel 0
python scripts\build_physical_graph_pems08.py
```

The output files are `data/processed/PEMS08/flow.npz` and
`data/processed/PEMS08/adjacency.npy`.

## Train and evaluate

Train with the default 12-step input, 12-step forecast, chronological split,
and seed 42:

```powershell
python train_stgcn.py --seed 42
```

Run more seeds for a repeatability check:

```powershell
foreach ($seed in 42, 43, 44) {
  python train_stgcn.py --seed $seed
}
```

Check available options with `python train_stgcn.py --help`. Test metrics are
written to `results/PEMS08/metrics/`; the best validation checkpoint is saved
to `results/PEMS08/checkpoints/`. Pass `--save-predictions` to export the
held-out forecasts to `results/PEMS08/predictions/` for the dashboard.
