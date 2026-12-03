# PeMSD8 Traffic Forecasting

This repository trains a project STGCN model and uses five reference models:
AGCRN, Graph WaveNet, PDFormer, STAEformer, and STGODE. Four model checkouts
are vendored under `baselines/`; PDFormer is documented as a pinned external
checkout. Each reference has its own environment and data format.

## Project layout

```text
data/
  raw/PEMS08/                 Original PeMSD8 tensor and road-distance edge list
  processed/PEMS08/           Flow-only tensor and physical adjacency
models/                       Project STGCN and its run guide
scripts/                      Data preparation, diagnostics, and naive baselines
baselines/                    Four checkouts, data exporter, and version record
results/PEMS08/
  checkpoints/                Local model weights (not committed)
  metrics/                    JSON results
train_stgcn.py                Main training entry point
```

## 1. Environment

Use Python 3.10 for the project code. From the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas
.\.venv\Scripts\Activate.ps1
```

Install PyTorch for your CPU/CUDA setup using the current command from the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/).
Record the environment for each experiment:

```powershell
python --version
python -m pip freeze > environment-lock.txt
```

The third-party repositories have older, sometimes conflicting requirements.
Install each model's requirements in a separate environment and retain its
upstream commit and local changes in `baselines/BASELINE_VERSIONS.txt`.

## 2. Dataset and preprocessing

The raw dataset is in `data/raw/PEMS08/`:

- `pems08.npz`: `data` array of shape `(17856, 170, 3)`, with flow,
  occupancy, and speed channels.
- `distance.csv`: sparse road-edge list for the 170 sensors.

Prepare flow-only input and the physical graph:

```powershell
python scripts\prepare_pems08.py --channel 0
python scripts\build_physical_graph_pems08.py
```

This creates:

- `data/processed/PEMS08/flow.npz` — shape `(T, 170, 1)`, flow in
  vehicles per five-minute step.
- `data/processed/PEMS08/adjacency.npy` — binary undirected road graph.

The flow tensor and adjacency are derived data and can be rebuilt with the
commands above. Keep the same channel, graph method, and source files when
reproducing a result. Verify source hashes with:

```powershell
Get-FileHash data\raw\PEMS08\pems08.npz -Algorithm SHA256
Get-FileHash data\raw\PEMS08\distance.csv -Algorithm SHA256
```

## 3. Train the project STGCN

The default paths target the prepared PeMSD8 files:

```powershell
python train_stgcn.py --seed 42
```

For environment setup, preprocessing, outputs, and other options, see the
[STGCN run guide](models/README.md).

The default protocol uses 12 input steps and predicts the next 12 steps
(one hour), chronological 60/20/20 window splits, and a scaler fitted on
training data only. It selects the best checkpoint using validation MAE, then
evaluates the test set. MAE/RMSE are in flow units; MAPE is a percentage.

Results are saved to `results/PEMS08/metrics/` and checkpoints to
`results/PEMS08/checkpoints/`. To run multiple seeds:

```powershell
foreach ($seed in 42, 43, 44) {
  python train_stgcn.py --seed $seed
}
```

Useful options:

```powershell
python train_stgcn.py --help
python scripts\data_diagnostics.py
python scripts\naive_baselines.py
```

The naive baseline metrics are also written under
`results/PEMS08/metrics/`.

## 4. Run the five reference models

### Prepare AGCRN and Graph WaveNet inputs

The exporter uses the PeMSD8 tensor and split index included with STAEformer,
then writes each repository's expected data format and the shared physical
adjacency:

```powershell
python baselines\prepare_baseline_data.py `
  --adj data\processed\PEMS08\adjacency.npy
```

Existing exports are protected from accidental overwrite. Use `--force` to
rebuild them. The generated manifest contains the source hash, shapes, and
split sizes.

### AGCRN

See the [AGCRN PeMSD8 run guide](baselines/AGCRN/readme.md).

After exporting the shared data, run from its `model` directory:

```powershell
Set-Location baselines\AGCRN\model
python Run.py --dataset PEMSD8 --seed 42
```

The runner uses CUDA 0 when available and falls back to CPU otherwise. See
[the AGCRN instructions](baselines/AGCRN/readme.md).

### Graph WaveNet

See the [Graph WaveNet PeMSD8 run guide](baselines/Graph-WaveNet/README.md).

Install `baselines/Graph-WaveNet/requirements.txt` in a separate environment.
Run from the Graph WaveNet folder:

```powershell
Set-Location baselines\Graph-WaveNet
python train.py `
  --device cpu `
  --data data\PEMS08 `
  --adjdata data\sensor_graph\adj_pems08.pkl `
  --num_nodes 170 --in_dim 2 `
  --gcn_bool --adjtype doubletransition --addaptadj
```

The exporter supplies flow and time of day as two input channels. If it is run
with `--add-dow`, pass `--in_dim 3`. The vendored trainer does not expose an
active seed argument. See its [README](baselines/Graph-WaveNet/README.md).

### PDFormer

PDFormer is documented as an external checkout; use the setup and run steps
in this [PDFormer section](#pdformer).

PDFormer is not vendored. From the repository root, clone the pinned upstream
revision into `baselines\PDFormer`:

```powershell
git clone https://github.com/BUAABIGSCity/PDFormer.git baselines\PDFormer
git -C baselines\PDFormer checkout f8c8f6ad007a04fad3baee958b89504711852ce9
py -3.9 -m venv baselines\PDFormer\.venv
baselines\PDFormer\.venv\Scripts\python.exe -m pip install -r baselines\PDFormer\requirements.txt
```

PDFormer expects PeMS08 in LibCity atomic-file format; the shared exporter
above does not create it. Follow the upstream [data instructions](https://github.com/BUAABIGSCity/PDFormer/blob/f8c8f6ad007a04fad3baee958b89504711852ce9/readme.md)
to obtain and place the dataset. Then run from its folder:

```powershell
Set-Location baselines\PDFormer
.\.venv\Scripts\Activate.ps1
python run_model.py --task traffic_state_pred --model PDFormer --dataset PeMS08 --config_file PeMS08
```

### STAEformer

See the [STAEformer PeMSD8 run guide](baselines/STAEformer/README.md).

Its included PeMSD8 dataset and index are under `baselines/STAEformer/data`.
Install the requirements described in its README in a separate environment,
then run from `baselines\STAEformer\model`:

```powershell
Set-Location baselines\STAEformer\model
python train.py -d PEMS08 -g 0
```

The vendored script chooses a random seed internally. See the
[STAEformer README](baselines/STAEformer/README.md).

### STGODE

See the [STGODE PeMSD8 run guide](baselines/STGODE/STGODE/README.md).

STGODE expects the files under its own `data\PEMS08` folder. From the
repository root:

```powershell
Set-Location baselines\STGODE\STGODE
New-Item -ItemType Directory -Force data\PEMS08 | Out-Null
Copy-Item ..\..\..\data\raw\PEMS08\pems08.npz data\PEMS08\pems08.npz
Copy-Item ..\..\..\data\raw\PEMS08\distance.csv data\PEMS08\distance.csv
python run_stode.py --filename pems08 --num-gpu 0
```

The first run computes a semantic distance matrix and can take a long time.
The upstream code documents legacy Python/PyTorch requirements; use its own
compatible environment. See the [STGODE README](baselines/STGODE/STGODE/README.md).

## 5. Reproducibility notes

For every run, record the exact command, dataset hashes, seed, Python and
package versions, GPU/CUDA details, best validation epoch, and result JSON.
The baseline implementations may differ in split boundaries, normalization,
loss, metric masking, feature channels, or seed behavior. Check those details
before comparing their scores directly with the project STGCN.
