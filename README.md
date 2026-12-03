# Traffic Forecasting

This repository trains a project STGCN model and uses four reference models:
AGCRN, Graph WaveNet, STAEformer, and STGODE. Their baseline checkouts are
included under `baselines/`. Each reference has its own environment and data
format.

## Start from a clean clone

```powershell
git clone https://github.com/tecnaaa/traffic-flow-prediction-52300008-52300033.git
Set-Location traffic-flow-prediction-52300008-52300033
```

The four baseline source folders and their upstream licenses are part of this
project checkout; do not clone them again. Install each model's dependencies
in its own environment as described below. `baselines/` is not excluded by
`.gitignore`; only local environments, generated baseline data, caches, logs,
and checkpoints are ignored.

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
```

Install PyTorch for your CPU/CUDA setup using the current command from the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/).
Run the selector's install command with `.\.venv\Scripts\python.exe -m pip`
so PyTorch is installed into the project environment. Use that interpreter for
project commands and record the environment for each experiment:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip freeze > environment-lock.txt
```

The third-party repositories have older, sometimes conflicting requirements.
Do not install baseline dependencies into the project `.venv`; use the
separate environment commands in section 4. Exact upstream revisions and
local changes are recorded in `baselines/BASELINE_VERSIONS.txt`.

## 2. Dataset and preprocessing

The raw dataset is in `data/raw/PEMS08/`:

- `pems08.npz`: `data` array of shape `(17856, 170, 3)`, with flow,
  occupancy, and speed channels.
- `distance.csv`: sparse road-edge list for the 170 sensors.

Prepare flow-only input and the physical graph:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_pems08.py --channel 0
.\.venv\Scripts\python.exe scripts\build_physical_graph_pems08.py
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
.\.venv\Scripts\python.exe train_stgcn.py --seed 42
```

The default protocol uses 12 input steps and predicts the next 12 steps
(one hour), chronological 60/20/20 window splits, and a scaler fitted on
training data only. It selects the best checkpoint using validation MAE, then
evaluates the test set. MAE/RMSE are in flow units; MAPE is a percentage.

Results are saved to `results/PEMS08/metrics/` and checkpoints to
`results/PEMS08/checkpoints/`. To run multiple seeds:

```powershell
foreach ($seed in 42, 43, 44) {
  .\.venv\Scripts\python.exe train_stgcn.py --seed $seed
}
```

Useful options:

```powershell
.\.venv\Scripts\python.exe train_stgcn.py --help
.\.venv\Scripts\python.exe scripts\data_diagnostics.py
.\.venv\Scripts\python.exe scripts\naive_baselines.py
```

The naive baseline metrics are also written under
`results/PEMS08/metrics/`.

## 4. Run the four reference models

### Prepare AGCRN and Graph WaveNet inputs

The exporter uses the PeMSD8 tensor and split index included with STAEformer,
then writes each repository's expected data format and the shared physical
adjacency:

```powershell
.\.venv\Scripts\python.exe baselines\prepare_baseline_data.py `
  --adj data\processed\PEMS08\adjacency.npy
```

Existing exports are protected from accidental overwrite. Use `--force` to
rebuild them. The generated manifest contains the source hash, shapes, and
split sizes.

### AGCRN

The included implementation documents Python 3.6.5, PyTorch 1.1.0, and
NumPy 1.16.3. These are legacy versions, so use a separate environment. From
the repository root:

```powershell
py -3.6 -m venv baselines\AGCRN\.venv
baselines\AGCRN\.venv\Scripts\python.exe -m pip install numpy==1.16.3
```

Install the PyTorch 1.1.0 build matching your OS/CUDA using the
[official previous-versions instructions](https://pytorch.org/get-started/previous-versions/),
running the generated install command with
`baselines\AGCRN\.venv\Scripts\python.exe -m pip`.

After exporting the shared data, run from its `model` directory:

```powershell
Set-Location baselines\AGCRN\model
..\.venv\Scripts\python.exe Run.py --dataset PEMSD8 --seed 42
```

The runner uses CUDA 0 when available and falls back to CPU otherwise.

### Graph WaveNet

Create a separate environment and install the included requirements. From
the repository root:

```powershell
py -3.10 -m venv baselines\Graph-WaveNet\.venv
baselines\Graph-WaveNet\.venv\Scripts\python.exe -m pip install -r baselines\Graph-WaveNet\requirements.txt
```

Run training from the Graph WaveNet folder:

```powershell
Push-Location baselines\Graph-WaveNet
.\.venv\Scripts\python.exe train.py `
  --device cpu `
  --data data\PEMS08 `
  --adjdata data\sensor_graph\adj_pems08.pkl `
  --num_nodes 170 --in_dim 2 `
  --gcn_bool --adjtype doubletransition --addaptadj
```

The exporter supplies flow and time of day as two input channels. If it is run
with `--add-dow`, pass `--in_dim 3`. The trainer does not expose an active seed
argument.

### STAEformer

The PeMSD8 tensor and split index are included under
`baselines/STAEformer/data/PEMS08`. Create an isolated Python 3.10 environment:

```powershell
py -3.10 -m venv baselines\STAEformer\.venv
```

Install PyTorch 1.11 or newer using the
[official CPU/CUDA selector](https://pytorch.org/get-started/locally/), then
install the remaining dependencies. Use the generated PyTorch install command
with `baselines\STAEformer\.venv\Scripts\python.exe -m pip`:

```powershell
baselines\STAEformer\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib pyyaml torchinfo
```

Run from the model directory:

```powershell
Set-Location baselines\STAEformer\model
..\.venv\Scripts\python.exe train.py -d PEMS08 -g 0
```

The script selects CPU when CUDA is unavailable, and chooses a random seed
internally.

### STGODE

STGODE requires a separate legacy Python 3.7 / PyTorch 1.7 environment. From
the repository root, Create the environment:

```powershell
py -3.7 -m venv baselines\STGODE\.venv
```

Install the upstream PyTorch 1.7.0 build matching your machine using the
[official previous-versions instructions](https://pytorch.org/get-started/previous-versions/),
using `baselines\STGODE\.venv\Scripts\python.exe -m pip` for its install command.
Then install the other required packages:

```powershell
baselines\STGODE\.venv\Scripts\python.exe -m pip install torchdiffeq==0.2.2 fastdtw==0.3.4 tqdm loguru
```

STGODE expects the raw tensor and distance file under its own `data\PEMS08`
folder. Copy them from the repository root:

```powershell
Push-Location baselines\STGODE\STGODE
New-Item -ItemType Directory -Force data\PEMS08 | Out-Null
Copy-Item ..\..\..\data\raw\PEMS08\pems08.npz data\PEMS08\pems08.npz
Copy-Item ..\..\..\data\raw\PEMS08\distance.csv data\PEMS08\distance.csv
Pop-Location
```

Activate its environment and train:

```powershell
Set-Location baselines\STGODE\STGODE
..\.venv\Scripts\python.exe run_stode.py --filename pems08 --num-gpu 0
```

The first run computes a semantic distance matrix and can take a long time.
This baseline uses its own split and metrics, so record its results separately
from the project STGCN protocol.

## 5. Run the PeMSD8 dashboard

The dashboard reads the repository's `data/raw/PEMS08/pems08.npz`,
`distance.csv`, and processed adjacency matrix. It lists the five project
models: STGCN (nhóm tự cài đặt), Graph WaveNet, AGCRN, STGODE, and STAEformer.
The evaluation and prediction pages keep this five-model scope. The evaluation page shows the
aggregate values in `dashboard/dashboard/data/pems08_report_metrics.json`;
the repeated `dashboard` directory is intentional: the outer directory is the
dashboard project and the inner directory is its Python package. Persistence
and Historical Average are report-only baselines and are not dashboard models.
The Prediction page uses saved test-set outputs and reports when an artifact
is missing. Prediction arrays are generated locally and ignored by Git, so a
fresh clone does not include them and cannot show forecast comparisons until
the outputs are generated.

The STGCN command in section 3 writes its dashboard artifact automatically.
For the reference models, generate test outputs after training their
checkpoints:

```powershell
# Graph WaveNet: run from baselines\Graph-WaveNet
Push-Location baselines\Graph-WaveNet
$checkpoint = Get-ChildItem garage\pems08_exp1_best_*.pth |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $checkpoint) { throw "Train Graph WaveNet first to create a checkpoint." }
.\.venv\Scripts\python.exe test.py `
  --device cpu `
  --data data\PEMS08 `
  --adjdata data\sensor_graph\adj_pems08.pkl `
  --adjtype doubletransition `
  --gcn_bool --addaptadj --randomadj `
  --num_nodes 170 --in_dim 2 `
  --checkpoint $checkpoint.FullName `
  --plotheatmap False
Pop-Location

# AGCRN: its test run writes PEMSD8_pred.npy and PEMSD8_true.npy
Push-Location baselines\AGCRN\model
..\.venv\Scripts\python.exe Run.py --dataset PEMSD8 --seed 42
Pop-Location

# STGODE: run after training net_params_pems08_0.pkl
Push-Location baselines\STGODE\STGODE
..\.venv\Scripts\python.exe eval_stgode.py --filename pems08 --num_gpu 0
Pop-Location

# STAEformer: evaluate the latest trained PeMSD8 checkpoint
Push-Location baselines\STAEformer\model
$checkpoint = Get-ChildItem ..\saved_models\STAEformer-PEMS08-*.pt |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $checkpoint) { throw "Train STAEformer first to create a checkpoint." }
..\.venv\Scripts\python.exe train.py -d PEMS08 --eval-only `
  --checkpoint $checkpoint.FullName
Pop-Location
```

These commands save forecasts under the paths read by the dashboard. The
Prediction page's sensor-level metrics mask truths at or below 0.5. Models may
use different test splits or preprocessing, so treat cross-model rankings
cautiously.
The evaluation table preserves the Chapter 4 metric protocols: STGODE is
masked while AGCRN uses unmasked values. Parameter counts are omitted until
verified values are available for all five models.

The baseline source code is tracked; `.gitignore` excludes generated outputs,
not the entire `baselines/` directory. In particular, the STGODE prediction
archive is larger than GitHub's 100 MB per-file limit and must be generated
locally with the evaluation command above. The dashboard remains usable for
its other pages when forecast artifacts are absent.

From the repository root, create a separate environment and start Streamlit:

```powershell
py -3.10 -m venv dashboard\.venv
dashboard\.venv\Scripts\python.exe -m pip install -r dashboard\requirements.txt
Push-Location dashboard
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
Pop-Location
```

## 6. Reproducibility notes

For every run, record the exact command, dataset hashes, seed, Python and
package versions, GPU/CUDA details, best validation epoch, and result JSON.
The baseline implementations may differ in split boundaries, normalization,
loss, metric masking, feature channels, or seed behavior. Check those details
before comparing their scores directly with the project STGCN.
