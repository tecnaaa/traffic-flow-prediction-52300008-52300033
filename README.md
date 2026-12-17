# PeMSD8 Traffic Forecasting

This project includes a Streamlit dashboard and a PyTorch implementation of
STGCN. The dashboard ships with full-test metrics for five models and two
simple baselines, plus a small forecast preview for each trained model.

## 1. Clone the project

Install Git and Python 3.10. Open a terminal and run:

```powershell
git clone --branch main https://github.com/tecnaaa/traffic-flow-prediction-52300008-52300033.git
cd traffic-flow-prediction-52300008-52300033
```

The PeMSD8 dataset and the prepared flow tensor and adjacency matrix are
included. PeMSD8 contains 17,856 five-minute observations across 170 sensors.
The raw channels are flow, occupancy, and speed. The prediction target is flow.

## 2. Install the dashboard dependencies

On Windows (PowerShell):

```powershell
py -3.10 -m venv .venv-dashboard
.\.venv-dashboard\Scripts\python.exe -m pip install -r dashboard\requirements.txt
```

On macOS or Linux:

```bash
python3.10 -m venv .venv-dashboard
.venv-dashboard/bin/python -m pip install -r dashboard/requirements.txt
```

The dashboard needs no PyTorch, GPU, model checkpoint, or external baseline
checkout.

## 3. Run and use the dashboard

```powershell
.\.venv-dashboard\Scripts\python.exe -m streamlit run dashboard\dashboard\app.py
```

On macOS or Linux, run
`.venv-dashboard/bin/python -m streamlit run dashboard/dashboard/app.py`.

Open [localhost:8501](http://localhost:8501), or use the URL printed by
Streamlit if that port is in use. Press `Ctrl+C` in the terminal to stop it.

1. Open **Tổng quan**, **Mạng cảm biến**, **Phân tích dữ liệu**, or **Tương quan
   cảm biến** to explore the dataset.
2. Open **Đánh giá mô hình** to compare saved metrics across each model's full
   test set. Switch between MAE, RMSE, MAPE, and MAE at 60 minutes.
3. Open **Dự báo trên tập kiểm thử** to compare predictions with actual
   measurements. Select a model, sensor, and horizon. The bundled preview
   contains the first 288 test windows for every sensor and all 12 forecast
   steps. Metrics on this page describe the selected sensor and horizon in
   the loaded archive.

The results below come from the saved runs used by the dashboard. The models
use different test splits or masking conventions, so use the table as a
reference comparison.

| Model | MAE | RMSE | MAPE | MAE at 60 min |
| --- | ---: | ---: | ---: | ---: |
| STGCN (seed 42) | 18.67 | 29.15 | 11.99% | 23.69 |
| Graph WaveNet | 14.82 | 23.68 | 10.46% | 16.39 |
| AGCRN | 16.22 | 25.72 | 10.21% | 18.13 |
| STGODE | 16.58 | 25.67 | 11.26% | 19.03 |
| STAEformer | 13.48 | 23.25 | 8.84% | 14.84 |
| Historical Average | 36.49 | 54.22 | 24.41% | 36.47 |
| Persistence | 25.28 | 38.63 | 15.62% | 34.68 |

## 4. Train STGCN or rerun the simple baselines (optional)

In PowerShell, from the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 pandas==2.3.3 torch
.\.venv\Scripts\python.exe train_stgcn.py --seed 43 --save-predictions
```

On macOS or Linux, create the environment with `python3.10 -m venv .venv`
and use `.venv/bin/python` for these commands. Training uses CUDA when available
and otherwise runs on CPU. The example uses seed 43 to preserve the bundled
seed-42 results. The dashboard uses the seed-42 archive by default.

Training writes metrics to `results/PEMS08/metrics/`, weights to
`results/PEMS08/checkpoints/`, and, with `--save-predictions`, full forecasts to
`results/PEMS08/predictions/`. See the [STGCN guide](models/README.md) for
training options. To rebuild the prepared inputs or rerun the simple baselines:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_pems08.py --channel 0
.\.venv\Scripts\python.exe scripts\build_physical_graph_pems08.py
.\.venv\Scripts\python.exe scripts\naive_baselines.py
```

The last command rewrites the two simple-baseline metric files.

## 5. Load full forecasts or refresh the bundled results (optional)

External reference-model repositories and their checkpoints stay local. If you
already have full forecasts, place them in `results/PEMS08/predictions/`:

| Model | Archive filename |
| --- | --- |
| STGCN | `stgcn_pems08_seed42.npz` |
| Graph WaveNet | `graph_wavenet.npz` |
| AGCRN | `agcrn.npz` |
| STGODE | `stgode.npz` |
| STAEformer | `staeformer.npz` |

Each standard archive contains `predictions` and `truths` arrays in vehicles
per five minutes, shaped `(test windows, 170 sensors, 12 forecast steps)`.
The dashboard prioritizes full archives. The loader also recognizes the local
baseline layouts documented in
[`model_results.py`](dashboard/dashboard/utils/model_results.py).

Once all five full archives are available, refresh the previews and the
reference-model metrics:

```powershell
.\.venv-dashboard\Scripts\python.exe scripts\export_dashboard_results.py
```

The exporter writes the small forecast archives to
`results/PEMS08/forecast_previews/` and the four reference-model JSON files to
`results/PEMS08/metrics/`. Use the trainer's metrics JSON when replacing the
STGCN seed-42 run. Commit the updated previews and metrics to publish new
dashboard results.
