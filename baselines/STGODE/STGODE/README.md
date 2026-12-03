# STGODE
This is an implementation of [Spatial-Temporal Graph ODE Networks for Traffic Flow Forecasting](https://arxiv.org/abs/2106.12931) 

## Run
```
python run_stode.py
```

## Requirements
* python 3.7
* torch 1.7.0+cu101
* torchdiffeq 0.2.2
* fastdtw 0.3.4

## Dataset
The datasets used in our paper are collected by the Caltrans Performance Measurement System(PeMS). Please refer to [STSGCN (AAAI2020)](https://github.com/Davidham3/STSGCN) for the download url.

## Reference
Please cite our paper if you use the model in your own work:
```
@inproceedings{fang2021spatial,
  title={Spatial-Temporal Graph ODE Networks for Traffic Flow Forecasting},
  author={Fang, Zheng and Long, Qingqing and Song, Guojie and Xie, Kunqing},
  booktitle={Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery \& Data Mining},
  pages={364--373},
  year={2021}
}
```

## Project PeMSD8 run guide

This upstream checkout expects the original tensor and distance file in
`data/PEMS08/`. From the project root, copy them into place:

```powershell
Push-Location baselines\STGODE\STGODE
New-Item -ItemType Directory -Force data\PEMS08 | Out-Null
Copy-Item ..\..\..\data\raw\PEMS08\pems08.npz data\PEMS08\pems08.npz
Copy-Item ..\..\..\data\raw\PEMS08\distance.csv data\PEMS08\distance.csv
Pop-Location
```

Create a dedicated Python 3.7 environment and install the legacy PyTorch
version and `torchdiffeq`/`fastdtw` versions listed above. From the project
root:

```powershell
py -3.7 -m venv baselines\STGODE\.venv
baselines\STGODE\.venv\Scripts\python.exe -m pip install torchdiffeq==0.2.2 fastdtw==0.3.4
```

Install the upstream PyTorch 1.7.0 build matching the machine from the
[official previous-versions instructions](https://pytorch.org/get-started/previous-versions/).

After copying the data, activate that environment from this model directory
and train:

```powershell
Set-Location baselines\STGODE\STGODE
..\.venv\Scripts\Activate.ps1
python run_stode.py --filename pems08 --num-gpu 0
```

The first run computes and caches a pairwise DTW distance matrix and can take
a long time. The upstream implementation uses its own split and metrics;
record its settings separately from the project STGCN protocol.


