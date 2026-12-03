# Graph WaveNet for Deep Spatial-Temporal Graph Modeling

This is the original pytorch implementation of Graph WaveNet in the following paper: 
[Graph WaveNet for Deep Spatial-Temporal Graph Modeling, IJCAI 2019] (https://arxiv.org/abs/1906.00121).  A nice improvement over GraphWavenet is presented by Shleifer et al. [paper](https://arxiv.org/abs/1912.07390) [code](https://github.com/sshleifer/Graph-WaveNet).



<p align="center">
  <img width="350" height="400" src=./fig/model.png>
</p>

## Requirements
- python 3
- see `requirements.txt`


## Data Preparation

### Step1: Download METR-LA and PEMS-BAY data from [Google Drive](https://drive.google.com/open?id=10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX) or [Baidu Yun](https://pan.baidu.com/s/14Yy9isAIZYdU__OYEQGa_g) links provided by [DCRNN](https://github.com/liyaguang/DCRNN).

### Step2: Process raw data 

```
# Create data directories
mkdir -p data/{METR-LA,PEMS-BAY}

# METR-LA
python generate_training_data.py --output_dir=data/METR-LA --traffic_df_filename=data/metr-la.h5

# PEMS-BAY
python generate_training_data.py --output_dir=data/PEMS-BAY --traffic_df_filename=data/pems-bay.h5

```
## Train Commands

```
python train.py --gcn_bool --adjtype doubletransition --addaptadj  --randomadj
```

## Project PeMSD8 run guide

Create a separate environment and install this checkout's requirements. From
the project root:

```powershell
py -3.10 -m venv baselines\Graph-WaveNet\.venv
baselines\Graph-WaveNet\.venv\Scripts\python.exe -m pip install -r baselines\Graph-WaveNet\requirements.txt
python baselines\prepare_baseline_data.py `
  --adj data\processed\PEMS08\adjacency.npy
```

The exporter writes the PeMSD8 train, validation, and test windows plus the
physical adjacency. Run training from the Graph WaveNet folder:

```powershell
Set-Location baselines\Graph-WaveNet
.\.venv\Scripts\Activate.ps1
python train.py `
  --device cpu `
  --data data\PEMS08 `
  --adjdata data\sensor_graph\adj_pems08.pkl `
  --num_nodes 170 --in_dim 2 `
  --gcn_bool --adjtype doubletransition --addaptadj
```

The exporter provides flow and time of day as two input channels. If it is run
with `--add-dow`, change `--in_dim` to `3`. This trainer does not expose an
active seed argument.


