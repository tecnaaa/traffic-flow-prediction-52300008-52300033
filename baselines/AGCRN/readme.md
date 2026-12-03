# Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting

This folder concludes the code and data of our AGCRN model: [Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting](https://arxiv.org/pdf/2007.02842.pdf), which has been accepted to NeurIPS 2020. 

## Structure:

* data: including PEMSD4 and PEMSD8 dataset used in our experiments, which are released by and available at  [ASTGCN](https://github.com/Davidham3/ASTGCN/tree/master/data).

* lib: contains self-defined modules for our work, such as data loading, data pre-process, normalization, and evaluate metrics.

* model: implementation of our AGCRN model


## Requirements

Python 3.6.5, Pytorch 1.1.0, Numpy 1.16.3, argparse and configparser



To replicate the results in PEMSD4 and PEMSD8 datasets, you can run the the codes in the "model" folder directly. If you want to use the model for your own datasets, please load your dataset by revising "load_dataset" in the "lib" folder and remember tuning the learning rate (gradient norm can be used to facilitate the training).

Please cite our work if you find useful.

## Project PeMSD8 run guide

Use the project exporter to prepare the flow-only file expected by AGCRN.
Run this command from the project root after preparing the processed
adjacency:

```powershell
python baselines\prepare_baseline_data.py `
  --adj data\processed\PEMS08\adjacency.npy
```

The generated input is `baselines/AGCRN/data/PeMSD8/pems08.npz`. This
checkout does not include a `requirements.txt`; use a separate environment
with the dependencies and versions listed in the Requirements section above
(Python 3.6.5, PyTorch 1.1.0, and NumPy 1.16.3). These are legacy versions;
verify compatibility with the current machine before running.

From the project root, create the legacy Python environment and install
NumPy:

```powershell
py -3.6 -m venv baselines\AGCRN\.venv
baselines\AGCRN\.venv\Scripts\python.exe -m pip install numpy==1.16.3
```

Install the PyTorch 1.1.0 build matching the machine using the
[official previous-versions instructions](https://pytorch.org/get-started/previous-versions/).
Then activate the environment and run the model from its `model` directory:

```powershell
Set-Location baselines\AGCRN\model
..\.venv\Scripts\Activate.ps1
python Run.py --dataset PEMSD8 --seed 42
```

The runner uses CUDA 0 when available and falls back to CPU otherwise. Set a
different seed for another run; record the command and environment versions
with the resulting experiment.


