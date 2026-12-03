"""Nap checkpoint STGODE, chay tap test, luu du bao va tinh lai MAE/RMSE/MAPE (masked).

Dat file nay CUNG THU MUC voi train.py cua STGODE, roi chay voi dung tham so
da dung luc train, vi du:
    python eval_stgode.py --filename pems08 --num_gpu 0
(Neu luc train ban co them tham so khac thi them lai y het.)
"""
import numpy as np
import torch

from args import args
from model import ODEGCN
from utils import generate_dataset, read_data, get_normalized_adj

THR = 0.5  # luu luong la so nguyen: diem <= 0.5 coi nhu bang 0 (loai khoi chi so)
STEPS = {"5 phut": 0, "10 phut": 1, "20 phut": 3, "60 phut": 11}  # buoc 1, 2, 4, 12


def masked(preds, truths):
    m = truths > THR
    p, t = preds[m], truths[m]
    mae = np.abs(p - t).mean()
    rmse = np.sqrt(((p - t) ** 2).mean())
    mape = (np.abs(p - t) / t).mean() * 100
    return mae, rmse, mape


def to_snt(a):
    """Dua ve dang (mau, nut, buoc)."""
    a = np.squeeze(a)
    if a.ndim == 3 and a.shape[1] == args.pred_length and a.shape[2] != args.pred_length:
        a = a.transpose(0, 2, 1)
    return a


device = torch.device("cuda:" + str(args.num_gpu)) if torch.cuda.is_available() else torch.device("cpu")

data, mean, std, dtw_matrix, sp_matrix = read_data(args)
train_loader, valid_loader, test_loader = generate_dataset(data, args)
A_sp_wave = get_normalized_adj(sp_matrix).to(device)
A_se_wave = get_normalized_adj(dtw_matrix).to(device)

net = ODEGCN(num_nodes=data.shape[1],
             num_features=data.shape[2],
             num_timesteps_input=args.his_length,
             num_timesteps_output=args.pred_length,
             A_sp_hat=A_sp_wave,
             A_se_hat=A_se_wave).to(device)
ckpt = f"net_params_{args.filename}_{args.num_gpu}.pkl"
net.load_state_dict(torch.load(ckpt, map_location=device))
net.eval()
print("So tham so:", sum(p.numel() for p in net.parameters()))
print("Train/Val/Test:", len(train_loader.dataset), len(valid_loader.dataset), len(test_loader.dataset))

P, T = [], []
with torch.no_grad():
    for x, y in test_loader:
        out = net(x.to(device)).cpu().numpy() * std + mean
        P.append(out)
        T.append(y.numpy() * std + mean)

preds = to_snt(np.concatenate(P, axis=0)).astype(np.float64)
truths = to_snt(np.concatenate(T, axis=0)).astype(np.float64)
print("shape preds/truths:", preds.shape, truths.shape)
assert preds.shape == truths.shape, "preds va truths khac shape, gui loi nay cho Claude"

np.savez("stgode_pems08_test.npz", preds=preds, truths=truths)

zero_ratio = (truths <= THR).mean() * 100
print(f"Ti le diem thuc te bang 0 trong tap test: {zero_ratio:.3f}%")
print(f"So mau test: {preds.shape[0]}")

mae, rmse, mape = masked(preds, truths)
print(f"\nOVERALL (masked) | MAE {mae:.4f} | RMSE {rmse:.4f} | MAPE {mape:.2f}%")
for name, i in STEPS.items():
    if i < preds.shape[-1]:
        a, b, c = masked(preds[..., i], truths[..., i])
        print(f"{name:>8} | MAE {a:.4f} | RMSE {b:.4f} | MAPE {c:.2f}%")