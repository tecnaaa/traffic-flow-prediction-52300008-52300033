import torch
ck = torch.load(r"D:\Learning Space\TDTU\HKI - 2026-2027\IT Project\baselines\STGODE\STGODE\net_params_pems08_0.pkl", map_location="cpu")
print(type(ck))
print(list(ck.keys())[:10] if isinstance(ck, dict) else "đây là cả mô hình")