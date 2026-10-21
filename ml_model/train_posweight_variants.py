"""Latih varian all_rooms dengan beberapa pos_weight (recall-oriented),
simpan tiap model dalam format artifact live (seed_12345/best_model.pt +
v1_scaler.joblib + config) agar bisa langsung diekspor & direplay.

Memakai split & scaler yang SAMA (SPLIT_SEED 42) untuk semua varian supaya
perbandingan adil. Tanpa augmentasi (terbukti menaikkan FP).

Jalankan dari ROOT repo:
    python ml_model/train_posweight_variants.py
"""
import sys, copy, json, random
from pathlib import Path
import numpy as np
import joblib, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (DATA_PATH, SPLIT_SEED, SPLIT_CONFIG, MODEL_CONFIG,
                    PREPROCESSING_CONFIG, TRAINING_CONFIG)
from model import CNN1D_GRU_FallDetector
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

EPOCHS, BATCH, LR, WD, SEED = 30, 64, 1e-3, 1e-4, 12345
POS_WEIGHTS = {"pw20": 2.0, "pw25": 2.5, "pw33": 3.32}
OUT_ROOT = Path("ml_model/experiments_ml/posweight_variants")

# ---- data + split (identik untuk semua varian) ----
d = np.load(DATA_PATH, allow_pickle=True)
X = d["X"].astype(np.float64); yb = d["y_binary"].astype(np.int64); trial = d["trial_id"].astype(np.int64)
keep = yb != -1
X, yb, trial = X[keep], yb[keep], trial[keep]
vs, ts = SPLIT_CONFIG["val_size"], SPLIT_CONFIG["test_size"]
uniq = np.unique(trial); tl = np.array([yb[trial == t].max() for t in uniq])
tr_t, tmp_t, _, tmp_l = train_test_split(uniq, tl, test_size=(vs+ts), random_state=SPLIT_SEED, stratify=tl)
val_t, test_t = train_test_split(tmp_t, test_size=ts/(vs+ts), random_state=SPLIT_SEED, stratify=tmp_l)
trm = np.isin(trial, tr_t); vm = np.isin(trial, val_t)
Xtr, ytr = X[trm], yb[trm]; Xv, yv = X[vm], yb[vm]

scaler = StandardScaler().fit(Xtr.reshape(-1, 56))
def sc(a):
    n, t, c = a.shape
    return scaler.transform(a.reshape(-1, c)).reshape(n, t, c).astype(np.float32)
Xtr_s, Xv_s = sc(Xtr), sc(Xv)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def train(pw):
    set_seed(SEED)
    dl = DataLoader(TensorDataset(torch.tensor(Xtr_s), torch.tensor(ytr, dtype=torch.float32)),
                    batch_size=BATCH, shuffle=True)
    model = CNN1D_GRU_FallDetector().to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    Xv_t = torch.tensor(Xv_s, device=device); yv_t = torch.tensor(yv, dtype=torch.float32, device=device)
    best, best_state, best_ep = float("inf"), None, 0
    for ep in range(1, EPOCHS+1):
        model.train()
        for xb, ybt in dl:
            xb, ybt = xb.to(device), ybt.to(device)
            opt.zero_grad(); crit(model(xb), ybt).backward(); opt.step()
        sch.step(); model.eval()
        with torch.no_grad(): vl = crit(model(Xv_t), yv_t).item()
        if vl < best: best, best_state, best_ep = vl, copy.deepcopy(model.state_dict()), ep
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xv_t)).cpu().numpy()
    return best_state, best_ep, prob

print(f"Train {len(ytr)} win (fall={int((ytr==1).sum())}) | Val {len(yv)} win (fall={int((yv==1).sum())})")
print(f"seed {SEED}, {EPOCHS} epoch, tanpa aug\n")
print(f"{'tag':6s} {'pos_w':>6s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'FP':>4s} {'FN':>4s} {'bestEp':>7s}")

for tag, pw in POS_WEIGHTS.items():
    state, ep, prob = train(pw)
    pred = (prob >= 0.5).astype(int)
    tp = int(((pred==1)&(yv==1)).sum()); fp=int(((pred==1)&(yv==0)).sum()); fn=int(((pred==0)&(yv==1)).sum())
    prec = tp/max(tp+fp,1); rec = tp/max(tp+fn,1); f1 = 2*prec*rec/max(prec+rec,1e-9)
    print(f"{tag:6s} {pw:6.2f} {prec:6.3f} {rec:6.3f} {f1:6.3f} {fp:4d} {fn:4d} {ep:7d}")
    # simpan dalam layout seed_12345 agar export.py bisa pakai
    sd = OUT_ROOT / tag
    (sd / "seed_12345").mkdir(parents=True, exist_ok=True)
    torch.save(state, sd / "seed_12345" / "best_model.pt")
    joblib.dump(scaler, sd / "v1_scaler.joblib")
    # config lengkap agar lolos validasi export.py
    cfg = {
        "results": {"best_epoch": ep},
        "training": {"pos_weight": pw, "random_seed": SEED,
                     "classification_threshold": 0.5},
        "model": MODEL_CONFIG,
        "preprocessing": PREPROCESSING_CONFIG,
        "data": {
            "source": str(DATA_PATH),
            "label_rule": ("manual fall interval: overlap >= 0.5s -> 1; zero "
                           "overlap -> 0; partial overlap below 0.5s -> "
                           "ambiguous/excluded"),
        },
        "note": f"all_rooms pos_weight={pw} recall-oriented variant",
    }
    (sd / "seed_12345" / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

print(f"\nTersimpan di {OUT_ROOT}/<tag>/seed_12345/")
