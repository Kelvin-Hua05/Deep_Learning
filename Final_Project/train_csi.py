"""
WiFi CSI Human Activity Recognition - baseline v1
- Group K-Fold CV (leave-users-out) to mimic cross-domain test
- 1D CNN + BiGRU with masked pooling (handles zero padding)
- GPU batch augmentation, class-weighted label-smoothing loss, AMP
- Fold ensemble + flip-free TTA (time shifts) -> submission.csv

Usage:
    python train_csi.py --data_dir /path/to/data --epochs 30
    python train_csi.py --data_dir . --group env_group --folds 4
Expected layout:
    data_dir/train/*.npy, data_dir/test/*.npy, train.csv, sample_submission.csv, classes.csv
"""
import argparse, os, time, random
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default=".")
p.add_argument("--out_dir", default="./out")
p.add_argument("--group", default="user_group", choices=["user_group", "env_group"])
p.add_argument("--folds", type=int, default=3)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--full", action="store_true", help="also train one model on ALL train data (fixed epochs)")
p.add_argument("--workers_cache", action="store_true")
args = p.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed_all(args.seed)

# ----------------------------------------------------------------- data
tr_df = pd.read_csv(f"{args.data_dir}/train.csv")
sub = pd.read_csv(f"{args.data_dir}/sample_submission.csv")


def load(folder, names):
    return np.stack([np.load(f"{args.data_dir}/{folder}/{n}") for n in names])  # float16 (N,480,232)


t0 = time.time()
X = load("train", tr_df.filename)
Xte = load("test", sub.filename)
y = tr_df.label.values.astype(np.int64)
groups = tr_df[args.group].values
NC = int(y.max()) + 1
print(f"loaded X={X.shape} Xte={Xte.shape} in {time.time()-t0:.0f}s, groups={np.unique(groups)}")

# ----------------------------------------------------------------- augmentation (GPU, batch)


def augment(x):
    """x: (B,T,K) float32 on device."""
    B, T, K = x.shape
    valid = (x != 0).float()
    # random circular time shift
    shift = torch.randint(0, T, (B,), device=x.device)
    idx = (torch.arange(T, device=x.device)[None] + shift[:, None]) % T
    x = x.gather(1, idx[:, :, None].expand(-1, -1, K))
    valid = valid.gather(1, idx[:, :, None].expand(-1, -1, K))
    # per-batch time stretch
    if random.random() < 0.5:
        f = random.uniform(0.8, 1.25)
        L = int(T * f)
        x = F.interpolate(x.transpose(1, 2), size=L, mode="linear", align_corners=False).transpose(1, 2)
        valid = F.interpolate(valid.transpose(1, 2), size=L, mode="nearest").transpose(1, 2)
        if L >= T:
            s = random.randint(0, L - T); x, valid = x[:, s:s + T], valid[:, s:s + T]
        else:
            pad = T - L
            x = F.pad(x, (0, 0, 0, pad)); valid = F.pad(valid, (0, 0, 0, pad))
    # amplitude scale + noise (only on valid entries)
    x = x * torch.empty(B, 1, 1, device=x.device).uniform_(0.8, 1.25)
    x = x + 0.05 * torch.randn_like(x) * valid
    # subcarrier dropout (simulate different devices / bandwidth)
    keep = (torch.rand(B, 1, K, device=x.device) > 0.15).float()
    x = x * keep
    # contiguous subcarrier band drop
    for i in range(B):
        if random.random() < 0.5:
            w = random.randint(5, 40); s = random.randint(0, K - w); x[i, :, s:s + w] = 0
    # time masking
    for i in range(B):
        if random.random() < 0.5:
            w = random.randint(10, 60); s = random.randint(0, T - w); x[i, s:s + w] = 0
    return x


# ----------------------------------------------------------------- model


class Block(nn.Module):
    def __init__(s, i, o, k, pool):
        super().__init__()
        s.c1 = nn.Conv1d(i, o, k, padding=k // 2, bias=False); s.b1 = nn.BatchNorm1d(o)
        s.c2 = nn.Conv1d(o, o, k, padding=k // 2, bias=False); s.b2 = nn.BatchNorm1d(o)
        s.sk = nn.Conv1d(i, o, 1, bias=False) if i != o else nn.Identity()
        s.pool = nn.MaxPool1d(2) if pool else nn.Identity()

    def forward(s, x):
        h = F.relu(s.b1(s.c1(x)))
        h = s.b2(s.c2(h))
        return s.pool(F.relu(h + s.sk(x)))


class Net(nn.Module):
    def __init__(s, k_in=232, nc=5, h=128, drop=0.3):
        super().__init__()
        s.in_drop = nn.Dropout(0.1)
        s.stem = nn.Sequential(nn.Conv1d(k_in, h, 1, bias=False), nn.BatchNorm1d(h), nn.ReLU())  # mix subcarriers
        s.b1 = Block(h, h, 7, True)    # 480 -> 240
        s.b2 = Block(h, h * 2, 5, True)  # -> 120
        s.b3 = Block(h * 2, h * 2, 5, True)  # -> 60
        s.gru = nn.GRU(h * 2, h, batch_first=True, bidirectional=True)
        s.head = nn.Sequential(nn.Dropout(drop), nn.Linear(h * 4, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, nc))

    def forward(s, x):  # x (B,T,K)
        B, T, K = x.shape
        tmask = (x.abs().sum(-1) > 0).float()[:, None]          # (B,1,T)
        z = s.stem(s.in_drop(x).transpose(1, 2))
        z = s.b3(s.b2(s.b1(z)))                                  # (B,C,T/8)
        m = F.max_pool1d(tmask, 8, 8)[..., : z.shape[-1]]        # downsampled valid mask
        z, _ = s.gru(z.transpose(1, 2))                          # (B,T/8,2h)
        m = m.transpose(1, 2)
        mean = (z * m).sum(1) / m.sum(1).clamp(min=1)
        mx = (z.masked_fill(m == 0, -1e4)).max(1).values
        return s.head(torch.cat([mean, mx], 1))


# ----------------------------------------------------------------- train / eval helpers


@torch.no_grad()
def predict(model, data, tta=True, bs=128):
    model.eval(); outs = []
    shifts = [0, 24, -24] if tta else [0]
    for i in range(0, len(data), bs):
        xb = torch.from_numpy(data[i:i + bs].astype(np.float32)).to(dev)
        lg = 0
        for sh in shifts:
            xs = torch.roll(xb, sh, dims=1) if sh else xb
            with torch.autocast(dev, enabled=dev == "cuda"):
                lg = lg + F.softmax(model(xs).float(), -1)
        outs.append((lg / len(shifts)).cpu().numpy())
    return np.concatenate(outs)


def make_loss(ytr):
    cnt = np.bincount(ytr, minlength=NC).astype(np.float32)
    w = (cnt.sum() / (NC * cnt)) ** 0.5  # soften inverse-frequency
    return nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=0.1)


def train_model(Xtr, ytr, Xva=None, yva=None, epochs=30, tag=""):
    model = Net(X.shape[2], NC, args.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = epochs * int(np.ceil(len(Xtr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    crit = make_loss(ytr)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(Xtr)); tl = 0
        for i in range(0, len(perm), args.bs):
            ix = np.sort(perm[i:i + args.bs])
            if len(ix) < 2: continue
            xb = torch.from_numpy(Xtr[ix].astype(np.float32)).to(dev)
            yb = torch.from_numpy(ytr[ix]).to(dev)
            xb = augment(xb)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(ix)
        msg = f"[{tag}] ep{ep+1:02d} loss={tl/len(Xtr):.4f}"
        if Xva is not None:
            pr = predict(model, Xva, tta=False)
            f1 = f1_score(yva, pr.argmax(1), average="macro"); acc = accuracy_score(yva, pr.argmax(1))
            msg += f" val_acc={acc:.4f} val_f1={f1:.4f}"
            if f1 > best:
                best = f1; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(msg, flush=True)
    if best_state is not None:  # NOTE: picking best epoch on the held-out fold is slightly optimistic
        model.load_state_dict(best_state)
    return model, best


# ----------------------------------------------------------------- CV
oof = np.zeros((len(X), NC), dtype=np.float32)
test_prob = np.zeros((len(Xte), NC), dtype=np.float32)
n_models = 0
gkf = GroupKFold(n_splits=args.folds)
fold_scores = []
for f, (tr, va) in enumerate(gkf.split(X, y, groups)):
    print(f"\n=== fold {f}: val groups = {np.unique(groups[va])}, n_tr={len(tr)}, n_va={len(va)}")
    model, best = train_model(X[tr], y[tr], X[va], y[va], args.epochs, tag=f"fold{f}")
    oof[va] = predict(model, X[va])
    fs = f1_score(y[va], oof[va].argmax(1), average="macro")
    fold_scores.append(fs)
    print(f"fold {f} macro-F1 (TTA) = {fs:.4f}")
    test_prob += predict(model, Xte); n_models += 1
    torch.save(model.state_dict(), f"{args.out_dir}/fold{f}.pt")
    del model; torch.cuda.empty_cache()

print("\nCV macro-F1 per fold:", np.round(fold_scores, 4), "mean=%.4f" % np.mean(fold_scores))
print("OOF acc=%.4f macroF1=%.4f" % (accuracy_score(y, oof.argmax(1)), f1_score(y, oof.argmax(1), average="macro")))
np.save(f"{args.out_dir}/oof.npy", oof)

# ----------------------------------------------------------------- optional full-data model
if args.full:
    print("\n=== full-data model")
    model, _ = train_model(X, y, epochs=args.epochs, tag="full")
    test_prob += predict(model, Xte) * 1.0; n_models += 1
    torch.save(model.state_dict(), f"{args.out_dir}/full.pt")

# ----------------------------------------------------------------- submission
test_prob /= n_models
np.save(f"{args.out_dir}/test_prob.npy", test_prob)
sub["label"] = test_prob.argmax(1)
sub[["filename", "label"]].to_csv(f"{args.out_dir}/submission.csv", index=False)
print("saved", f"{args.out_dir}/submission.csv", "| pred dist:", np.bincount(sub.label, minlength=NC))
