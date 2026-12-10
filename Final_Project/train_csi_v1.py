"""
WiFi CSI HAR - v1 (cross-domain oriented)

Why v1: v1 reached only ~0.30 macro-F1 (acc 0.40 < majority-class 0.51), i.e. it did not generalise
across users/rooms. Raw per-subcarrier amplitude carries a lot of room/device-specific static
structure. v1 instead feeds the model *dynamics only*:
  1. remove per-subcarrier mean (static component)
  2. STFT of every valid subcarrier  -> motion-frequency content (walk/run/jump/wave/breathe differ here)
  3. aggregate over valid subcarriers (mean & std)  -> invariant to subcarrier count / ordering / padding
  4. small 2D CNN on the (2, freq, time) map with SpecAugment

Usage:
    python train_csi_v1.py --data_dir DL --epochs 40
    python train_csi_v1.py --data_dir DL --group env_group --folds 4
"""
import argparse, os, time, random
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default=".")
p.add_argument("--out_dir", default="./out_v2")
p.add_argument("--group", default="user_group", choices=["user_group", "env_group"])
p.add_argument("--folds", type=int, default=3)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=5e-2)
p.add_argument("--width", type=int, default=32)
p.add_argument("--n_fft", type=int, default=128)
p.add_argument("--hop", type=int, default=8)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--full", action="store_true", help="also train on ALL train data and add to ensemble")
p.add_argument("--limit", type=int, default=0, help="debug: use only N train/test samples")
args = p.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed_all(args.seed)

# ------------------------------------------------------------------ data
tr_df = pd.read_csv(f"{args.data_dir}/train.csv")
sub = pd.read_csv(f"{args.data_dir}/sample_submission.csv")
if args.limit:
    tr_df = tr_df.sample(args.limit, random_state=0).reset_index(drop=True)
    sub = sub.iloc[:args.limit].copy()


def load(folder, names):
    return np.stack([np.load(f"{args.data_dir}/{folder}/{n}") for n in names])


t0 = time.time()
X = load("train", tr_df.filename)
Xte = load("test", sub.filename)
y = tr_df.label.values.astype(np.int64)
groups = tr_df[args.group].values
NC = 5
print(f"loaded X={X.shape} Xte={Xte.shape} in {time.time()-t0:.0f}s; groups={np.unique(groups)}")

# ------------------------------------------------------------------ raw-signal augmentation (GPU)


def augment_raw(x):
    B, T, K = x.shape
    # random circular time shift
    shift = torch.randint(0, T, (B,), device=x.device)
    idx = (torch.arange(T, device=x.device)[None] + shift[:, None]) % T
    x = x.gather(1, idx[:, :, None].expand(-1, -1, K))
    # per-batch time stretch (changes motion frequency a bit -> robustness to speed of the person)
    if random.random() < 0.6:
        f = random.uniform(0.85, 1.2)
        L = int(T * f)
        x = F.interpolate(x.transpose(1, 2), size=L, mode="linear", align_corners=False).transpose(1, 2)
        if L >= T:
            s = random.randint(0, L - T); x = x[:, s:s + T]
        else:
            x = F.pad(x, (0, 0, 0, T - L))
    # random subcarrier dropout + band drop (different devices / bandwidth)
    x = x * (torch.rand(B, 1, K, device=x.device) > 0.2).float()
    for i in range(B):
        if random.random() < 0.5:
            w = random.randint(5, 50); s = random.randint(0, K - w); x[i, :, s:s + w] = 0
    return x


# ------------------------------------------------------------------ feature extractor (differentiable-free, GPU)


class SpecFeat(nn.Module):
    def __init__(s, n_fft, hop):
        super().__init__()
        s.n_fft, s.hop = n_fft, hop
        s.register_buffer("win", torch.hann_window(n_fft))

    @torch.no_grad()
    def forward(s, x):  # x (B,T,K) float32 -> (B,2,F,N) , frame-valid (B,N)
        B, T, K = x.shape
        vt = (x.abs().sum(-1) > 0).float()                 # (B,T) valid time
        vk = (x.abs().amax(1) > 0).float()                 # (B,K) valid subcarrier
        # remove per-subcarrier static component over valid time
        mu = (x * vt[..., None]).sum(1, keepdim=True) / vt.sum(1).clamp(min=1)[:, None, None]
        x = (x - mu) * vt[..., None] * vk[:, None, :]
        xs = x.permute(0, 2, 1).reshape(B * K, T)
        S = torch.stft(xs, s.n_fft, s.hop, window=s.win, center=False, return_complex=True).abs()
        S = S.reshape(B, K, S.shape[1], S.shape[2])        # (B,K,F,N)
        S = S[:, :, 1:]                                    # drop DC bin
        w = vk[:, :, None, None]
        n = w.sum(1).clamp(min=1)
        m1 = (S * w).sum(1) / n
        m2 = ((S ** 2) * w).sum(1) / n
        sd = (m2 - m1 ** 2).clamp(min=0).sqrt()
        feat = torch.log1p(torch.stack([m1, sd], 1) * 4.0)  # (B,2,F-1,N)
        fv = vt.unfold(1, s.n_fft, s.hop).amin(-1)          # frame valid (all samples in window valid)
        feat = feat * fv[:, None, None, :]
        return feat, fv


# ------------------------------------------------------------------ model


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Net(nn.Module):
    def __init__(s, w=32, nc=5, drop=0.4):
        super().__init__()
        s.inorm = nn.BatchNorm2d(2)
        s.net = nn.Sequential(
            cbr(2, w), cbr(w, w), nn.MaxPool2d(2),
            cbr(w, 2 * w), cbr(2 * w, 2 * w), nn.MaxPool2d(2),
            cbr(2 * w, 4 * w), cbr(4 * w, 4 * w), nn.MaxPool2d(2),
            cbr(4 * w, 8 * w),
        )
        s.head = nn.Sequential(nn.Dropout(drop), nn.Linear(16 * w, 8 * w), nn.ReLU(inplace=True),
                               nn.Dropout(drop), nn.Linear(8 * w, nc))

    def forward(s, f):
        z = s.net(s.inorm(f))
        z = torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)
        return s.head(z)


def spec_augment(f):
    B, C, Fq, N = f.shape
    for i in range(B):
        if random.random() < 0.6:
            w = random.randint(2, max(3, Fq // 6)); s = random.randint(0, Fq - w); f[i, :, s:s + w] = 0
        if random.random() < 0.6:
            w = random.randint(2, max(3, N // 6)); s = random.randint(0, N - w); f[i, :, :, s:s + w] = 0
    f = f * torch.empty(B, 1, 1, 1, device=f.device).uniform_(0.85, 1.15)
    return f + 0.02 * torch.randn_like(f)


# ------------------------------------------------------------------ train / predict
fe = SpecFeat(args.n_fft, args.hop).to(dev)


@torch.no_grad()
def predict(model, data, tta=True, bs=64):
    model.eval(); outs = []
    shifts = [0, 40, -40] if tta else [0]
    for i in range(0, len(data), bs):
        xb = torch.from_numpy(data[i:i + bs].astype(np.float32)).to(dev)
        pr = 0
        for sh in shifts:
            xs = torch.roll(xb, sh, dims=1) if sh else xb
            f, _ = fe(xs)
            pr = pr + F.softmax(model(f), -1)
        outs.append((pr / len(shifts)).cpu().numpy())
    return np.concatenate(outs)


def make_loss(ytr):
    cnt = np.bincount(ytr, minlength=NC).astype(np.float32).clip(min=1)
    w = (cnt.sum() / (NC * cnt)) ** 0.75
    return nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=0.1)


def train_model(Xtr, ytr, Xva=None, yva=None, epochs=40, tag=""):
    model = Net(args.width, NC).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    spe = int(np.ceil(len(Xtr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=epochs * spe, pct_start=0.15)
    crit = make_loss(ytr)
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(Xtr)); tl = tc = 0
        for i in range(0, len(perm), args.bs):
            ix = np.sort(perm[i:i + args.bs])
            if len(ix) < 4: continue
            xb = torch.from_numpy(Xtr[ix].astype(np.float32)).to(dev)
            yb = torch.from_numpy(ytr[ix]).to(dev)
            f, _ = fe(augment_raw(xb))
            f = spec_augment(f)
            out = model(f)
            loss = crit(out, yb)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tl += loss.item() * len(ix); tc += (out.argmax(1) == yb).sum().item()
        msg = f"[{tag}] ep{ep+1:02d} loss={tl/len(Xtr):.4f} train_acc={tc/len(Xtr):.4f}"
        if Xva is not None and ((ep + 1) % 2 == 0 or ep == epochs - 1):
            pr = predict(model, Xva, tta=False)
            msg += f" | val_acc={accuracy_score(yva, pr.argmax(1)):.4f} val_f1={f1_score(yva, pr.argmax(1), average='macro'):.4f}"
        print(msg, flush=True)
    return model  # last epoch (no val-based selection -> honest CV score)


# ------------------------------------------------------------------ CV
oof = np.zeros((len(X), NC), dtype=np.float32)
test_prob = np.zeros((len(Xte), NC), dtype=np.float32); n_models = 0
scores = []
for k, (tr, va) in enumerate(GroupKFold(n_splits=args.folds).split(X, y, groups)):
    print(f"\n=== fold {k}: val groups={np.unique(groups[va])} n_tr={len(tr)} n_va={len(va)}")
    model = train_model(X[tr], y[tr], X[va], y[va], args.epochs, tag=f"fold{k}")
    oof[va] = predict(model, X[va])
    s = f1_score(y[va], oof[va].argmax(1), average="macro"); scores.append(s)
    print(f"fold {k} macro-F1 (TTA)={s:.4f} acc={accuracy_score(y[va], oof[va].argmax(1)):.4f}")
    test_prob += predict(model, Xte); n_models += 1
    torch.save(model.state_dict(), f"{args.out_dir}/fold{k}.pt")
    del model
    if dev == "cuda": torch.cuda.empty_cache()

print("\nper-fold macro-F1:", np.round(scores, 4), "mean=%.4f" % np.mean(scores))
print("OOF acc=%.4f macroF1=%.4f" % (accuracy_score(y, oof.argmax(1)), f1_score(y, oof.argmax(1), average="macro")))
np.save(f"{args.out_dir}/oof.npy", oof)

if args.full:
    print("\n=== full-data model")
    model = train_model(X, y, epochs=args.epochs, tag="full")
    test_prob += predict(model, Xte); n_models += 1
    torch.save(model.state_dict(), f"{args.out_dir}/full.pt")

test_prob /= n_models
np.save(f"{args.out_dir}/test_prob.npy", test_prob)
sub["label"] = test_prob.argmax(1)
sub[["filename", "label"]].to_csv(f"{args.out_dir}/submission.csv", index=False)
print("saved submission | pred dist:", np.bincount(sub.label, minlength=NC))
