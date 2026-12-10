"""
WiFi CSI HAR - v4 (v3 + EMA weights, optional cepstral-mean channels, optional pseudo-label self-training on the target domain; v3 = v2 + NO time-stretch [it corrupts cadence], raw 2D option; v2 = v1 + richer subcarrier statistics, lighter regularisation, AdaBN, multi-seed, param budget check)

Why v2: v1 reached only ~0.30 macro-F1 (acc 0.40 < majority-class 0.51), i.e. it did not generalise
across users/rooms. Raw per-subcarrier amplitude carries a lot of room/device-specific static
structure. v2 instead feeds the model *dynamics only*:
  1. remove per-subcarrier mean (static component)
  2. STFT of every valid subcarrier  -> motion-frequency content (walk/run/jump/wave/breathe differ here)
  3. aggregate over valid subcarriers (mean & std)  -> invariant to subcarrier count / ordering / padding
  4. small 2D CNN on the (2, freq, time) map with SpecAugment

Usage:
    python train_csi_v2.py --data_dir DL --epochs 40
    python train_csi_v2.py --data_dir DL --group env_group --folds 4
"""
import argparse, os, time, random, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default=".")
p.add_argument("--out_dir", default="./out_v5")
p.add_argument("--group", default="user_group", choices=["user_group", "env_group"])
p.add_argument("--folds", type=int, default=3)
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=5e-2)
p.add_argument("--model", default="spec", choices=["spec", "raw2d"], help="spec: STFT stats CNN; raw2d: CNN on (time x subcarrier) image, CSI-Bench style")
p.add_argument("--stretch", type=float, default=0.0, help="prob. of time-stretch aug (changes cadence -> default off)")
p.add_argument("--ema", type=float, default=0.998, help="EMA decay of weights (0=off); stabilises the very noisy val curve")
p.add_argument("--cmn", action="store_true", help="add per-sample time-mean-subtracted (cepstral-mean-norm style) channels")
p.add_argument("--pl", action="store_true", help="pseudo-label self-training on the unlabeled target (val fold in CV, test for submission). TRANSDUCTIVE: check course rules")
p.add_argument("--pl_frac", type=float, default=0.5, help="per predicted class, keep this fraction of most confident target samples")
p.add_argument("--pl_epochs", type=int, default=20)
p.add_argument("--smooth", type=float, default=0.05)
p.add_argument("--aug", type=float, default=0.6, help="augmentation strength 0..1")
p.add_argument("--drop", type=float, default=0.3)
p.add_argument("--n_seeds", type=int, default=1, help="models per fold (ensemble)")
p.add_argument("--adabn", action="store_true", help="re-estimate BN stats on the target data (val fold / test) before predicting")
p.add_argument("--width", type=int, default=48)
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
    if random.random() < args.stretch:
        f = random.uniform(0.92, 1.08)
        L = int(T * f)
        x = F.interpolate(x.transpose(1, 2), size=L, mode="linear", align_corners=False).transpose(1, 2)
        if L >= T:
            s = random.randint(0, L - T); x = x[:, s:s + T]
        else:
            x = F.pad(x, (0, 0, 0, T - L))
    # random subcarrier dropout + band drop (different devices / bandwidth)
    x = x * (torch.rand(B, 1, K, device=x.device) > 0.2 * args.aug).float()
    for i in range(B):
        if random.random() < 0.5 * args.aug:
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
        # quantiles across valid subcarriers (invalid -> -1 so they sort to the front)
        Ss = torch.where(w > 0, S, torch.full_like(S, -1.0)).sort(1).values
        nv = vk.sum(1).clamp(min=1)
        qs = []
        for q in (0.1, 0.5, 0.9):
            idx = (K - nv + ((nv - 1) * q).round()).long()
            qs.append(torch.take_along_dim(Ss, idx[:, None, None, None].expand(-1, 1, Ss.shape[2], Ss.shape[3]), 1)[:, 0].clamp(min=0))
        feat = torch.log1p(torch.stack([m1, sd] + qs, 1) * 4.0)  # (B,5,F-1,N)
        fv = vt.unfold(1, s.n_fft, s.hop).amin(-1)          # frame valid (all samples in window valid)
        feat = feat * fv[:, None, None, :]
        if args.cmn:
            mt = feat.sum(-1, keepdim=True) / fv.sum(1).clamp(min=1)[:, None, None, None]
            feat = torch.cat([feat, (feat - mt) * fv[:, None, None, :]], 1)
        return feat, fv


class RawFeat(nn.Module):
    """(B,T,K) -> (B,1,T/2,K): static component removed, per-sample std-normalised, padding stays 0."""
    @torch.no_grad()
    def forward(s, x):
        vt = (x.abs().sum(-1) > 0).float(); vk = (x.abs().amax(1) > 0).float()
        m = vt[..., None] * vk[:, None, :]
        mu = (x * m).sum(1, keepdim=True) / vt.sum(1).clamp(min=1)[:, None, None]
        x = (x - mu) * m
        sd = ((x ** 2).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)).sqrt().clamp(min=1e-4)
        x = x / sd[:, None, None]
        return F.avg_pool2d(x[:, None], (2, 1)), vt


# ------------------------------------------------------------------ model


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Net(nn.Module):
    def __init__(s, w=32, nc=5, drop=0.3, in_ch=5):
        super().__init__()
        s.inorm = nn.BatchNorm2d(in_ch)
        s.net = nn.Sequential(
            cbr(in_ch, w), nn.MaxPool2d(2) if in_ch == 1 else nn.Identity(), cbr(w, w), nn.MaxPool2d(2),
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
        if random.random() < 0.6 * args.aug:
            w = random.randint(2, max(3, Fq // 6)); s = random.randint(0, Fq - w); f[i, :, s:s + w] = 0
        if random.random() < 0.6 * args.aug:
            w = random.randint(2, max(3, N // 6)); s = random.randint(0, N - w); f[i, :, :, s:s + w] = 0
    f = f * torch.empty(B, 1, 1, 1, device=f.device).uniform_(0.85, 1.15)
    return f + 0.01 * torch.randn_like(f)


# ------------------------------------------------------------------ train / predict
IN_CH = 1 if args.model == "raw2d" else (10 if args.cmn else 5)
fe = (SpecFeat(args.n_fft, args.hop) if args.model == "spec" else RawFeat()).to(dev)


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
    return nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=args.smooth)


def train_model(Xtr, ytr, Xva=None, yva=None, epochs=40, tag="", init=None, lr=None):
    lr = lr or args.lr
    model = copy.deepcopy(init) if init is not None else Net(args.width, NC, args.drop, IN_CH).to(dev)
    ema = copy.deepcopy(model) if args.ema > 0 else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
    spe = int(np.ceil(len(Xtr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * spe, pct_start=0.15)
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
            if args.ema > 0:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
                    for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
            tl += loss.item() * len(ix); tc += (out.argmax(1) == yb).sum().item()
        msg = f"[{tag}] ep{ep+1:02d} loss={tl/len(Xtr):.4f} train_acc={tc/len(Xtr):.4f}"
        if Xva is not None and ((ep + 1) % 2 == 0 or ep == epochs - 1):
            pr = predict(ema, Xva, tta=False)
            msg += f" | val_acc={accuracy_score(yva, pr.argmax(1)):.4f} val_f1={f1_score(yva, pr.argmax(1), average='macro'):.4f}"
        print(msg, flush=True)
    return ema  # last epoch (EMA weights); no val-based selection -> honest CV score



from sklearn.metrics import confusion_matrix


@torch.no_grad()
def adapt_bn(model, data, bs=64):
    """AdaBN: replace BN running stats by statistics of the target-domain data."""
    m = copy.deepcopy(model)
    bns = [b for b in m.modules() if isinstance(b, nn.BatchNorm2d)]
    for b in bns: b.reset_running_stats(); b.momentum = None
    m.eval()
    for b in bns: b.train()
    for i in range(0, len(data), bs):
        f, _ = fe(torch.from_numpy(data[i:i + bs].astype(np.float32)).to(dev))
        m(f)
    m.eval()
    return m


def pick_pseudo(prob, frac):
    pred, conf = prob.argmax(1), prob.max(1); sel = []
    for c in range(NC):
        ix = np.where(pred == c)[0]
        if len(ix): sel.append(ix[np.argsort(-conf[ix])[:max(1, int(len(ix) * frac))]])
    sel = np.concatenate(sel)
    return sel, pred[sel]


def n_params(m): return sum(p.numel() for p in m.parameters()) + sum(b.numel() for b in m.buffers())


# ------------------------------------------------------------------ CV
oof = np.zeros((len(X), NC), dtype=np.float32); oof_plain = np.zeros_like(oof)
test_prob = np.zeros((len(Xte), NC), dtype=np.float32); n_models = 0
scores, scores_plain = [], []
PARAMS = 0
for k, (tr, va) in enumerate(GroupKFold(n_splits=args.folds).split(X, y, groups)):
    print(f"\n=== fold {k}: val groups={np.unique(groups[va])} n_tr={len(tr)} n_va={len(va)}")
    pv, pvp = 0, 0
    for sd_ in range(args.n_seeds):
        seed_all(args.seed + 100 * k + sd_)
        model = train_model(X[tr], y[tr], X[va], y[va], args.epochs, tag=f"fold{k}s{sd_}")
        PARAMS = n_params(model)
        plain = predict(model, X[va]); pvp = pvp + plain
        tgt_va = adapt_bn(model, X[va]) if args.adabn else model
        tgt_te = adapt_bn(model, Xte) if args.adabn else model
        p_va, p_te = predict(tgt_va, X[va]), predict(tgt_te, Xte)
        if args.pl:
            sel, pl = pick_pseudo(p_va, args.pl_frac)
            print(f"  pseudo-labels on val fold: n={len(sel)} acc={(pl == y[va][sel]).mean():.4f} | before PL: macro-F1={f1_score(y[va], p_va.argmax(1), average='macro'):.4f}")
            m2 = train_model(np.concatenate([X[tr], X[va][sel]]), np.concatenate([y[tr], pl]), epochs=args.pl_epochs,
                             tag=f"fold{k}s{sd_}-PL", init=model, lr=args.lr * 0.3)
            p_va = predict(adapt_bn(m2, X[va]) if args.adabn else m2, X[va]); del m2
            sel, pl = pick_pseudo(p_te, args.pl_frac)
            m3 = train_model(np.concatenate([X[tr], Xte[sel]]), np.concatenate([y[tr], pl]), epochs=args.pl_epochs,
                             tag=f"fold{k}s{sd_}-PLtest", init=model, lr=args.lr * 0.3)
            p_te = predict(adapt_bn(m3, Xte) if args.adabn else m3, Xte); del m3
        pv = pv + p_va; test_prob += p_te
        n_models += 1
        torch.save(model.state_dict(), f"{args.out_dir}/fold{k}_s{sd_}.pt")
        del model
        if dev == "cuda": torch.cuda.empty_cache()
    oof[va] = pv / args.n_seeds; oof_plain[va] = pvp / args.n_seeds
    s_ = f1_score(y[va], oof[va].argmax(1), average="macro"); scores.append(s_)
    sp = f1_score(y[va], oof_plain[va].argmax(1), average="macro"); scores_plain.append(sp)
    print(f"fold {k}: macro-F1={s_:.4f} acc={accuracy_score(y[va], oof[va].argmax(1)):.4f}" + (f" (without AdaBN: {sp:.4f})" if args.adabn else ""))
print("\nconfusion matrix OOF (rows=true):\n", confusion_matrix(y, oof.argmax(1)))
print("per-class F1:", np.round(f1_score(y, oof.argmax(1), average=None), 3))
print("\nper-fold macro-F1:", np.round(scores, 4), "mean=%.4f" % np.mean(scores))
print("OOF acc=%.4f macroF1=%.4f" % (accuracy_score(y, oof.argmax(1)), f1_score(y, oof.argmax(1), average="macro")))
np.save(f"{args.out_dir}/oof.npy", oof)
print(f"params per model={PARAMS/1e6:.2f}M | models at inference={n_models + (1 if args.full else 0)} | total={(n_models + (1 if args.full else 0))*PARAMS/1e6:.2f}M (limit 15M)")

if args.full:
    print("\n=== full-data model")
    model = train_model(X, y, epochs=args.epochs, tag="full")
    test_prob += predict(adapt_bn(model, Xte) if args.adabn else model, Xte); n_models += 1
    torch.save(model.state_dict(), f"{args.out_dir}/full.pt")

test_prob /= n_models
np.save(f"{args.out_dir}/test_prob.npy", test_prob)
sub["label"] = test_prob.argmax(1)
sub[["filename", "label"]].to_csv(f"{args.out_dir}/submission.csv", index=False)
print("saved submission | pred dist:", np.bincount(sub.label, minlength=NC))
