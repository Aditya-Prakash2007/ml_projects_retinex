"""
Retinex Decomposition Revisited (v2)  -  NIT Jamshedpur CS1503, Problem 12
Self-supervised low-light enhancement with identifiability priors in the log domain.

Run from a terminal (NOT inside a notebook cell):
  python retinex_v2.py ambiguity
  python retinex_v2.py synth
  python retinex_v2.py train --root D:/datasets/ExDark --epochs 30
  python retinex_v2.py test  --ckpt checkpoints/best.pth --input D:/my_photos --out results
        # every layer + two enhanced versions (own settings each), one sub-folder per photo
  python retinex_v2.py test  --input D:/my_photos --out results --brightness1 0.2 --shadow_lift2 0.7 --color_balance2 off
  python retinex_v2.py consistency --input D:/datasets/ExDark
  python retinex_v2.py eval_paired --low D:/LOL/low --high D:/LOL/high

Notation: I = R*L, log domain i = r + l, r = log R <= 0, l = log L (scalar per pixel).

v2 changes vs v1 (v1 collapsed: R became a flat grey sheet and L held all the scene detail):
  1. l is predicted from a coarse GRID x GRID map -> L physically cannot store edges/furniture.
  2. loss weights rebalanced (stronger reconstruction, weaker TV on r).
  3. cosine learning-rate schedule, higher default lr, gradient clipping.
  4. diagnostic R_std printed every epoch: if it stays near 0, R has collapsed.
  5. enhancement normalises L by its 99th percentile (not max), so a bright lamp doesn't darken everything.

v2.1 changes (after looking at real enhanced photos: dark output on backlit scenes, noisy shadows, colour casts, dark borders):
  6. gauge uses the 99th percentile of R (not the max) -> a blown-out window no longer sets the scale.
  7. training: the dark exposure gets Gaussian noise but its target stays clean -> R learns to ignore sensor noise
     (--noise_max). This is denoising by consistency, not part of the identifiability theory.
  8. reflect padding in all convolutions + reflect-pad at test time -> fewer dark border frames.
  9. optional gray-world colour prior (--w_color, default 0) and test-time --wb / --sat. A scalar L cannot
     represent coloured light, so colour casts remain a documented limitation.
v2.2: the test command also does everything enhance_photos.py did, and outputs two enhanced versions,
  each with its own settings: --brightness1/2 (was rq, bigger = brighter), --shadow_lift1/2 (was gamma),
  --color_strength1/2 (was sat), --color_balance1/2 on|off (was wb); --border_padding (was pad), --max_size.
  conversions: percentile = 1 - 0.2*brightness ;  gamma = 1 - shadow_lift.
  RETRAIN is needed to benefit from 6-8. Old checkpoints still load (same weights layout) but were trained
  with the old objective.
"""
import os, glob, math, random, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

EPS = 1e-3
GRID = 12  # illumination is represented on a GRID x GRID map, then bilinearly upsampled


def log_img(x):
    return torch.log(x + EPS)


# =====================================================================
# 1. DATA
# =====================================================================
EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def find_images(root):
    return sorted({p for e in EXTS for p in glob.glob(os.path.join(root, "**", e), recursive=True)})


class ImageFolder(Dataset):
    """pairs=False: one image. pairs=True: two random exposures of one scene (one sub-folder = one scene, e.g. SICE)."""

    def __init__(self, root, size=256, pairs=False, train=True, max_images=None):
        self.paths = find_images(root)
        if max_images:
            random.Random(0).shuffle(self.paths)
            self.paths = self.paths[:max_images]
        self.pairs, self.train = pairs, train
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
        if pairs:
            groups = {}
            for p in self.paths:
                groups.setdefault(os.path.dirname(p), []).append(p)
            self.groups = [g for g in groups.values() if len(g) >= 2]

    def __len__(self):
        return len(self.groups) if self.pairs else len(self.paths)

    def _load(self, p):
        try:
            return self.tf(Image.open(p).convert("RGB"))
        except Exception:
            return torch.zeros(3, 256, 256)

    def __getitem__(self, idx):
        if self.pairs:
            a, b = random.sample(self.groups[idx], 2)
            return self._load(a), self._load(b)
        x = self._load(self.paths[idx])
        if self.train and random.random() < 0.5:
            x = torch.flip(x, dims=[2])
        return x


def synthetic_exposure(x):
    """Darker exposure I' = k*I.  Ground truth: R' = R and l' = l + log k."""
    k = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(0.2, 0.7)
    return (x * k).clamp(0, 1)


# =====================================================================
# 2. NETWORK
# =====================================================================
def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride=s, padding=1, padding_mode="reflect"),
                         nn.LeakyReLU(0.1, inplace=True))


class RetinexLogNet(nn.Module):
    """x in [0,1] -> r (B,3,H,W) <= 0,  l (B,1,H,W).
    r = -softplus(.)           -> R = exp(r) in (0,1]
    l from a GRID x GRID map   -> L is smooth by construction (band-limited prior), cannot hold scene edges."""

    def __init__(self, ch=32):
        super().__init__()
        self.e1 = nn.Sequential(conv(3, ch), conv(ch, ch))
        self.e2 = nn.Sequential(conv(ch, 2 * ch, 2), conv(2 * ch, 2 * ch))
        self.e3 = nn.Sequential(conv(2 * ch, 4 * ch, 2), conv(4 * ch, 4 * ch))
        self.d2 = nn.Sequential(conv(4 * ch + 2 * ch, 2 * ch), conv(2 * ch, 2 * ch))
        self.d1 = nn.Sequential(conv(2 * ch + ch, ch), conv(ch, ch))
        self.head_r = nn.Conv2d(ch, 3, 3, padding=1, padding_mode="reflect")
        self.head_l = nn.Sequential(conv(4 * ch, ch), nn.Conv2d(ch, 1, 3, padding=1, padding_mode="reflect"))

    def forward(self, x):
        H, W = x.shape[-2:]
        inp = log_img(x) / -math.log(EPS)
        f1 = self.e1(inp)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([up(f3, f2), f2], 1))
        d1 = self.d1(torch.cat([up(d2, f1), f1], 1))
        r = -F.softplus(self.head_r(d1))
        g = F.adaptive_avg_pool2d(f3, (GRID, GRID))
        l = F.interpolate(self.head_l(g), size=(H, W), mode="bilinear", align_corners=False)
        return r, l


# =====================================================================
# 3. LOSSES
# =====================================================================
def charbonnier(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps).mean()


def tv(t):
    """Total variation -> favours piecewise-constant signals (space P)."""
    return charbonnier(t[..., :, 1:] - t[..., :, :-1]) + charbonnier(t[..., 1:, :] - t[..., :-1, :])


def smooth2(t):
    """||Hessian||_2^2 -> favours smooth signals (space S); step edges are expensive."""
    xx = t[..., :, 2:] - 2 * t[..., :, 1:-1] + t[..., :, :-2]
    yy = t[..., 2:, :] - 2 * t[..., 1:-1, :] + t[..., :-2, :]
    xy = t[..., 1:, 1:] - t[..., 1:, :-1] - t[..., :-1, 1:] + t[..., :-1, :-1]
    return (xx ** 2).mean() + (yy ** 2).mean() + 2 * (xy ** 2).mean()


class IdentifiabilityLoss(nn.Module):
    def __init__(self, w_recon=5.0, w_tv_r=0.05, w_smooth_l=200.0, w_gauge=0.1, w_exp=1.0, w_color=0.0):
        super().__init__()
        self.w = dict(recon=w_recon, tv_r=w_tv_r, smooth_l=w_smooth_l, gauge=w_gauge, exp=w_exp, color=w_color)

    def single(self, r, l, i):
        recon = (r + l - i).abs().mean()                 # i = r + l
        tv_r = tv(r)                                     # r piecewise constant
        smooth_l = smooth2(l)                            # l smooth
        # global-constant convention: the 99th percentile of R is pinned to 1.
        # (v2 used the maximum, which a blown-out window made far too dark.)
        gauge = (torch.quantile(r.flatten(1), 0.99, dim=1) ** 2).mean()
        return recon, tv_r, smooth_l, gauge

    def forward(self, ra, la, ia, rb=None, lb=None, ib=None):
        parts = {}
        sa = self.single(ra, la, ia)
        if rb is not None:
            sb = self.single(rb, lb, ib)
            sa = tuple((u + v) / 2 for u, v in zip(sa, sb))
            d = la - lb                                  # exposure change must be a constant shift of l
            parts["exp"] = (ra - rb).abs().mean() + ((d - d.mean(dim=(1, 2, 3), keepdim=True)) ** 2).mean()
        parts["recon"], parts["tv_r"], parts["smooth_l"], parts["gauge"] = sa
        # optional gray-world prior: channel means of R should be similar (weak colour-cast control).
        # This is an ASSUMPTION about scenes, not part of the identifiability theory; default weight is 0.
        m = torch.exp(ra).mean(dim=(2, 3))
        parts["color"] = ((m - m.mean(dim=1, keepdim=True)) ** 2).mean()
        total = sum(self.w[k] * v for k, v in parts.items())
        return total, {k: v.item() for k, v in parts.items()}


# =====================================================================
# 4. ENHANCEMENT + METRICS
# =====================================================================
def normalize_illumination(illumination):
    """Divide the illumination map by its 99th percentile, so one bright lamp or window
    does not make the rest of the picture look dark. Result is in (0, 1]."""
    p99 = torch.quantile(illumination.flatten(1), 0.99, dim=1).view(-1, 1, 1, 1)
    return (illumination / p99).clamp(max=1.0)


def brightness_to_percentile(brightness):
    """brightness in [0, 1]  ->  percentile of the reflectance that is rescaled to pure white.
    0 = darkest (the very brightest pixel is white), 1 = brightest (the top 20% of pixels become white)."""
    brightness = min(max(brightness, 0.0), 1.0)
    return 1.0 - 0.2 * brightness


def shadow_lift_to_gamma(shadow_lift):
    """shadow_lift in [0, 0.95]  ->  exponent applied to the illumination.
    0 = no lift (exponent 1), larger = dark areas are lifted more (exponent smaller)."""
    shadow_lift = min(max(shadow_lift, 0.0), 0.95)
    return 1.0 - shadow_lift


def scale_reflectance(reflectance, brightness):
    """Choose the global constant of the decomposition (the one freedom the theory leaves):
    rescale the reflectance so that a chosen percentile becomes 1."""
    percentile = brightness_to_percentile(brightness)
    scale = torch.quantile(reflectance.flatten(1), percentile, dim=1).view(-1, 1, 1, 1)
    return (reflectance / (scale + 1e-6)).clamp(0, 1)


def balance_colors(reflectance):
    """Gray-world colour balance: make the three colour channels have the same average."""
    channel_mean = reflectance.mean(dim=(2, 3), keepdim=True)
    return reflectance * (channel_mean.mean() / (channel_mean + 1e-6))


def set_color_strength(reflectance, color_strength):
    """1.0 = unchanged colours, smaller = duller (towards gray)."""
    gray = reflectance.mean(dim=1, keepdim=True)
    return gray + color_strength * (reflectance - gray)


def prepare_reflectance(reflectance, color_balance, color_strength):
    if color_balance:
        reflectance = balance_colors(reflectance)
    return set_color_strength(reflectance, color_strength).clamp(min=0)


def combine(reflectance_scaled, illumination, shadow_lift):
    """enhanced image = reflectance x illumination ^ gamma  (only the illumination is brightened)."""
    return (reflectance_scaled * illumination.pow(shadow_lift_to_gamma(shadow_lift))).clamp(0, 1)


@torch.no_grad()
def decompose(model, image, border_padding=16):
    """Reflect-pad the image, run the network, crop back.
    Returns: reflectance (0,1], illumination normalised to (0,1], log_reflectance, log_illumination."""
    if border_padding > 0:
        p = border_padding
        padded = F.pad(image, (p, p, p, p), mode="reflect")
        log_reflectance, log_illumination = model(padded)
        log_reflectance = log_reflectance[..., p:-p, p:-p]
        log_illumination = log_illumination[..., p:-p, p:-p]
    else:
        log_reflectance, log_illumination = model(image)
    illumination = normalize_illumination(torch.exp(log_illumination))
    return torch.exp(log_reflectance), illumination, log_reflectance, log_illumination


@torch.no_grad()
def enhance_batch(model, image, shadow_lift=0.55, brightness=0.25,
                  color_strength=0.85, color_balance=False, border_padding=16):
    reflectance, illumination, _, _ = decompose(model, image, border_padding)
    reflectance = prepare_reflectance(reflectance, color_balance, color_strength)
    enhanced = combine(scale_reflectance(reflectance, brightness), illumination, shadow_lift)
    return enhanced, reflectance, illumination


def psnr(x, y):
    return (-10 * torch.log10(F.mse_loss(x, y) + 1e-12)).item()


def ssim(x, y):
    C = x.size(1)
    g = torch.arange(11).float() - 5
    g = torch.exp(-g ** 2 / (2 * 1.5 ** 2)); g /= g.sum()
    w = (g[:, None] * g[None, :]).to(x)[None, None].repeat(C, 1, 1, 1)
    f = lambda t: F.conv2d(t, w, padding=5, groups=C)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean().item()


# =====================================================================
# 5. TRAINING
# =====================================================================
def run_epoch(model, crit, loader, dev, pairs, opt=None, noise_max=0.0):
    model.train(opt is not None)
    tot, n, agg = 0.0, 0, {}
    for batch in loader:
        if pairs:
            a, b = (t.to(dev, non_blocking=True) for t in batch)
            b_target = b
        else:
            a = batch.to(dev, non_blocking=True)
            b_target = synthetic_exposure(a)            # clean darker exposure
            b = b_target
            if noise_max > 0:                           # the dark exposure is noisy, its target stays clean:
                sig = torch.rand(a.size(0), 1, 1, 1, device=dev) * noise_max
                b = (b_target + sig * torch.randn_like(b_target)).clamp(0, 1)
        with torch.set_grad_enabled(opt is not None):
            ra, la = model(a); rb, lb = model(b)
            loss, parts = crit(ra, la, log_img(a), rb, lb, log_img(b_target))
            if opt is not None:
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        parts["R_std"] = torch.exp(ra).detach().std(dim=(2, 3)).mean().item()  # ~0 => collapsed R
        tot += loss.item(); n += 1
        for k, v in parts.items():
            agg[k] = agg.get(k, 0) + v
    return tot / n, {k: v / n for k, v in agg.items()}


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ImageFolder(args.root, args.size, pairs=args.pairs, max_images=args.max_images)
    if len(ds) < 2:
        print(f"No usable images in {args.root}"); return
    nval = max(1, int(0.05 * len(ds)))
    tr, va = random_split(ds, [len(ds) - nval, nval], generator=torch.Generator().manual_seed(0))
    kw = dict(batch_size=args.bs, num_workers=args.workers, pin_memory=dev.type == "cuda",
              persistent_workers=args.workers > 0)
    tl, vl = DataLoader(tr, shuffle=True, **kw), DataLoader(va, shuffle=False, **kw)
    model, crit = RetinexLogNet().to(dev), IdentifiabilityLoss(w_color=args.w_color).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    os.makedirs(args.save_dir, exist_ok=True)
    best = float("inf")
    print(f"device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})  train={len(tr)}  val={len(va)}")
    for ep in range(1, args.epochs + 1):
        trl, _ = run_epoch(model, crit, tl, dev, args.pairs, opt, noise_max=args.noise_max)
        val, parts = run_epoch(model, crit, vl, dev, args.pairs, noise_max=args.noise_max)
        sched.step()
        print(f"[{ep}/{args.epochs}] train {trl:.4f} | val {val:.4f} | " + " ".join(f"{k}={v:.4f}" for k, v in parts.items()), flush=True)
        if val < best:
            best = val; torch.save(model.state_dict(), os.path.join(args.save_dir, "best.pth")); print("  saved best.pth")
        torch.save(model.state_dict(), os.path.join(args.save_dir, "last.pth"))
    print("Done. Check that R_std is clearly above 0 (e.g. > 0.05); if it is ~0.00, R collapsed.")


# =====================================================================
# 6. INFERENCE
# =====================================================================
def load_model(ckpt, dev):
    m = RetinexLogNet().to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev)); m.eval()
    return m


def normalize_for_display(t):
    return (t - t.min()) / (t.max() - t.min() + 1e-8)


def test_cmd(args):
    """For every photo: saves every decomposition layer plus ONE or TWO enhanced images.
    Version 1 and version 2 each have their own complete set of settings
    (brightness, shadow lift, color strength, color balance).
    Everything for a photo goes into its own folder:  <out>/<photo name>/"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torchvision.transforms.functional as TF

    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model = load_model(args.ckpt, dev)

    versions = {}
    if args.only_version in (None, 1):
        versions[1] = dict(brightness=args.brightness1, shadow_lift=args.shadow_lift1,
                           color_strength=args.color_strength1, color_balance=args.color_balance1 == "on")
    if args.only_version in (None, 2):
        versions[2] = dict(brightness=args.brightness2, shadow_lift=args.shadow_lift2,
                           color_strength=args.color_strength2, color_balance=args.color_balance2 == "on")
    first = next(iter(versions.values()))      # its settings are used for the single-layer images

    paths = find_images(args.input)
    print(f"Found {len(paths)} photo(s) | device = {dev}")
    for number, v in versions.items():
        print(f"version {number}: brightness={v['brightness']} shadow_lift={v['shadow_lift']} "
              f"color_strength={v['color_strength']} color_balance={'on' if v['color_balance'] else 'off'}")

    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        photo_dir = os.path.join(args.out, name)
        os.makedirs(photo_dir, exist_ok=True)

        picture = Image.open(path).convert("RGB")
        width, height = picture.size
        shrink = min(1.0, args.max_size / max(width, height))
        picture = picture.resize((max(32, int(width * shrink)), max(32, int(height * shrink))))
        image = TF.to_tensor(picture)[None].to(dev)

        # ---- 1. decomposition: image = reflectance x illumination  (log domain: log image = log R + log L)
        reflectance_raw, illumination, log_reflectance, log_illumination = decompose(model, image, args.border_padding)
        reflectance_contrast = reflectance_raw.std(dim=(2, 3)).mean().item()   # near 0 would mean a collapsed R

        # ---- 2. layers (shown with the first version's settings)
        reflectance_first = prepare_reflectance(reflectance_raw, first["color_balance"], first["color_strength"])
        gain = illumination.pow(shadow_lift_to_gamma(first["shadow_lift"]) - 1.0)   # how much each pixel is brightened
        layers = {
            "01_input": image,
            "02_reflectance": scale_reflectance(reflectance_first, first["brightness"]),
            "03_illumination": illumination.repeat(1, 3, 1, 1),
            "04_log_illumination": normalize_for_display(log_illumination).repeat(1, 3, 1, 1),
            "05_log_reflectance": normalize_for_display(log_reflectance),
            "06_gain_map": normalize_for_display(gain).repeat(1, 3, 1, 1),
        }

        # ---- 3. enhanced images: each version uses its own complete set of settings
        enhanced = {}
        for number, v in versions.items():
            reflectance = prepare_reflectance(reflectance_raw, v["color_balance"], v["color_strength"])
            enhanced[f"enhanced_version{number}"] = combine(
                scale_reflectance(reflectance, v["brightness"]), illumination, v["shadow_lift"])

        for label, img in {**layers, **enhanced}.items():
            save_image(img, os.path.join(photo_dir, f"{label}.png"))
        save_image(torch.cat([image] + list(enhanced.values()), dim=3), os.path.join(photo_dir, "compare.png"))

        with open(os.path.join(photo_dir, "settings.txt"), "w") as f:
            for number, v in versions.items():
                f.write(f"version {number}: " + ", ".join(f"{k}={val}" for k, val in v.items()) + "\n")

        # ---- 4. one overview figure with everything
        panels = {**layers, **enhanced}
        columns = 4
        rows = (len(panels) + columns - 1) // columns
        figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4 * rows))
        for axis in axes.ravel():
            axis.axis("off")
        for axis, (label, img) in zip(axes.ravel(), panels.items()):
            axis.imshow(img[0].permute(1, 2, 0).cpu().clamp(0, 1).numpy())
            axis.set_title(label, fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(photo_dir, "overview.png"), dpi=110)
        plt.close(figure)
        print(f"done: {name} | reflectance contrast {reflectance_contrast:.4f}")
    print("Saved to", args.out)


@torch.no_grad()
def consistency_cmd(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, dev)
    ds = ImageFolder(args.input, args.size, train=False, max_images=args.max)
    for k in (0.7, 0.5, 0.3):
        eR, eL = [], []
        for p in ds.paths:
            x = ds._load(p)[None].to(dev); y = x * k
            rx, lx = model(x); ry, ly = model(y)
            eR.append((torch.exp(rx) - torch.exp(ry)).abs().mean().item())
            eL.append((ly - lx).var().item())
        print(f"k={k}: mean|R1-R2| = {sum(eR)/len(eR):.4f}   var(l2-l1) = {sum(eL)/len(eL):.5f}")


@torch.no_grad()
def eval_paired_cmd(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, dev)
    lo, hi = ImageFolder(args.low, args.size, train=False), ImageFolder(args.high, args.size, train=False)
    P, S, n = 0.0, 0.0, 0
    for pl in lo.paths:
        ph = os.path.join(args.high, os.path.relpath(pl, args.low))
        if not os.path.exists(ph): continue
        x, y = lo._load(pl)[None].to(dev), hi._load(ph)[None].to(dev)
        out, _, _ = enhance_batch(model, x, args.shadow_lift, args.brightness, border_padding=0)
        P += psnr(out, y); S += ssim(out, y); n += 1
    print(f"{n} pairs: PSNR {P/max(n,1):.2f}  SSIM {S/max(n,1):.4f}")
    print("LPIPS/NIQE: pip install lpips pyiqa and run them on the saved outputs.")


# =====================================================================
# 7. THEORY EXPERIMENTS (no dataset needed)
# =====================================================================
def make_signals(n=64, K=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    xs = torch.linspace(0, 1, n)
    X, Y = torch.meshgrid(xs, xs, indexing="xy")
    l = torch.zeros(n, n)
    for p in range(K):
        for q in range(K):
            if p + q == 0: continue
            l += (torch.rand(1, generator=g) - 0.5) * torch.cos(p * math.pi * X) * torch.cos(q * math.pi * Y)
    r = torch.zeros(n, n)
    for _ in range(6):
        x0, y0 = torch.randint(0, n - 12, (2,), generator=g)
        w, h = torch.randint(8, 28, (2,), generator=g)
        r[y0:y0 + h, x0:x0 + w] += (torch.rand(1, generator=g) - 0.5) * 1.5
    return r, l


def ambiguity_cmd(_):
    r, l = make_signals(); i = r + l; n = r.shape[0]
    xs = torch.linspace(0, 1, n); X, Y = torch.meshgrid(xs, xs, indexing="xy")
    c = 0.8 * torch.cos(math.pi * X) * torch.cos(math.pi * Y)
    r2, l2 = r - c, l + c
    E = lambda r_, l_: (tv(r_[None, None]).item(), smooth2(l_[None, None]).item())
    print("max|(r+l)-i| =", (r + l - i).abs().max().item(), "  max|(r-c)+(l+c)-i| =", (r2 + l2 - i).abs().max().item())
    print("prior energies (TV(r), smooth2(l)):")
    print("  true pair        ", E(r, l))
    print("  shifted by c(x)  ", E(r2, l2), "  <- same image, but priors separate them")
    print("  shifted by const ", E(r - 0.5, l + 0.5), "  <- identical: the one remaining freedom (global scale)")


def synth_cmd(args):
    n = 64
    xs = torch.linspace(0, 1, n); X, Y = torch.meshgrid(xs, xs, indexing="xy")
    print("true smooth space: 3x3 cosines. Error = ||(l_hat-l)-mean|| / ||l-mean(l)||")
    print("Kest  sigma  rel.error (mean of 3 seeds)")
    for Kest in (3, 6, 12):
        B = torch.stack([torch.cos(p * math.pi * X) * torch.cos(q * math.pi * Y)
                         for p in range(Kest) for q in range(Kest) if p + q > 0])
        for sigma in (0.0, 0.02, 0.05, 0.1):
            errs = []
            for seed in range(3):
                r, l = make_signals(n, 3, seed)
                torch.manual_seed(seed)
                i = r + l + sigma * torch.randn(n, n)
                a = torch.zeros(B.shape[0], requires_grad=True)
                opt = torch.optim.Adam([a], lr=0.02)
                for _ in range(args.iters):
                    opt.zero_grad()
                    lh = (a[:, None, None] * B).sum(0)
                    tv((i - lh)[None, None]).backward(); opt.step()
                e = lh.detach() - l; e = e - e.mean()
                errs.append((e.norm() / (l - l.mean()).norm()).item())
            print(f"{Kest:>4}  {sigma:<5}  {sum(errs)/len(errs):.4f}")


# =====================================================================
def build_parser():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("ambiguity").set_defaults(f=ambiguity_cmd)
    s = sp.add_parser("synth"); s.add_argument("--iters", type=int, default=400); s.set_defaults(f=synth_cmd)

    t = sp.add_parser("train")
    t.add_argument("--root", required=True); t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--bs", type=int, default=8); t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--size", type=int, default=256); t.add_argument("--workers", type=int, default=2)
    t.add_argument("--max_images", type=int, default=None, help="use a subset for quick tests")
    t.add_argument("--save_dir", default="checkpoints")
    t.add_argument("--pairs", action="store_true", help="real multi-exposure sequences (SICE)")
    t.add_argument("--noise_max", type=float, default=0.03,
                   help="max std of Gaussian noise added to the dark exposure (clean target); 0 = off")
    t.add_argument("--w_color", type=float, default=0.0,
                   help="weight of the optional gray-world colour prior on R (0 = off)")
    t.set_defaults(f=train)

    e = sp.add_parser("test", help="decompose photos, save every layer and one or two enhanced images")
    e.add_argument("--ckpt", default="checkpoints/best.pth")
    e.add_argument("--input", required=True, help="folder with photos (jpg/png)")
    e.add_argument("--out", default="results", help="results folder; one sub-folder per photo")
    e.add_argument("--max_size", type=int, default=512, help="longest side of the photo in pixels (larger photos are shrunk)")
    e.add_argument("--border_padding", type=int, default=16, help="edge padding in pixels, reduces dark borders; 0 = off")
    e.add_argument("--cpu", action="store_true", help="force the CPU")
    e.add_argument("--only_version", type=int, choices=[1, 2], default=None,
                   help="make only enhanced version 1 or 2 (default: both)")
    # version 1: natural look
    e.add_argument("--brightness1", type=float, default=0.15, help="overall brightness 0 (darkest) .. 1 (brightest)")
    e.add_argument("--shadow_lift1", type=float, default=0.55, help="how strongly dark areas are lifted, 0 = none")
    e.add_argument("--color_strength1", type=float, default=0.85, help="1 = original colours, smaller = duller")
    e.add_argument("--color_balance1", choices=["on", "off"], default="off", help="remove an overall colour cast")
    # version 2: brighter look
    e.add_argument("--brightness2", type=float, default=0.30)
    e.add_argument("--shadow_lift2", type=float, default=0.65)
    e.add_argument("--color_strength2", type=float, default=0.75)
    e.add_argument("--color_balance2", choices=["on", "off"], default="on")
    e.set_defaults(f=test_cmd)

    c = sp.add_parser("consistency")
    c.add_argument("--ckpt", default="checkpoints/best.pth"); c.add_argument("--input", required=True)
    c.add_argument("--size", type=int, default=256); c.add_argument("--max", type=int, default=50)
    c.set_defaults(f=consistency_cmd)

    q = sp.add_parser("eval_paired")
    q.add_argument("--ckpt", default="checkpoints/best.pth"); q.add_argument("--low", required=True)
    q.add_argument("--high", required=True); q.add_argument("--size", type=int, default=256)
    q.add_argument("--shadow_lift", type=float, default=0.55)
    q.add_argument("--brightness", type=float, default=0.25); q.set_defaults(f=eval_paired_cmd)
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    a.f(a)
