"""
Mini-project: class-conditioned generation of synthetic CD-SEM-like images.

1. Generates layout clips of 3 pattern families: lines/spaces, contact holes, line ends.
2. Turns each layout into a fake "SEM" image: corner rounding (blur), line-edge
   roughness, bright edges, shot noise.
3. Classifies the pattern family two ways: geometric features + random forest, and a small CNN.
4. Trains a small class-conditioned U-Net (layout + class -> SEM image), pix2pix-style L1 loss.
5. Evaluates on a held-out set: SSIM, PSNR and a metrology metric (CD error in pixels).

Hold-out version: the generator is trained on lines and holes only; line ends are
never seen during generator training, to test generalisation to a new pattern family
(the classifiers still use all three families).

Run: pip install torch numpy scipy scikit-image scikit-learn matplotlib
     python cdsem_mini_holdout.py
"""
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

N = 64                     # image size (pixels)
CLASSES = ["lines", "holes", "line_ends"]
rng = np.random.default_rng(0)

# ---------- 1. layouts ----------
def layout_lines(r):
    pitch = r.integers(10, 20); width = r.integers(3, pitch // 2 + 1)
    img = np.zeros((N, N)); off = r.integers(0, pitch)
    for x in range(-pitch, N + pitch, pitch):
        img[:, max(0, x + off):max(0, x + off + width)] = 1
    return img

def layout_holes(r):
    pitch = r.integers(12, 22); rad = r.integers(3, pitch // 3 + 1)
    yy, xx = np.mgrid[:N, :N]; img = np.zeros((N, N))
    for cy in range(pitch // 2, N, pitch):
        for cx in range(pitch // 2, N, pitch):
            img[(yy - cy) ** 2 + (xx - cx) ** 2 <= rad ** 2] = 1
    return img

def layout_line_ends(r):
    pitch = r.integers(12, 20); width = r.integers(3, pitch // 2 + 1); gap = r.integers(4, 12)
    img = np.zeros((N, N)); mid = N // 2 + r.integers(-8, 8)
    for x in range(0, N, pitch):
        img[:mid - gap // 2, x:x + width] = 1
        img[mid + gap // 2:, x:x + width] = 1
    return img

MAKERS = [layout_lines, layout_holes, layout_line_ends]

# ---------- 2. fake SEM image ----------
def to_sem(layout, r):
    printed = gaussian_filter(layout, 1.2) > 0.5            # corner rounding
    rough = gaussian_filter(r.normal(0, 1, (N, N)), 1.5)   # line-edge roughness
    printed = (gaussian_filter(printed.astype(float), 1.0) + 0.15 * rough) > 0.5
    p = printed.astype(float)
    edges = np.hypot(sobel(p, 0), sobel(p, 1)); edges /= edges.max() + 1e-8
    img = 0.25 + 0.25 * p + 0.6 * gaussian_filter(edges, 0.8)  # bright edges
    img = r.poisson(np.clip(img, 0, 1) * 30) / 30.0             # shot noise
    return np.clip(img, 0, 1), p

def make_dataset(n_per_class, seed):
    r = np.random.default_rng(seed); X, Y, P, C = [], [], [], []
    for c, mk in enumerate(MAKERS):
        for _ in range(n_per_class):
            lay = mk(r); sem, printed = to_sem(lay, r)
            X.append(lay); Y.append(sem); P.append(printed); C.append(c)
    return [np.array(a, dtype=np.float32) for a in (X, Y, P)] + [np.array(C)]

# ---------- 3a. geometric classification ----------
def geo_features(lay):
    density = lay.mean()
    col = lay.mean(0); row = lay.mean(1)
    col_var, row_var = col.var(), row.var()          # lines: columns vary, rows constant
    trans_x = np.abs(np.diff(lay, axis=1)).sum() / N  # edges per row
    trans_y = np.abs(np.diff(lay, axis=0)).sum() / N  # edges per column (line ends, holes)
    return [density, col_var, row_var, trans_x, trans_y]

# ---------- metrology: CD in pixels (mean width of bright features along the middle row,
#            measured the same way on the real and the generated image) ----------
def cd_pixels(img, thr=0.5):
    row = img[N // 2] > thr
    runs, cur = [], 0
    for v in row:
        if v: cur += 1
        elif cur: runs.append(cur); cur = 0
    if cur: runs.append(cur)
    return float(np.mean(runs)) if runs else 0.0

if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix
    Xtr, Ytr, Ptr, Ctr = make_dataset(300, 1)
    Xte, Yte, Pte, Cte = make_dataset(60, 2)
    Ftr = np.array([geo_features(x) for x in Xtr]); Fte = np.array([geo_features(x) for x in Xte])
    rf = RandomForestClassifier(200, random_state=0).fit(Ftr, Ctr)
    print("Geometric classifier accuracy:", accuracy_score(Cte, rf.predict(Fte)))
    print(confusion_matrix(Cte, rf.predict(Fte)))

    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------- 3b. CNN classifier ----------
    cnn = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(32 * 16 * 16, 3)).to(dev)
    xt = torch.tensor(Xtr)[:, None].to(dev); ct = torch.tensor(Ctr).to(dev)
    opt = torch.optim.Adam(cnn.parameters(), 1e-3)
    for ep in range(5):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 64):
            b = perm[i:i + 64]; loss = F.cross_entropy(cnn(xt[b]), ct[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = cnn(torch.tensor(Xte)[:, None].to(dev)).argmax(1).cpu().numpy()
    print("CNN classifier accuracy:", accuracy_score(Cte, pred))

    # ---------- 4. class-conditioned U-Net generator ----------
    class CondUNet(nn.Module):
        def __init__(self, n_cls=3, ch=32):
            super().__init__()
            self.emb = nn.Embedding(n_cls, ch * 2)           # class -> feature offset (FiLM-like)
            self.d1 = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), nn.ReLU())
            self.d2 = nn.Sequential(nn.Conv2d(ch, ch * 2, 4, 2, 1), nn.ReLU())
            self.mid = nn.Sequential(nn.Conv2d(ch * 2, ch * 2, 3, padding=1), nn.ReLU())
            self.u1 = nn.Sequential(nn.ConvTranspose2d(ch * 2, ch, 4, 2, 1), nn.ReLU())
            self.out = nn.Conv2d(ch * 2, 1, 3, padding=1)
        def forward(self, x, c):
            h1 = self.d1(x); h2 = self.d2(h1)
            h2 = self.mid(h2 + self.emb(c)[:, :, None, None])  # inject the class
            u = self.u1(h2)
            return torch.sigmoid(self.out(torch.cat([u, h1], 1)))  # skip connection

    gen = CondUNet().to(dev); opt = torch.optim.Adam(gen.parameters(), 2e-3)
    yt = torch.tensor(Ytr)[:, None].to(dev)
    # Hold out the line_ends family: the generator never sees it during training
    HELD_OUT = 2  # index of "line_ends" in CLASSES
    keep = torch.tensor(Ctr != HELD_OUT).to(dev)
    xt_g, ct_g, yt_g = xt[keep], ct[keep], yt[keep]
    print(f"Generator trained on {[n for k, n in enumerate(CLASSES) if k != HELD_OUT]}, "
          f"held out: {CLASSES[HELD_OUT]} ({len(xt_g)} training clips)")
    for ep in range(15):
        perm = torch.randperm(len(xt_g))
        for i in range(0, len(xt_g), 32):
            b = perm[i:i + 32]
            loss = F.l1_loss(gen(xt_g[b], ct_g[b]), yt_g[b])  # pix2pix adds a PatchGAN loss on top
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {ep} L1 {loss.item():.4f}")

    # ---------- 5. evaluation ----------
    from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
    with torch.no_grad():
        # The held-out family has no trained class embedding, so it gets the closest seen class ("lines")
        C_in = np.where(Cte == HELD_OUT, 0, Cte)
        G = gen(torch.tensor(Xte)[:, None].to(dev), torch.tensor(C_in).to(dev))[:, 0].cpu().numpy()
    for c, name in enumerate(CLASSES):
        idx = Cte == c
        s = np.mean([ssim(Yte[i], G[i], data_range=1) for i in np.where(idx)[0]])
        p = np.mean([psnr(Yte[i], G[i], data_range=1) for i in np.where(idx)[0]])
        cd = np.mean([abs(cd_pixels(gaussian_filter(G[i], 1)) - cd_pixels(gaussian_filter(Yte[i], 1))) for i in np.where(idx)[0]])
        tag = "  <- UNSEEN in training" if c == HELD_OUT else ""
        print(f"{name:10s} SSIM {s:.3f}  PSNR {p:.1f} dB  CD error {cd:.2f} px{tag}")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 3, figsize=(7, 7))
    for c in range(3):
        i = np.where(Cte == c)[0][0]
        for j, (im, t) in enumerate([(Xte[i], "layout"), (Yte[i], "real (sim)"), (G[i], "generated")]):
            ax[c, j].imshow(im, cmap="gray"); ax[c, j].set_title(f"{CLASSES[c]}{' (unseen)' if c == HELD_OUT else ''}: {t}", fontsize=8); ax[c, j].axis("off")
    plt.tight_layout(); plt.savefig("results_holdout.png", dpi=120); print("saved results_holdout.png")