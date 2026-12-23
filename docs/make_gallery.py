"""Illustrative gallery: what each radiomics feature class actually looks at.

Usage:
    python docs/make_gallery.py                       # built-in synthetic phantom
    python docs/make_gallery.py image.nrrd mask.nrrd  # your own case (needs SimpleITK)

Matrices are computed in 2D on the largest mask slice, with a bin width of 25
and 8-connectivity, purely to *explain* the features. fastrad itself computes
the full 3D definitions (PyRadiomics / IBSI compliant); these pictures are not
used for any reported number.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

OUT = Path(__file__).parent / "img" / "gallery"
BIN = 25.0
OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def phantom(n=96, seed=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:n, :n]
    mask = ((x - n / 2) / 30) ** 2 + ((y - n / 2) / 22) ** 2 < 1
    mask |= ((x - n / 2 - 22) / 12) ** 2 + ((y - n / 2 + 14) / 10) ** 2 < 1
    tex = ndi.gaussian_filter(rng.normal(size=(n, n)), 2.2)
    img = 135 + 45 * tex / tex.std() + 0.6 * (x - n / 2)
    return np.clip(img, 0, 255), mask


def load(img_p, mask_p):
    import SimpleITK as sitk

    a = sitk.GetArrayFromImage(sitk.ReadImage(img_p)).astype(float)
    m = sitk.GetArrayFromImage(sitk.ReadImage(mask_p)) > 0
    z = int(np.argmax(m.sum((1, 2))))
    ys, xs = np.where(m[z])
    sl = (slice(ys.min() - 8, ys.max() + 9), slice(xs.min() - 8, xs.max() + 9))
    return a[z][sl], m[z][sl]


def discretise(img, mask):
    lv = np.floor((img - img[mask].min()) / BIN).astype(int) + 1
    return np.where(mask, lv, 0)


def glcm(q, mask):
    n = q.max()
    M = np.zeros((n, n))
    for a, b in zip(q[:, :-1].ravel(), q[:, 1:].ravel()):
        if a and b:
            M[a - 1, b - 1] += 1
            M[b - 1, a - 1] += 1
    return M / M.sum()


def glrlm(q):
    n, M = q.max(), np.zeros((q.max(), q.shape[1]))
    for row in q:
        i = 0
        while i < len(row):
            j = i
            while j + 1 < len(row) and row[j + 1] == row[i]:
                j += 1
            if row[i]:
                M[row[i] - 1, j - i] += 1
            i = j + 1
    return M[:, : max(2, int(np.nonzero(M.sum(0))[0].max()) + 1)]


def glszm(q):
    n, sizes = q.max(), []
    for lv in range(1, n + 1):
        lab, _ = ndi.label(q == lv, structure=np.ones((3, 3)))
        sizes += [(lv, s) for s in np.bincount(lab.ravel())[1:]]
    smax = max(s for _, s in sizes)
    M = np.zeros((n, smax))
    for lv, s in sizes:
        M[lv - 1, s - 1] += 1
    return M[:, : min(smax, 40)]


def gldm(q):
    n, mask = q.max(), q > 0
    cnt = np.zeros(q.shape, int)
    for dy, dx in OFFS:
        sh = np.roll(np.roll(q, dy, 0), dx, 1)
        cnt += (sh == q) & mask
    M = np.zeros((n, 9))
    for lv, c in zip(q[mask], cnt[mask]):
        M[lv - 1, c] += 1
    return M


def ngtdm(q):
    n, mask = q.max(), q > 0
    s, p = np.zeros(n), np.zeros(n)
    sm = np.zeros(q.shape)
    k = np.zeros(q.shape)
    for dy, dx in OFFS:
        sh = np.roll(np.roll(q, dy, 0), dx, 1)
        ok = (sh > 0) & mask
        sm += np.where(ok, sh, 0)
        k += ok
    ok = mask & (k > 0)
    avg = np.where(ok, sm / np.maximum(k, 1), 0)
    for lv in range(1, n + 1):
        sel = ok & (q == lv)
        s[lv - 1] = np.abs(lv - avg[sel]).sum()
        p[lv - 1] = sel.sum() / ok.sum()
    return s, p


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=140)
    plt.close(fig)


def heat(M, name, title, xl, yl):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(M, cmap="viridis", origin="lower", aspect="auto", extent=(0.5, M.shape[1] + 0.5, 0.5, M.shape[0] + 0.5))
    ax.set(title=title, xlabel=xl, ylabel=yl)
    fig.colorbar(im, ax=ax, fraction=0.045)
    save(fig, name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    img, mask = load(*sys.argv[1:3]) if len(sys.argv) > 2 else phantom()
    q = discretise(img, mask)
    iy, ix = np.where(mask)
    crop = (slice(iy.min() - 4, iy.max() + 5), slice(ix.min() - 4, ix.max() + 5))

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(img[crop], cmap="gray")
    ax.contour(mask[crop], levels=[0.5], colors="#f97316", linewidths=2)
    ax.set(title="Image + ROI mask", xticks=[], yticks=[])
    save(fig, "roi")

    pts = np.argwhere(mask ^ ndi.binary_erosion(mask))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    a, b = np.unravel_index(d.argmax(), d.shape)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(mask[crop], cmap="Greys")
    ax.plot(*(pts[[a, b]][:, ::-1] - [crop[1].start, crop[0].start]).T, "o-", color="#f97316", lw=2)
    ax.set(title=f"Shape: max 2D diameter = {d.max():.0f} px, area = {mask.sum()} px", xticks=[], yticks=[])
    ax.title.set_fontsize(9)
    save(fig, "shape")

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.hist(img[mask], bins=np.arange(img[mask].min(), img[mask].max() + BIN, BIN), color="#2563eb")
    ax.set(title="First order: intensity histogram", xlabel="Intensity", ylabel="Voxels")
    save(fig, "firstorder")

    heat(glcm(q, mask), "glcm", "GLCM (0°, distance 1)", "Neighbour gray level", "Gray level")
    heat(glrlm(q), "glrlm", "GLRLM (0°)", "Run length (voxels)", "Gray level")
    heat(glszm(q), "glszm", "GLSZM", "Zone size (voxels)", "Gray level")
    heat(gldm(q), "gldm", "GLDM (α = 0)", "Dependence size (equal neighbours + 1)", "Gray level")
    s, p = ngtdm(q)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.bar(np.arange(1, len(s) + 1), s, color="#2563eb")
    ax.set(title="NGTDM: coarseness / busyness input", xlabel="Gray level", ylabel="Σ |level − neighbourhood mean|")
    ax.title.set_fontsize(9)
    save(fig, "ngtdm")

    names = ["roi", "shape", "firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.4))
    for ax, n in zip(axs.ravel(), names):
        ax.imshow(plt.imread(OUT / f"{n}.png"))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "gallery_all.png", dpi=110)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
