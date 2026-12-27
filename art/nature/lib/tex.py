"""Periodic (seamlessly tiling) texture toolkit: spectral noise, Voronoi, and a toroidal
z-buffered splat rasteriser for blades, leaves, twigs and stones.  Heights are in pixels
so slopes (and therefore normals) are physically plausible."""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter, map_coordinates
from PIL import Image

# ---------------------------------------------------------------- noise
def fbm(n, beta=1.8, lo=1.0, hi=None, seed=0, aniso=(1.0, 1.0)):
    """Band-limited 1/f^beta gaussian noise, periodic, zero mean, unit std. lo/hi in cycles per tile."""
    hi = hi or n / 2
    rng = np.random.default_rng(seed)
    f = np.fft.rfft2(rng.standard_normal((n, n)).astype(np.float32))
    ky = np.fft.fftfreq(n, 1 / n)[:, None] * aniso[1]
    kx = np.fft.rfftfreq(n, 1 / n)[None, :] * aniso[0]
    k = np.sqrt(kx * kx + ky * ky)
    amp = np.where(k > 0, np.maximum(k, 1e-6) ** (-beta), 0)
    amp *= 1 / (1 + (lo / np.maximum(k, 1e-6)) ** 8) / (1 + (k / hi) ** 8)
    o = np.fft.irfft2(f * amp, s=(n, n)).astype(np.float32)
    o -= o.mean()
    return o / o.std()

def blur(a, s):
    if a.ndim == 3:
        return np.stack([gaussian_filter(a[..., i], s, mode="wrap") for i in range(a.shape[2])], -1)
    return gaussian_filter(a, s, mode="wrap")

def warp(a, dx, dy, order=1):
    n = a.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    c = [(y + dy) % n, (x + dx) % n]
    if a.ndim == 3:
        return np.stack([map_coordinates(a[..., i], c, order=order, mode="grid-wrap") for i in range(a.shape[2])], -1)
    return map_coordinates(a, c, order=order, mode="grid-wrap")

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def mix(a, b, t):
    if np.ndim(t) == 2 and (np.ndim(a) == 1 or np.ndim(a) == 3 or np.ndim(b) in (1, 3)):
        t = t[..., None]
    return a + (np.asarray(b, np.float32) - a) * t

def srgb(r, g, b):
    c = np.array([r, g, b], np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)

def to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)

def grid_points(nx, ny, jitter, seed, n):
    """jittered grid of nx*ny points in pixel units"""
    r = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))
    p = np.stack([(gx + .5 + (r.random(gx.shape) - .5) * jitter) / nx, (gy + .5 + (r.random(gx.shape) - .5) * jitter) / ny], -1)
    return (p.reshape(-1, 2) * n) % n

@njit(parallel=True, fastmath=True, cache=True)
def voronoi(n, pts, ncell, dx, dy, sx, sy):
    """periodic voronoi. returns nearest id, F1, distance to nearest cell edge. dx,dy = domain warp; sx, sy metric scale"""
    head = -np.ones((ncell, ncell), np.int32)
    nxt = -np.ones(len(pts), np.int32)
    cs = n / ncell
    for i in range(len(pts)):
        cx = int(pts[i, 0] / cs) % ncell; cy = int(pts[i, 1] / cs) % ncell
        nxt[i] = head[cy, cx]; head[cy, cx] = i
    ids = np.zeros((n, n), np.int32); f1 = np.zeros((n, n), np.float32); ed = np.zeros((n, n), np.float32)
    for y in prange(n):
        for x in range(n):
            px = (x + dx[y, x]) % n; py = (y + dy[y, x]) % n
            cx = int(px / cs); cy = int(py / cs)
            best = 1e18; bi = 0; bx = 0.0; by = 0.0
            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    j = head[(cy + oy) % ncell, (cx + ox) % ncell]
                    while j >= 0:
                        ddx = pts[j, 0] - px; ddy = pts[j, 1] - py
                        ddx -= n * np.round(ddx / n); ddy -= n * np.round(ddy / n)
                        ddx *= sx; ddy *= sy
                        d = ddx * ddx + ddy * ddy
                        if d < best:
                            best = d; bi = j; bx = ddx; by = ddy
                        j = nxt[j]
            e = 1e18
            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    j = head[(cy + oy) % ncell, (cx + ox) % ncell]
                    while j >= 0:
                        if j != bi:
                            ddx = pts[j, 0] - px; ddy = pts[j, 1] - py
                            ddx -= n * np.round(ddx / n); ddy -= n * np.round(ddy / n)
                            ddx *= sx; ddy *= sy
                            rx = ddx - bx; ry = ddy - by
                            l = np.sqrt(rx * rx + ry * ry) + 1e-9
                            d = (0.5 * (bx + ddx) * rx + 0.5 * (by + ddy) * ry) / l
                            if d < e: e = d
                        j = nxt[j]
            ids[y, x] = bi; f1[y, x] = np.sqrt(best); ed[y, x] = e
    return ids, f1, ed

def lloyd(pts, n, it=3, sx=1.0, sy=1.0):
    m = 512; k = m / n; p = pts * k
    z = np.zeros((m, m), np.float32)
    nc = max(4, int(np.sqrt(len(pts)) * 0.8))
    yy, xx = np.mgrid[0:m, 0:m]
    for _ in range(it):
        ids, _, _ = voronoi(m, p, nc, z, z, sx, sy)
        ddx = xx - p[ids, 0]; ddx -= m * np.round(ddx / m)
        ddy = yy - p[ids, 1]; ddy -= m * np.round(ddy / m)
        c = np.bincount(ids.ravel(), minlength=len(p)) + 1e-6
        p[:, 0] = (p[:, 0] + np.bincount(ids.ravel(), ddx.ravel(), len(p)) / c) % m
        p[:, 1] = (p[:, 1] + np.bincount(ids.ravel(), ddy.ravel(), len(p)) / c) % m
    return p / k

# ---------------------------------------------------------------- splats
@njit(fastmath=True, cache=True)
def blades(H, C, P, W, Z, C0, C1, fold, tex):
    """P (m,3,2) bezier ctrl px; W width px; Z (m,3) root/mid/tip height px; C0/C1 root/tip linear colour.
    fold: 1 = V-folded blade with light midrib, 0 = round stem."""
    n = H.shape[0]
    for i in range(len(P)):
        x0, y0 = P[i, 0]; x1, y1 = P[i, 1]; x2, y2 = P[i, 2]
        L = np.hypot(x1 - x0, y1 - y0) + np.hypot(x2 - x1, y2 - y1)
        ns = int(L / 0.5) + 2; w = W[i] * 0.5; nw = int(w / 0.45) + 1
        jit = tex[i % 512, (i // 512) % 512]
        for s in range(ns):
            t = s / (ns - 1); u = 1 - t
            x = u * u * x0 + 2 * u * t * x1 + t * t * x2; y = u * u * y0 + 2 * u * t * y1 + t * t * y2
            tx = u * (x1 - x0) + t * (x2 - x1); ty = u * (y1 - y0) + t * (y2 - y1)
            l = np.hypot(tx, ty) + 1e-9; nx = -ty / l; ny = tx / l
            if fold > 0:
                prof = min(1.0, 0.55 + 1.6 * t) * (1 - t ** 3.0) ** 0.8
            else:
                prof = 1 - 0.35 * t
            z = u * u * Z[i, 0] + 2 * u * t * Z[i, 1] + t * t * Z[i, 2]
            streak = tex[(i * 7) % 512, int(s * 0.5) % 512] * 0.05
            for q in range(-nw, nw + 1):
                v = q / nw
                px = int(np.floor(x + nx * v * w * prof)) % n; py = int(np.floor(y + ny * v * w * prof)) % n
                if fold > 0:
                    h = z + abs(v) * w * 0.55 * prof
                    k = 0.86 + 0.16 * abs(v) + streak
                    if abs(v) < 0.16: k *= 1.10
                    if v > 0: k *= 0.93
                else:
                    h = z + np.sqrt(max(0.0, 1 - v * v)) * w * 1.1
                    k = 0.78 + 0.25 * np.sqrt(max(0.0, 1 - v * v)) + streak * 2.0
                if h > H[py, px]:
                    H[py, px] = h
                    k *= 1 + 0.10 * jit
                    for c in range(3):
                        C[py, px, c] = (C0[i, c] * u + C1[i, c] * t) * k

@njit(fastmath=True, cache=True)
def leaf_half_width(kind, t, seed):
    """outline of half a leaf, t in 0..1 along midrib, returned relative to leaf length"""
    if kind == 0:      # oak: lobed
        env = np.sin(np.pi * min(1.0, t ** 0.75 * 1.0)) ** 0.7 * 0.30
        return max(0.0, env * 0.92 * (0.66 + 0.40 * abs(np.sin(t * 10.5 + 0.5 + 0.12 * seed)) ** 0.7))
    if kind == 1:      # birch: ovate, serrated
        env = 1.35 * (t ** 0.55) * (1 - t) ** 0.95 * 0.62
        return max(0.0, env * (0.94 + 0.08 * (((t * 13 + seed) % 1.0))))
    if kind == 2:      # beech / willow-ish lanceolate
        return 0.24 * np.sin(np.pi * t ** 0.85) ** 0.85
    # 3 maple-like star
    return max(0.0, 0.44 * np.sin(np.pi * t ** 0.6) ** 0.6 * (0.62 + 0.42 * abs(np.sin(t * 9.4 + 0.3))))

@njit(fastmath=True, cache=True)
def leaves(H, C, pos, ang, size, kind, z, tilt, curl, col, vein, tex):
    n = H.shape[0]
    for i in range(len(pos)):
        L = size[i]; ca = np.cos(ang[i]); sa = np.sin(ang[i]); sd = (i * 1.37) % 6.28
        ns = int(L / 0.5) + 2
        for s in range(ns):
            t = s / (ns - 1)
            hw = leaf_half_width(kind[i], t, sd) * L
            if hw < 0.4: hw = 0.8
            nv = int(hw / 0.45) + 1
            for q in range(-nv, nv + 1):
                v = q / nv; a = (t - .5) * L; b = v * hw
                # bend the midrib a little
                b2 = b + np.sin(t * 2.2 + sd) * L * 0.05
                x = pos[i, 0] + a * ca - b2 * sa; y = pos[i, 1] + a * sa + b2 * ca
                px = int(np.floor(x)) % n; py = int(np.floor(y)) % n
                rb = b / (0.3 * L)
                h = z[i] + tilt[i, 0] * a + tilt[i, 1] * b + curl[i] * L * 0.55 * (rb * rb + 1.2 * (t - .5) ** 2)
                h += tex[int(a + 256) % 512, int(b + 256 + i * 13) % 512] * L * 0.010
                k = 1.0; vv = 0.0
                if abs(b) < 0.013 * L + 0.5: vv = 1.0
                sv = (t * 8.0 - abs(b) / L * 7.0) % 1.0
                if sv < 0.12: vv = max(vv, 0.55)
                h += vv * 0.010 * L
                edge = 1 - 0.18 * abs(v) ** 3
                k = edge * (1 + 0.13 * tex[int(x) % 512, int(y) % 512]) * (0.94 if b > 0 else 1.03)
                if h > H[py, px]:
                    H[py, px] = h
                    for c in range(3):
                        C[py, px, c] = (col[i, c] * (1 - vv * 0.35) + vein[i, c] * vv * 0.35) * k

@njit(fastmath=True, cache=True)
def stones(H, C, M, pos, r, asp, ang, hgt, sink, col, tex, power, facets, mid):
    """ellipsoid-ish stones, irregular outline, flat facets, speckled.  M gets `mid` where a stone is on top"""
    n = H.shape[0]
    for i in range(len(pos)):
        R = r[i] * 1.35; b = int(R * max(asp[i], 1)) + 2
        ca = np.cos(ang[i]); sa = np.sin(ang[i]); s1 = (i * 2.399) % 6.283; s2 = (i * 1.177) % 6.283; s3 = (i * 3.71) % 6.283
        f = np.zeros((7, 3))
        for j in range(7):
            aa = s1 + j * 0.8976 + 0.5 * np.sin(i * 1.7 + j * 5.1); inc = 0.62 + 0.30 * np.sin(i * 2.3 + j * 1.9)
            f[j, 0] = np.cos(aa) * inc; f[j, 1] = np.sin(aa) * inc; f[j, 2] = 0.72 + 0.16 * np.sin(i * 0.7 + j * 3.3)
        cx = pos[i, 0]; cy = pos[i, 1]
        for yy in range(int(cy) - b, int(cy) + b + 1):
            for xx in range(int(cx) - b, int(cx) + b + 1):
                dx = xx - cx; dy = yy - cy
                u = (dx * ca + dy * sa) / (r[i] * asp[i]); v = (-dx * sa + dy * ca) / r[i]
                a = np.arctan2(v, u)
                ro = 1 + 0.09 * np.sin(2 * a + s1) + 0.07 * np.sin(3 * a + s2) + 0.04 * np.sin(5 * a + s3)
                u /= ro; v /= ro
                d = u * u + v * v
                if d >= 1: continue
                h = (1 - d ** (power * .5)) ** (1 / power)
                for j in range(facets):
                    # plane cuts give chipped, flat-topped stones
                    p = (f[j, 2] - u * f[j, 0] - v * f[j, 1]) / 0.72
                    if p < h: h = h * 0.12 + p * 0.88
                if h <= 0: continue
                tx = tex[(yy + i * 31) % 512, (xx + i * 17) % 512]
                zz = sink[i] + h * hgt[i] + tx * min(r[i], 40.) * 0.018
                px = xx % n; py = yy % n
                if zz > H[py, px]:
                    H[py, px] = zz; M[py, px] = mid
                    k = 1 + 0.17 * tx + 0.10 * tex[(yy * 3 + i) % 512, (xx * 3) % 512]
                    k *= 0.72 + 0.32 * min(1.0, h * 1.5)
                    for c in range(3): C[py, px, c] = col[i, c] * k

# ---------------------------------------------------------------- finishing
def ao_from(H, scales=((3, .5), (9, .55), (28, .5)), k=1.0):
    ao = np.ones_like(H)
    for s, w in scales:
        d = (blur(H, s) - H) / s
        ao *= 1 / (1 + np.maximum(0, d) * w * 2.2 * k)
    return ao

def normals(H, strength=1.0):
    dx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * .5 * strength
    dy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * .5 * strength
    nrm = np.stack([-dx, dy, np.ones_like(H)], -1)    # image row 0 = top (v=1): +Y up in the picture
    return nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)

def down2(a):
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * .25

def flatten_low(C, sigma, keep):
    """damp large-scale brightness blobs that would show up as tiling"""
    low = blur(C, sigma); m = C.mean((0, 1), keepdims=True)
    return C * (m / low) ** (1 - keep)

def save_set(path, C, H, strength=1.0, q=82, qn=82, hq=80, mean=None, hclip=(0.5, 99.5)):
    n = H.shape[0]
    N = normals(H, strength)
    while N.shape[0] > 1024:
        N = down2(N); C = down2(C)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    if mean is not None:
        C = C * (np.asarray(mean, np.float32) / C.mean((0, 1)))
    im = (to_srgb(C) * 255 + .5).clip(0, 255).astype(np.uint8)
    Image.fromarray(im).save(path + "_c.jpg", quality=q, subsampling=2, optimize=True, progressive=True)
    Image.fromarray(((N * .5 + .5) * 255 + .5).clip(0, 255).astype(np.uint8)).save(path + "_n.jpg", quality=qn, subsampling=0, optimize=True, progressive=True)
    a, b = np.percentile(H, hclip); h = np.clip((H - a) / (b - a), 0, 1)
    while h.shape[0] > 512: h = down2(h)
    Image.fromarray((h * 255 + .5).astype(np.uint8)).save(path + "_h.jpg", quality=hq, optimize=True)

@njit(parallel=True, fastmath=True, cache=True)
def facets(n, pts, g, h, c, ncell, dx, dy, sx, sy):
    """continuous chipped-rock relief: upper envelope of tilted parabolic caps, one per point. sx, sy squeeze the metric"""
    head = -np.ones((ncell, ncell), np.int32); nxt = -np.ones(len(pts), np.int32); cs = n / ncell
    for i in range(len(pts)):
        cx = int(pts[i, 0] / cs) % ncell; cy = int(pts[i, 1] / cs) % ncell
        nxt[i] = head[cy, cx]; head[cy, cx] = i
    o = np.zeros((n, n), np.float32); gap = np.zeros((n, n), np.float32); ids = np.zeros((n, n), np.int32)
    for y in prange(n):
        for x in range(n):
            px = (x + dx[y, x]) % n; py = (y + dy[y, x]) % n; cx = int(px / cs); cy = int(py / cs); b = -1e9; b2 = -1e9; bi = 0
            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    j = head[(cy + oy) % ncell, (cx + ox) % ncell]
                    while j >= 0:
                        ax = px - pts[j, 0]; ay = py - pts[j, 1]; ax -= n * np.round(ax / n); ay -= n * np.round(ay / n)
                        v = h[j] + g[j, 0] * ax + g[j, 1] * ay - c * ((ax * sx) ** 2 + (ay * sy) ** 2)
                        if v > b: b2 = b; b = v; bi = j
                        elif v > b2: b2 = v
                        j = nxt[j]
            o[y, x] = b; gap[y, x] = b - b2; ids[y, x] = bi
    return o, gap, ids
