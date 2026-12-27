"""Bark: 512 px periodic albedo + normal per species (u wraps round the trunk, v runs up it; one tile is ~1.2 m)."""
from .tex import *
N = 1024
def _ridges(seed, nx, ny, stretch, wob, wid):
    """long vertical plates split by furrows"""
    dx = fbm(N, 1.7, 2, 40, seed) * wob + fbm(N, 1.2, 12, 120, seed + 1) * wob * .12; dy = fbm(N, 1.7, 2, 40, seed + 2) * wob
    p = grid_points(nx, ny, .9, seed + 3, N); ids, f1, ed = voronoi(N, p, max(4, min(nx, ny)), dx, dy, 1.0, stretch); return ids, ed, smooth(0, wid, ed), len(p)
def make(kind):
    r = np.random.default_rng(7); f = fbm(N, .6, 40, 450, 11); g = fbm(N, 1.3, 4, 60, 12); fib = fbm(N, 1.0, 12, 400, 13, (.55, 5.)); base = np.ones((N, N, 3), np.float32)
    if kind in ("oak", "acacia", "pine"):
        a = dict(oak=(14, 4, .24, 15, 26), acacia=(15, 6, .34, 15, 22), pine=(9, 6, .48, 14, 15))[kind]; ids, ed, h, m = _ridges(dict(oak=20, acacia=30, pine=40)[kind], *a); _, e2, h2, _ = _ridges(50, a[0] * 2, a[1] * 3, a[2] * 1.2, a[3] * .8, 7)
        t = r.uniform(-1, 1, (m, 3))[ids]; H = h ** .8 * 30 + h * h2 * 5 + t[..., 0] * 5 * h + fib * 2.4 + f * 1.3 + g * 2
        lo, mid, hi = dict(oak=(srgb(66, 54, 43), srgb(100, 85, 68), srgb(146, 130, 108)), acacia=(srgb(68, 54, 42), srgb(112, 90, 68), srgb(160, 138, 108)), pine=(srgb(62, 45, 36), srgb(112, 80, 60), srgb(158, 122, 94)))[kind]
        if kind == "pine": st = np.abs(((H * .11 + g * .4) % 1) - .5); H += st * 5; C = mix(mix(base * lo, mid, smooth(.0, .7, h)), hi, np.clip(.30 + .22 * f + st + t[..., 1] * .25, 0, 1) * h)
        else: C = mix(mix(base * lo, mid, smooth(.05, .8, h)), hi, np.clip(.26 + .16 * f + .14 * fib + t[..., 1] * .2, 0, 1) * smooth(.4, 1, h))
        ls = smooth(.9, 1.6, fbm(N, 1.2, 4, 120, 14)); C = mix(C, srgb(132, 140, 104) if kind != "acacia" else srgb(168, 152, 120), ls * h * .5)
        if kind == "oak": C = mix(C, srgb(78, 92, 40), smooth(.7, 1.6, fbm(N, 1.3, 3, 70, 15)) * .5)
        s = .62
    elif kind == "birch":
        pk = fbm(N, 1.2, 5, 200, 60, (3.0, .6)); le = smooth(1.35, 1.7, fbm(N, 1.2, 14, 160, 61, (4.0, .8))); sc = smooth(1.5, 1.95, fbm(N, 1.7, 2.5, 60, 62, (.8, 1.2)) + .25 * fbm(N, 1., 10, 100, 63))
        H = pk * 1.6 + le * 3.5 + sc * (6 + 6 * fbm(N, 1.2, 8, 120, 64)) + f * .6; C = mix(base * srgb(222, 216, 204), srgb(196, 184, 168), np.clip(.4 + .3 * pk, 0, 1)); C = mix(C, srgb(214, 182, 154), smooth(.8, 1.8, g) * .4); C = mix(C, srgb(74, 62, 54), le * .85); C = mix(C, srgb(46, 40, 37), sc * .95); C = C * (1 + .05 * f)[..., None]; s = .7
    elif kind == "dead":
        cr = np.abs(warp(fbm(N, 1.4, 5, 60, 70, (.8, 6.)), fbm(N, 1.7, 2, 20, 71) * 14, fbm(N, 1.7, 2, 20, 71) * 0)); c = np.exp(-cr / .06) * smooth(-.3, .8, fbm(N, 1.4, 2, 14, 72)); pl = smooth(.2, .5, fbm(N, 1.4, 2, 40, 73, (.5, 1.6)))
        H = fib * 3.2 + g * 3 - c * 16 + pl * 7 + f; C = mix(base * srgb(138, 128, 116), srgb(172, 164, 152), np.clip(.5 + .25 * fib + .1 * f, 0, 1)); C = mix(C, srgb(92, 78, 64), pl * .7); C = mix(C, srgb(44, 38, 34), c * .85); s = .7
    elif kind == "twisted":
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); w = fbm(N, 1.7, 1.5, 16, 80); ph = 2 * np.pi * (xx * 7 + yy * 3) / N + w * 1.7; rg = (np.abs(np.sin(ph * .5)) ** .6); ph2 = 2 * np.pi * (xx * 19 + yy * 6) / N + w * 5; r2 = np.abs(np.sin(ph2 * .5)) ** .7
        kn = smooth(1.5, 2.1, fbm(N, 1.7, 3, 14, 81)); H = rg * 26 + r2 * 7 + fib * 1.6 + f * 1.5 - kn * 16; C = mix(base * srgb(28, 23, 25), srgb(82, 70, 72), smooth(.2, 1, rg) * (.6 + .4 * r2)); C = mix(C, srgb(120, 106, 98), smooth(.86, 1.0, rg) * np.clip(.4 + .3 * f, 0, 1))
        C = mix(C, srgb(112, 128, 44), np.exp(-(rg / .22) ** 2) * smooth(-.1, 1.2, fbm(N, 1.4, 2, 20, 82)) * .8); C = mix(C, srgb(96, 30, 30), kn * .6); s = .65
    else:  # elder
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); w = fbm(N, 1.8, 1.5, 14, 90); ph = 2 * np.pi * (xx * 6 + yy * 1) / N + w * 1.1; rg = (np.sin(ph) * .5 + .5) ** .8; r2 = np.abs(np.sin(2 * np.pi * (xx * 17 + yy * 2) / N + w * 2.6)) ** .7
        H = rg * 26 + r2 * 6 + fib * 2 + f * .9 + g * 2; C = mix(base * srgb(112, 105, 91), srgb(166, 160, 143), np.clip(rg * .75 + r2 * .2 + .08 * f, 0, 1)); C = mix(C, srgb(204, 196, 172), smooth(.8, 1.2, rg + .1 * fib) * .5); ms = smooth(.7, 1.7, fbm(N, 1.4, 3, 80, 91) + .8 * (1 - rg) - .3); C = mix(C, srgb(84, 98, 54), ms * .6); H += ms * 4 * (1 + .3 * f); C = mix(C, srgb(206, 176, 96), np.exp(-((rg - .5) / .05) ** 2) * smooth(.6, 1.6, g) * .35); s = .6
    H = H.astype(np.float32); C = C * ao_from(H, k=.5)[..., None]; C = C * dict(oak=1.25, pine=1.15, acacia=1.2, twisted=1.45).get(kind, 1.); n = down2(normals(blur(H, .8), s)); n /= np.linalg.norm(n, axis=-1, keepdims=True); c = down2(C)
    return (to_srgb(c) * 255 + .5).clip(0, 255).astype(np.uint8), ((n * .5 + .5) * 255 + .5).clip(0, 255).astype(np.uint8)
