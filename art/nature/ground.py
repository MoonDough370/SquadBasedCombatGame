"""Terrain texture sets. 4x4 m tiles, painted by scattering thousands of modelled blades, leaves,
twigs and stones into a wrapping z-buffer at 2048 px and resolving to 1024.
usage: python ground.py [names...]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.tex import *
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../game/assets/nature/ground"))
N = 2048; S = N / 4.0     # px per metre
T512 = np.clip(fbm(512, 1.0, 4, 200, 99), -2.5, 2.5) * .55
Tfine = np.clip(fbm(512, .4, 20, 256, 98), -2.5, 2.5) * .55

def rnd(seed): return np.random.default_rng(seed)
def samp(m, p): return m[(p[:, 1].astype(int)) % N, (p[:, 0].astype(int)) % N]

def pick(pal, w, m, r, vary=.12, hue=.05):
    pal = np.asarray(pal, np.float32); i = r.choice(len(pal), m, p=np.asarray(w) / np.sum(w))
    c = pal[i] * np.exp(r.normal(0, vary, (m, 1))) * np.exp(r.normal(0, hue, (m, 3)))
    return c.astype(np.float32)

def scatter(m, r, dens=None, power=1.0):
    p = r.random((int(m), 2)) * N
    if dens is not None:
        p = p[r.random(len(p)) < samp(dens, p) ** power]
    return p

def grass(H, C, r, m, length, width, zr, pal0, pal1, w, dens=None, clump=26, lean=None, lift=.35, base=None, spread=1.0, droop=1.0):
    """tussocks: blades fan out of clump centres. lengths in metres"""
    nc = max(1, int(m / clump)); cc = scatter(nc * 1.0, r, dens)
    k = np.repeat(np.arange(len(cc)), clump); mm = len(k)
    if mm == 0: return
    ca = r.random(len(cc)) * 6.283; cs = np.exp(r.normal(0, .22, len(cc))); cz = r.random(len(cc))
    p = cc[k] + r.normal(0, .018 * S * spread, (mm, 2)) * cs[k][:, None]
    d = p - cc[k]
    a = np.arctan2(d[:, 1], d[:, 0]) + r.normal(0, .55, mm)
    if lean is not None: a = np.where(r.random(mm) < .45, lean + r.normal(0, .5, mm), a)
    L = length * S * cs[k] * np.exp(r.normal(0, .28, mm)); L = np.minimum(L, .30 * S)
    a2 = a + r.normal(0, .45, mm)
    e = np.stack([np.cos(a), np.sin(a)], -1); e2 = np.stack([np.cos(a2), np.sin(a2)], -1)
    P = np.zeros((mm, 3, 2)); P[:, 0] = p; P[:, 1] = p + e * L[:, None] * .5; P[:, 2] = P[:, 1] + e2 * L[:, None] * .5
    b = samp(base, p) if base is not None else 0
    z0 = b + (zr[0] + (zr[1] - zr[0]) * (cz[k] * .6 + r.random(mm) * .4)) * S * .3
    Z = np.stack([z0, z0 + L * lift, z0 + L * lift * (1.15 - .75 * droop * r.random(mm))], -1)
    W = width * S * np.exp(r.normal(0, .22, mm))
    i = r.choice(len(pal0), len(cc), p=np.asarray(w) / np.sum(w))[k]
    j = np.where(r.random(mm) < .3, r.choice(len(pal0), mm, p=np.asarray(w) / np.sum(w)), i)
    v = np.exp(r.normal(0, .13, (mm, 1))) * np.exp(r.normal(0, .10, len(cc)))[k][:, None] * np.exp(r.normal(0, .05, (mm, 3)))
    C0 = (np.asarray(pal0)[j] * v).astype(np.float32); C1 = (np.asarray(pal1)[j] * v).astype(np.float32)
    o = np.argsort(r.random(mm))
    blades(H, C, P[o], W[o], Z[o], C0[o], C1[o], 1, T512)

def twigs(H, C, r, m, lmin, lmax, w, z, pal, dens=None, branch=True, base=None):
    p = scatter(m, r, dens); m = len(p)
    if m == 0: return
    L = r.uniform(lmin, lmax, m) * S; a = r.random(m) * 6.283
    e = np.stack([np.cos(a), np.sin(a)], -1); q = np.stack([-e[:, 1], e[:, 0]], -1)
    P = np.stack([p - e * L[:, None] * .5, p + q * (r.normal(0, .10, m) * L)[:, None], p + e * L[:, None] * .5], 1)
    W = w * S * np.exp(r.normal(0, .3, m)); zz = (samp(base, p) if base is not None else 0) + z * S * r.uniform(.5, 1, m)
    Z = np.stack([zz, zz + W * .3, zz], -1); c = pick(pal, np.ones(len(pal)), m, r, .2)
    blades(H, C, P, W, Z, c, c * .9, 0, Tfine)
    if branch:
        for s in (0.3, .62):
            u = 1 - s; o = u * u * P[:, 0] + 2 * u * s * P[:, 1] + s * s * P[:, 2]
            b = a + r.choice([-1, 1], m) * r.uniform(.5, 1.0, m); f = np.stack([np.cos(b), np.sin(b)], -1) * (L * r.uniform(.15, .42, m))[:, None]
            blades(H, C, np.stack([o, o + f * .5 + r.normal(0, 2, (m, 2)), o + f], 1), W * .6, Z, c, c * .9, 0, Tfine)

def pebbles(H, C, M, r, m, rmin, rmax, pal, base, dens=None, embed=.35, power=2.4, facets=4, mid=1, pts=None, alpha=2.2, flat=.62):
    p = scatter(m, r, dens) if pts is None else pts; m = len(p)
    if m == 0: return
    u = r.random(m); R = (rmin * (1 - u * (1 - (rmin / rmax) ** alpha)) ** (-1 / alpha)) * S
    h = R * r.uniform(flat * .75, flat * 1.2, m); o = np.argsort(R)
    c = pick(pal, np.ones(len(pal)), m, r, .16, .04)
    stones(H, C, M, p[o], R[o], r.uniform(1., 1.45, m)[o], r.random(m)[o] * 6.283, h[o], (samp(base, p) - embed * h)[o], c[o], T512, power, facets, mid)

def leafs(H, C, r, m, smin, smax, kinds, z, pal, vein, w, dens=None, base=None, curl=.5, tilt=.18):
    p = scatter(m, r, dens); m = len(p)
    zz = (samp(base, p) if base is not None else 0) + r.uniform(z[0], z[1], m) * S
    i = r.choice(len(pal), m, p=np.asarray(w) / np.sum(w)); v = np.exp(r.normal(0, .16, (m, 1))) * np.exp(r.normal(0, .06, (m, 3)))
    o = np.argsort(zz)
    leaves(H, C, p[o], r.random(m)[o] * 6.283, (r.uniform(smin, smax, m) * S)[o], r.choice(kinds, m)[o], zz[o], r.normal(0, tilt, (m, 2))[o],
           (r.normal(.2, .6, m) * curl)[o], (np.asarray(pal)[i] * v).astype(np.float32)[o], (np.asarray(vein)[i] * v).astype(np.float32)[o], T512)

def soil(seed, a, b, c, rough=1.0):
    """crumbly earth: height + colour"""
    big = fbm(N, 1.5, 2, 24, seed); med = fbm(N, 1.0, 16, 160, seed + 1); fin = fbm(N, .5, 120, 700, seed + 2)
    cr = np.maximum(0, fbm(N, .8, 30, 220, seed + 3))
    H = (big * 3.2 + med * 2.2 + cr * 2.0 + fin * .9) * rough
    t = np.clip(.5 + .22 * med + .16 * fin + .12 * big, 0, 1); C = mix(np.broadcast_to(a, (N, N, 3)), b, t)
    C = mix(C, c, np.clip(cr * .35 + .15 * fbm(N, 1.2, 3, 60, seed + 4), 0, 1))
    return H.astype(np.float32), (C * (1 + .10 * fin)[..., None]).astype(np.float32)

# ---------------------------------------------------------------- the nine sets
def meadow():
    r = rnd(11); H, C = soil(100, srgb(58, 46, 30), srgb(88, 72, 46), srgb(112, 96, 64)); M = np.zeros((N, N), np.uint8); H0 = H.copy()
    pebbles(H, C, M, r, 2200, .004, .02, [srgb(120, 112, 98), srgb(98, 88, 74), srgb(140, 130, 112)], H0)
    cover = fbm(N, .9, 9, 60, 5); dens = smooth(-2.1, -.9, cover).astype(np.float32)
    lush = fbm(N, 1.3, 2.5, 12, 6)
    G0 = [srgb(44, 58, 22), srgb(52, 66, 26), srgb(60, 66, 28), srgb(38, 54, 26)]; G1 = [srgb(98, 124, 46), srgb(118, 138, 54), srgb(140, 142, 66), srgb(82, 114, 50)]
    D0 = [srgb(96, 82, 50), srgb(78, 70, 40)]; D1 = [srgb(168, 150, 98), srgb(140, 130, 78)]
    grass(H, C, r, 26000, .06, .009, (0, .02), D0, D1, [1, 1], dens, lift=.12, base=H0)
    grass(H, C, r, 60000, .075, .010, (.0, .05), G0, G1, [3, 2, 1, 3], dens, lift=.28, base=H0)
    # clover: three heart-ish leaflets on low stems, in soft patches
    cl = smooth(.25, .8, fbm(N, 1.2, 6, 24, 7)).astype(np.float32)
    p = scatter(12000, r, cl); m = len(p); a = r.random(m) * 6.283; sz = r.uniform(.014, .022, m) * S
    zc = samp(H0, p) + r.uniform(.035, .072, m) * S
    g = pick([srgb(66, 104, 42), srgb(78, 118, 50), srgb(58, 92, 44)], [1, 1, 1], m, r, .12)
    for k in range(3):
        b = a + k * 2.094; q = p + np.stack([np.cos(b), np.sin(b)], -1) * sz[:, None] * .52
        stones(H, C, M, q, sz * .50, np.full(m, 1.12), b, sz * .16, zc + r.normal(0, 1, m), g * np.exp(r.normal(0, .06, (m, 1))).astype(np.float32), T512 * .5, 2.0, 0, 2)
        q2 = p + np.stack([np.cos(b), np.sin(b)], -1) * sz[:, None] * .50     # pale chevron
        stones(H, C, M, q2, sz * .17, np.full(m, .45), b, sz * .20, zc + sz * .06, (g * 1.45).astype(np.float32), T512 * .3, 2.0, 0, 2)
    grass(H, C, r, 52000, .085, .0095, (.02, .085), G0, G1, [3, 3, 2, 2], dens * (1 - .72 * cl), lift=.34, base=H0)
    grass(H, C, r, 9000, .11, .0085, (.06, .10), G0, [c * 1.12 for c in G1], [2, 3, 3, 1], dens * (1 - .6 * cl) * smooth(-.6, .8, lush), lift=.36, base=H0, clump=14)
    grass(H, C, r, 2600, .09, .008, (.06, .10), D0, D1, [1, 1], dens, lift=.3, base=H0, clump=7)
    # tiny daisies / buttercups, sparse
    p = scatter(120, r, dens); m = len(p); z = samp(blur(H, 3), p) + 6
    wht = r.random(m) < .6
    for k in range(7):
        b = k * .8976 + 1; q = p + np.array([np.cos(b), np.sin(b)]) * 4.6
        stones(H, C, M, q, np.full(m, 2.3), np.full(m, 1.7), np.full(m, b), np.full(m, 1.), z, np.where(wht[:, None], srgb(226, 222, 210), srgb(214, 178, 42)).astype(np.float32), T512 * .3, 2., 0, 3)
    stones(H, C, M, p, np.full(m, 2.6), np.ones(m), np.zeros(m), np.full(m, 2.5), z, np.tile(srgb(206, 160, 40), (m, 1)).astype(np.float32), T512, 2., 0, 3)
    C = C * (1 + .10 * lush[..., None] * np.array([1.1, .8, .2], np.float32))
    return H, C, dict(ao=1.0, mean=srgb(88, 104, 48), strength=.5)

def drygrass():
    r = rnd(21); H, C = soil(200, srgb(96, 72, 46), srgb(140, 110, 74), srgb(166, 138, 98)); M = np.zeros((N, N), np.uint8); H0 = H.copy()
    pebbles(H, C, M, r, 5200, .004, .035, [srgb(150, 134, 110), srgb(124, 106, 84), srgb(168, 152, 128), srgb(132, 96, 70)], H0)
    dens = smooth(-1.0, .1, fbm(N, 1.3, 4, 30, 25)).astype(np.float32)
    D0 = [srgb(92, 72, 38), srgb(108, 86, 48), srgb(84, 78, 38), srgb(116, 84, 52)]; D1 = [srgb(188, 162, 100), srgb(206, 182, 124), srgb(150, 144, 78), srgb(178, 138, 86)]
    twigs(H, C, r, 420, .04, .16, .005, .012, [srgb(96, 76, 54), srgb(132, 112, 84)], base=H0)
    grass(H, C, r, 26000, .07, .0075, (0, .015), D0, D1, [2, 2, 1, 1], dens, lift=.10, base=H0, spread=1.4)
    grass(H, C, r, 46000, .10, .0075, (0, .05), D0, D1, [3, 3, 2, 1], dens, lift=.28, base=H0, spread=.9)
    grass(H, C, r, 22000, .125, .007, (.02, .08), D0, D1, [3, 4, 1.4, 1], dens * smooth(-.4, .8, fbm(N, 1.2, 5, 30, 27)), lift=.36, base=H0, spread=.7, clump=34)
    return H, C, dict(ao=1.0, mean=srgb(142, 122, 80), strength=.5)

def forest():
    r = rnd(31); H, C = soil(300, srgb(38, 28, 20), srgb(62, 46, 32), srgb(84, 64, 44)); M = np.zeros((N, N), np.uint8); H0 = H.copy()
    moss = smooth(.45, 1.15, fbm(N, 1.4, 3, 40, 35)).astype(np.float32)
    H += moss * 7 * (1 + .25 * fbm(N, 1., 30, 150, 36))
    pebbles(H, C, M, r, 500, .01, .05, [srgb(104, 100, 90), srgb(84, 80, 70)], H0)
    B = [srgb(112, 82, 52), srgb(134, 98, 60), srgb(90, 64, 44), srgb(154, 124, 82), srgb(74, 56, 42), srgb(122, 74, 44), srgb(118, 112, 66)]
    V = [srgb(176, 136, 90), srgb(196, 150, 92), srgb(140, 104, 70), srgb(204, 172, 120), srgb(110, 84, 62), srgb(186, 118, 66), srgb(170, 160, 100)]
    leafs(H, C, r, 5200, .04, .085, [0, 1, 2], (0, .012), B, V, [1, .5, 3, .4, 4, .6, .2], None, H0, .3, .10)
    leafs(H, C, r, 2600, .05, .10, [0, 0, 1, 2, 3], (.01, .03), B, V, [2, 1.2, 2, 1, 2, .8, .3], 1 - .75 * moss, H0, .5)
    # moss cushions: dense tiny shoots
    p = scatter(150000, r, moss); m = len(p); a = r.random(m) * 6.283; L = r.uniform(3.5, 9, m); e = np.stack([np.cos(a), np.sin(a)], -1) * L[:, None]
    z = samp(H, p) * .35 + samp(H0, p) * .65 + r.uniform(5, 13, m) * samp(moss, p) + 2
    g = pick([srgb(88, 96, 42), srgb(106, 112, 50), srgb(70, 82, 38), srgb(124, 122, 58)], [2, 1.5, 2, .6], m, r, .15)
    blades(H, C, np.stack([p, p + e * .5, p + e], 1), np.full(m, 3.0), np.stack([z, z + L * .5, z + L * .7], -1), g * .42, g, 1, T512)
    leafs(H, C, r, 800, .05, .105, [0, 0, 1, 3], (.032, .055), B, V, [2, 2, 1, 2, .4, 1, .7], 1 - .55 * moss, H0, .6)
    twigs(H, C, r, 330, .06, .34, .0075, .045, [srgb(74, 58, 44), srgb(102, 84, 66), srgb(58, 46, 36), srgb(122, 112, 98)], base=H0)
    twigs(H, C, r, 1100, .015, .07, .0035, .04, [srgb(84, 62, 42), srgb(112, 86, 58)], base=H0, branch=False)
    G0 = [srgb(40, 58, 22), srgb(48, 62, 24)]; G1 = [srgb(92, 122, 46), srgb(112, 132, 56)]
    grass(H, C, r, 1500, .085, .008, (.03, .06), G0, G1, [1, 1], None, lift=.35, base=H0, clump=9)
    return H, C, dict(ao=1.1, mean=srgb(88, 74, 50), strength=.5)

def mud():
    r = rnd(41); H, C = soil(400, srgb(62, 46, 32), srgb(92, 70, 48), srgb(116, 92, 66), 1.15); M = np.zeros((N, N), np.uint8)
    H += fbm(N, 1.8, 2, 14, 41) * 4
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); wet = np.zeros((N, N), np.float32)
    lx = fbm(N, 1.2, 6, 60, 43) * 3; ly = fbm(N, 1.2, 6, 60, 44) * 3
    def stamp(cx, cy, a, L, fn, depth):
        nonlocal H
        R = int(L * 1.6); ix = (np.arange(int(cx) - R, int(cx) + R)) % N; iy = (np.arange(int(cy) - R, int(cy) + R)) % N
        g = np.ix_(iy, ix); X, Y = np.meshgrid(np.arange(-R, R), np.arange(-R, R)); X = X + lx[g]; Y = Y + ly[g]
        u = (X * np.cos(a) + Y * np.sin(a)) / L; v = (-X * np.sin(a) + Y * np.cos(a)) / L
        d = fn(u, v)                                   # signed distance in units of L, <0 inside
        ins = smooth(.05, -.07, d); rim = np.exp(-((d - .10) / .085) ** 2)
        low = H[g] * .35 - depth
        H[g] = H[g] * (1 - ins) + low * ins + rim * depth * .55; wet[g] = np.maximum(wet[g], ins)
        return u, v, ins, g
    def boot(u, v):
        s = np.hypot(np.maximum(np.abs(u - .13) - .17, 0), v / 1.0) - .175 + .02 * u
        h = np.hypot(np.maximum(np.abs(u + .30) - .05, 0), v) - .135
        return np.minimum(s, h)
    def hoof(u, v):
        ring = np.abs(np.hypot(u, v * 1.08) - .34) - .11
        ring = np.where((u < -.18) & (np.abs(v) < .25), .25, ring); frog = np.maximum(np.abs(v) - (.12 - .28 * (u + .05)) * .7, np.abs(u + .1) - .22)
        return np.minimum(ring, frog + .02)
    pts = lloyd(r.random((118, 2)) * N, N, 1)
    for k, (cx, cy) in enumerate(pts):
        a = r.normal(1.2, .5) + (3.1416 if r.random() < .3 else 0)
        if k % 5 < 3:
            u, v, ins, g = stamp(cx, cy, a, .29 * S, boot, r.uniform(5, 10))
            if k % 2: H[g] += ins * 1.6 * (np.sin(u * 95) > .2) * (np.abs(v) < .13)    # hobnail bars
        else: stamp(cx, cy, a, .17 * S, hoof, r.uniform(6, 11))
    H = H + fbm(N, .6, 90, 600, 47) * .8; H0 = blur(H, 1.2)
    lo = smooth(2, -12, H0); wetm = np.clip(lo * .8 + wet * .25, 0, 1)
    C = C * (1 - .42 * wetm)[..., None]; H = mix(H, H0, wetm * .6)
    crumb = 6500
    pebbles(H, C, M, r, crumb, .004, .016, [srgb(98, 76, 54), srgb(82, 62, 44), srgb(118, 94, 68)], H0, embed=.2)
    pebbles(H, C, M, r, 1500, .008, .055, [srgb(114, 102, 86), srgb(96, 84, 70), srgb(130, 118, 100), srgb(108, 84, 66)], H0, 1 - .7 * wet, embed=.42)
    twigs(H, C, r, 240, .03, .13, .004, .01, [srgb(150, 126, 82), srgb(92, 74, 52)], base=H0, branch=False)
    D0 = [srgb(72, 66, 34), srgb(104, 86, 50)]; D1 = [srgb(116, 116, 56), srgb(172, 150, 98)]
    gd = smooth(.7, 1.4, fbm(N, 1.3, 4, 30, 45)).astype(np.float32) * (1 - .8 * wet)
    grass(H, C, r, 6500, .065, .0085, (0, .015), D0, D1, [1, 1.3], gd, lift=.16, base=H0, clump=12, spread=1.5)
    grass(H, C, r, 900, .06, .0075, (0, .01), D0, D1, [1, 2], None, lift=.08, base=H0, clump=2)
    return H, C, dict(ao=.9, mean=srgb(92, 74, 54), strength=.62)

def rock():
    r = rnd(51); yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    w = fbm(N, 2.0, 1.5, 24, 51) * 30 + fbm(N, 1.4, 8, 120, 52) * 7
    d1 = fbm(N, 1.5, 3, 100, 56) * 16; d2 = fbm(N, 1.5, 3, 100, 57) * 9 + w
    def oct(nx, ny, seed, hs, gs, c, sx, sy, k=1.):
        q = grid_points(nx, ny, 1., seed, N); m = len(q)
        return facets(N, q, r.normal(0, gs, (m, 2)) * [.7, 1.], r.normal(0, hs, m), c, max(5, min(nx, ny)), d1 * k, d2 * k, sx, sy)
    A, ga, ia = oct(6, 15, 53, 20, .10, .0030, .34, 1.25)            # big ledges
    B, gb, ib = oct(17, 40, 54, 9, .18, .0060, .5, 1.3)              # blocks
    D, gd, _ = oct(64, 110, 55, 3.0, .25, .020, .7, 1.2, .8)         # chips
    lum = fbm(N, 1.2, 3, 18, 58); chip = smooth(-.9, .9, lum)
    # bedding: overhanging sawtooth courses, irregular spacing (periodic), fading in and out
    nb = 19; th = r.uniform(.35, 1.7, nb); e = np.concatenate([[0], np.cumsum(th) / th.sum()]) * N
    y = (yy + w * 1.0 + d1 * .25) % N; bi = np.clip(np.searchsorted(e, y, side="right") - 1, 0, nb - 1); tk = (e[bi + 1] - e[bi]); loc = (y - e[bi]) / tk
    bed = (1 - loc) ** 1.6 * np.minimum(tk, 130) * .13 * smooth(0, 5, loc * tk); bedm = smooth(-1.2, .5, fbm(N, 1.4, 2, 14, 59))
    fine = np.abs(((y / N * 97 + .8 * fbm(N, 1.4, 3, 60, 60)) % 1) - .5) * 2; finem = smooth(.1, 1.2, fbm(N, 1.3, 2, 16, 61))
    H = A * .9 + B * .85 + D * (.35 + .65 * chip) + bed * bedm + fine * 2.4 * finem
    cr = np.abs(warp(fbm(N, 1.7, 3, 60, 62, (1.0, .5)), d1, d2 * .3)); crm = smooth(.2, 1.1, fbm(N, 1.3, 2, 20, 63)); H -= np.exp(-cr / .016) * 9 * crm
    H += fbm(N, 1.5, 8, 260, 64) * 2.6 + fbm(N, .5, 130, 800, 65) * .85; H = H.astype(np.float32)
    f = fbm(N, .6, 60, 700, 66)
    tint = np.exp(r.normal(0, .075, 6 * 15))[ia] * np.exp(r.normal(0, .06, 17 * 40))[ib]; warm = blur(r.normal(0, 1, nb)[bi].astype(np.float32), 12)
    C = mix(np.broadcast_to(srgb(126, 122, 116), (N, N, 3)), srgb(148, 134, 114), np.clip(.45 + .09 * warm + .12 * f, 0, 1)) * (tint * (1 + .10 * f + .05 * (fine - .5) * finem))[..., None]
    C = mix(C, srgb(138, 104, 74), smooth(.7, 1.8, fbm(N, 1.4, 3, 90, 67)) * .34)
    cav = smooth(0, 7, blur(H, 9) - H); C = mix(C, srgb(62, 56, 48), cav * .5)
    C = mix(C, srgb(186, 180, 166), smooth(1.5, 7, H - blur(H, 6)) * .45)
    C = C * (1 - .26 * smooth(.5, 1.8, fbm(N, 1.2, 4, 80, 68, (.8, 6.))))[..., None]      # water stains
    up = smooth(-1, 6, H - blur(H, 25))
    C = mix(C, srgb(166, 168, 140), smooth(1.05, 1.4, fbm(N, 1.1, 8, 160, 69)) * up * .5); C = mix(C, srgb(168, 140, 76), smooth(1.7, 1.95, fbm(N, 1.1, 10, 160, 70)) * .4)
    C = mix(C, srgb(84, 92, 48), smooth(1.2, 1.9, fbm(N, 1.3, 4, 120, 71) + .4 * cav) * .55)      # moss in the ledges
    return H, C.astype(np.float32), dict(ao=.6, mean=srgb(122, 116, 106), strength=.8)

def snow():
    r = rnd(71)
    w = fbm(N, 1.7, 2, 20, 71)
    H = fbm(N, 2.0, 2.5, 22, 72, (.8, 1.3)) * 10
    a = warp(fbm(N, 1.5, 5, 60, 73, (.45, 1.9)), w * 26, w * 14); H += blur(np.maximum(a, -.5), 2.0) * 4.0 * smooth(-1.6, .6, fbm(N, 1.3, 3, 12, 74))   # sastrugi ridges
    H += fbm(N, 1.5, 30, 260, 75) * 1.1
    H0 = H.astype(np.float32); C = np.broadcast_to(srgb(226, 231, 238), (N, N, 3)).copy(); M = np.zeros((N, N), np.uint8); H = H0.copy()
    # crumbs of crust and settled clods
    d = smooth(.0, 1.6, fbm(N, 1.2, 4, 50, 76)).astype(np.float32)
    pebbles(H, C, M, r, 9000, .003, .022, [srgb(228, 233, 240), srgb(234, 237, 242)], H0, d, embed=.45, facets=3, flat=.55)
    m = M > 0; H = np.where(m, H, H + 0)
    g = fbm(N, .15, 200, 1000, 77); H += g * .55
    conc = blur(H, 14) - H; C = C * (1 - .035 * np.clip(conc * .35, -1, 2.5))[..., None]
    C = mix(C, srgb(186, 204, 230), smooth(1, 7, conc) * .55); C *= (1 + .035 * g)[..., None]
    p = scatter(5200, r).astype(int); C[p[:, 1], p[:, 0]] = 1.0; C[p[:, 1], (p[:, 0] + 1) % N] = 1.0; C[(p[:, 1] + 1) % N, p[:, 0]] = 1.0   # glints
    return H, C, dict(ao=.35, mean=srgb(216, 223, 232), strength=.8)

def sand():
    r = rnd(81); yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    w = fbm(N, 1.9, 1.4, 9, 81) * 1.25 + fbm(N, 1.5, 6, 40, 82) * .16
    ph = 2 * np.pi * (yy * 25 + xx * 6) / N + w * 2.6
    s = np.mod(ph / (2 * np.pi), 1.0); rip = np.where(s < .66, s / .66, (1 - s) / .34); rip = rip * rip * (3 - 2 * rip); rip = blur(rip.astype(np.float32), 2.5)
    amp = .35 + .65 * smooth(-1.1, .6, fbm(N, 1.5, 2, 9, 83))
    H = rip * 13 * amp + fbm(N, 2., 1.5, 14, 84) * 7 + fbm(N, 1.2, 30, 250, 85) * .5
    H0 = H.astype(np.float32); g = fbm(N, .1, 250, 1023, 86); g2 = fbm(N, .6, 60, 500, 87); H = H0 + g * .55
    C = mix(np.broadcast_to(srgb(196, 164, 116), (N, N, 3)), srgb(222, 194, 148), np.clip(rip * .55 + .22 + .1 * g2, 0, 1))
    C = C * (1 + .085 * g + .03 * g2)[..., None]; C = mix(C, srgb(168, 128, 84), smooth(.6, 2., fbm(N, 1.5, 2, 30, 88)) * .28 * (1 - rip))
    p = scatter(16000, r).astype(int); C[p[:, 1], p[:, 0]] *= .45
    C = C.astype(np.float32); H = H.astype(np.float32); M = np.zeros((N, N), np.uint8)
    P = [srgb(160, 134, 106), srgb(136, 110, 86), srgb(188, 170, 146), srgb(116, 98, 82), srgb(176, 128, 94)]
    d = smooth(-.2, 1.6, fbm(N, 1.2, 3, 20, 89)).astype(np.float32)
    pebbles(H, C, M, r, 9000, .0035, .010, P, H0, d * (1.1 - rip).clip(0, 1), embed=.25)
    pebbles(H, C, M, r, 900, .008, .04, P, H0, d, embed=.45)
    twigs(H, C, r, 40, .04, .12, .0035, .006, [srgb(150, 124, 88), srgb(110, 90, 66)], base=H0)
    return H, C, dict(ao=.5, mean=srgb(192, 163, 122), strength=.8)

def ash():
    r = rnd(91); yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    dx = fbm(N, 1.5, 3, 90, 91) * 13; dy = fbm(N, 1.5, 3, 90, 92) * 13
    p1 = lloyd(r.random((230, 2)) * N, N, 1); i1, _, e1 = voronoi(N, p1, 12, dx, dy, 1., 1.)
    p2 = lloyd(r.random((2100, 2)) * N, N, 1); i2, _, e2 = voronoi(N, p2, 36, dx * .7 + fbm(N, 1.2, 20, 120, 93) * 2, dy * .7, 1., 1.)
    big = fbm(N, 1.6, 2, 14, 94); wd = np.clip(5.0 + 2.6 * big, 1.5, 11); sub = smooth(-.3, .9, fbm(N, 1.4, 3, 20, 95))
    c1 = smooth(wd * 1.0, wd * .15, e1); c2 = smooth(2.6, .5, e2) * sub
    q = r.uniform(-1, 1, (len(p1), 3))[i1]; ddx = (xx - p1[i1, 0] + N / 2) % N - N / 2; ddy = (yy - p1[i1, 1] + N / 2) % N - N / 2
    q2 = r.uniform(-1, 1, len(p2))[i2]
    H = big * 4 + q[..., 0] * 2.5 + (q[..., 1] * ddx + q[..., 2] * ddy) * .035 + 6 * smooth(0, 34, e1) + q2 * 1.2 * sub + smooth(0, 10, e2) * 2.2 * sub
    curl = np.exp(-((e1 - wd - 5) / 6) ** 2) * 2.6; H += curl
    H += fbm(N, 1.2, 20, 220, 96) * 1.8 + fbm(N, .5, 120, 800, 97) * .9
    H = H - c1 * 24 - c2 * 6; H = H.astype(np.float32)
    f = fbm(N, .6, 60, 700, 98)
    C = mix(np.broadcast_to(srgb(50, 47, 45), (N, N, 3)), srgb(84, 79, 74), np.clip(.45 + .16 * f + .14 * big + .2 * q[..., 0] * .6, 0, 1))
    C = C * np.exp(q2 * .10 * sub)[..., None]
    C = mix(C, srgb(136, 130, 124), smooth(.55, 1.9, fbm(N, 1.3, 3, 60, 99) + .25 * f) * .5)                 # pale ash drifts
    sick = smooth(.6, 1.7, fbm(N, 1.4, 3, 40, 100)); C = mix(C, srgb(104, 112, 58), sick * .30 * (1 - c1))            # blight bloom
    C = mix(C, srgb(18, 14, 14), np.maximum(c1, c2 * .8) * .92)
    em = smooth(-.1, 1.1, fbm(N, 1.4, 2.5, 14, 101)) * smooth(wd * .62, 0, e1); C = mix(C, srgb(190, 74, 22), em * .75)      # dull embers down the cracks
    H0 = H.copy(); C = C.astype(np.float32); M = np.zeros((N, N), np.uint8); nd = (1 - c1).astype(np.float32)
    pebbles(H, C, M, r, 7500, .0035, .018, [srgb(44, 40, 40), srgb(30, 28, 28), srgb(92, 86, 82)], H0, nd, embed=.3)
    pebbles(H, C, M, r, 380, .012, .045, [srgb(62, 58, 58), srgb(84, 78, 76)], H0, nd, embed=.4, facets=6)
    twigs(H, C, r, 150, .04, .2, .006, .012, [srgb(24, 21, 20), srgb(40, 36, 34)], base=H0)
    twigs(H, C, r, 60, .02, .06, .011, .008, [srgb(178, 168, 148)], base=H0, branch=False)               # bone slivers
    return H, C, dict(ao=.8, mean=srgb(72, 68, 63), strength=.65)

def cobble():
    r = rnd(61); yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    H, C = soil(600, srgb(74, 60, 44), srgb(104, 86, 64), srgb(128, 110, 84)); H = H * .6 - 9
    g = [((i + (j % 2) * .5 + r.normal(0, .13)) / 20 * N, (j + .5 + r.normal(0, .12)) / 24 * N) for j in range(24) for i in range(20)]
    pts = lloyd(np.array(g) % N, N, 1); dx = fbm(N, 1.5, 6, 90, 61) * 4.5; dy = fbm(N, 1.5, 6, 90, 62) * 4.5
    ids, f1, ed = voronoi(N, pts, 16, dx, dy, .92, 1.05); m = len(pts)
    ddx = (xx - pts[ids, 0] + N / 2) % N - N / 2; ddy = (yy - pts[ids, 1] + N / 2) % N - N / 2
    q = r.uniform(-1, 1, (m, 4)); gap = np.clip(r.normal(6.0, 1.6, m), 3.5, 11)[ids]; e = np.maximum(ed - gap, 0)
    miss = (r.random(m) < .035)[ids]                                                   # a few stones are gone
    dome = (1 - np.exp(-e / 7.5)) * 16 + np.minimum(e, 40) * .14
    Q = q[ids]; top = dome + Q[..., 0] * 5.5 + (Q[..., 1] * ddx + Q[..., 2] * ddy) * .075 - 6
    wear = fbm(N, 1.5, 10, 120, 63); chip = np.minimum(0, fbm(N, 1.3, 12, 140, 64) + 1.5) * 4
    top = top + wear * 1.3 + chip + fbm(N, .6, 90, 700, 65) * .75; stone = (e > 0) & (~miss) & (top > H); top = np.where(stone, top, -99)
    pal = np.stack([srgb(130, 124, 114), srgb(112, 108, 102), srgb(146, 136, 120), srgb(122, 110, 98), srgb(100, 98, 96), srgb(140, 122, 104)])
    sc = pal[r.integers(0, 6, m)] * np.exp(r.normal(0, .13, (m, 1))); f = fbm(N, .5, 80, 900, 66)
    SC = sc[ids] * (1 + .10 * f + .09 * wear)[..., None]; SC = mix(SC, srgb(172, 164, 148), smooth(12, 24, dome) * smooth(-.6, 1.4, wear) * .30)
    SC = mix(SC, srgb(70, 60, 48), smooth(12, 1, e) * .55); SC = mix(SC, srgb(108, 118, 66), smooth(.9, 1.5, fbm(N, 1.2, 6, 140, 67)) * .35)
    H = np.where(stone, top, H).astype(np.float32); C = np.where(stone[..., None], SC, C).astype(np.float32); H0 = H.copy(); M = np.zeros((N, N), np.uint8)
    joint = (~stone).astype(np.float32)
    pebbles(H, C, M, r, 16000, .003, .012, [srgb(134, 124, 108), srgb(108, 96, 80), srgb(92, 76, 58)], H0, joint, embed=.3)
    jm = joint * smooth(-.3, .9, fbm(N, 1.3, 3, 20, 68)).astype(np.float32)
    p = scatter(150000, r, jm); k = len(p); a = r.random(k) * 6.283; L = r.uniform(4, 10, k); ee = np.stack([np.cos(a), np.sin(a)], -1) * L[:, None]; z = samp(H0, p) + 3
    gg = pick([srgb(82, 96, 38), srgb(100, 110, 44), srgb(66, 82, 34)], [1, 1, 1], k, r, .15)
    blades(H, C, np.stack([p, p + ee * .5, p + ee], 1), np.full(k, 3.0), np.stack([z, z + L * .5, z + L * .6], -1), gg * .45, gg, 1, T512)
    G0 = [srgb(48, 58, 24), srgb(92, 80, 46)]; G1 = [srgb(108, 124, 52), srgb(166, 148, 94)]
    grass(H, C, r, 14000, .055, .008, (0, .02), G0, G1, [2, 1], jm, lift=.35, base=H0, clump=9, spread=.7)
    leafs(H, C, r, 26, .04, .07, [0, 1], (.012, .02), [srgb(136, 96, 54), srgb(110, 76, 46)], [srgb(180, 140, 90), srgb(150, 110, 70)], [1, 1], None, H0, .5)
    return H, C, dict(ao=.85, mean=srgb(114, 106, 90), strength=.65)

ALL = dict(meadow=meadow, drygrass=drygrass, forest=forest, mud=mud, rock=rock, snow=snow, sand=sand, ash=ash, cobble=cobble)
QUAL = dict(q=74, qn=56)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); names = sys.argv[1:] or list(ALL)
    for k in names:
        t = time.time(); H, C, o = ALL[k]()
        ao = ao_from(H, k=o["ao"]); C = C * ao[..., None]; C = flatten_low(C, N / 9, .55)
        H = blur(H, 1.1)
        save_set(os.path.join(OUT, k), C, H, o.get("strength", 1), o.get("q", QUAL["q"]), o.get("qn", QUAL["qn"]), mean=o["mean"])
        print(k, round(time.time() - t, 1), "s", [os.path.getsize(os.path.join(OUT, k + s)) // 1024 for s in ("_c.jpg", "_n.jpg", "_h.jpg")], flush=True)
