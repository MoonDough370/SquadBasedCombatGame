"""Ray-marched skies -> 4096x2048 equirect JPG (three.js EquirectangularReflectionMapping:
u = atan2(z,x)/2pi + .5, v = asin(y)/pi + .5).  Volumetric cloud shell (Perlin-Worley density, multi-octave
scattering, sun light-march), wind-combed cirrus, painted sky gradients.
usage: python sky.py [names...] [--w 1024]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.tex import *
from math import pi
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../game/assets/nature/sky"))

@njit(cache=True, fastmath=True)
def h3(x, y, z, s):
    n = (x * 374761393 + y * 668265263 + z * 1274126177 + s * 974711) & 0xffffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
    n = ((n ^ (n >> 16)) * 668265263) & 0xffffffff
    return (n ^ (n >> 15)) & 0xffffffff

@njit(cache=True, fastmath=True)
def perlin(x, y, z, f, s):
    xi = int(np.floor(x)); yi = int(np.floor(y)); zi = int(np.floor(z)); x -= xi; y -= yi; z -= zi
    u = x * x * x * (x * (x * 6 - 15) + 10); v = y * y * y * (y * (y * 6 - 15) + 10); w = z * z * z * (z * (z * 6 - 15) + 10); r = 0.0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                h = h3((xi + i) % f, (yi + j) % f, (zi + k) % f, s)
                a = (h & 1023) / 1023 * 2 - 1; b = ((h >> 10) & 1023) / 1023 * 2 - 1; c = ((h >> 20) & 1023) / 1023 * 2 - 1
                r += (a * (x - i) + b * (y - j) + c * (z - k)) * (u if i else 1 - u) * (v if j else 1 - v) * (w if k else 1 - w)
    return r

@njit(cache=True, fastmath=True)
def worley(x, y, z, f, s):
    xi = int(np.floor(x)); yi = int(np.floor(y)); zi = int(np.floor(z)); b = 9.0
    for i in range(-1, 2):
        for j in range(-1, 2):
            for k in range(-1, 2):
                h = h3((xi + i) % f, (yi + j) % f, (zi + k) % f, s)
                d = (xi + i + (h & 1023) / 1023 - x) ** 2 + (yi + j + ((h >> 10) & 1023) / 1023 - y) ** 2 + (zi + k + ((h >> 20) & 1023) / 1023 - z) ** 2
                if d < b: b = d
    return 1 - min(1.0, np.sqrt(b))

@njit(parallel=True, cache=True, fastmath=True)
def volume(n, kind, seed):
    o = np.zeros((n, n, n), np.float32)
    for a in prange(n):
        for b in range(n):
            for c in range(n):
                x = c / n; y = a / n; z = b / n
                if kind == 0:
                    p = 0.0; am = 1.0; f = 4
                    for q in range(4): p += am * perlin(x * f, y * f, z * f, f, seed + q); am *= .5; f *= 2
                    w = .625 * worley(x * 5, y * 5, z * 5, 5, seed + 9) + .25 * worley(x * 11, y * 11, z * 11, 11, seed + 10) + .125 * worley(x * 22, y * 22, z * 22, 22, seed + 11)
                    p = min(1, max(0, p * .75 + .5)); o[a, b, c] = min(1, max(0, .42 * p + .72 * w - .05))      # billowy
                else:
                    o[a, b, c] = .48 * worley(x * 3, y * 3, z * 3, 3, seed) + .32 * worley(x * 7, y * 7, z * 7, 7, seed + 1) + .20 * worley(x * 14, y * 14, z * 14, 14, seed + 2)
    return o

@njit(cache=True, fastmath=True)
def tri(V, x, y, z):
    n = V.shape[0]; x = x * n; y = y * n; z = z * n
    fx = np.floor(x); fy = np.floor(y); fz = np.floor(z); a = int(fx) % n; b = int(fy) % n; c = int(fz) % n; x -= fx; y -= fy; z -= fz
    a1 = (a + 1) % n; b1 = (b + 1) % n; c1 = (c + 1) % n
    return ((V[b, c, a] * (1 - x) + V[b, c, a1] * x) * (1 - z) + (V[b, c1, a] * (1 - x) + V[b, c1, a1] * x) * z) * (1 - y) + \
           ((V[b1, c, a] * (1 - x) + V[b1, c, a1] * x) * (1 - z) + (V[b1, c1, a] * (1 - x) + V[b1, c1, a1] * x) * z) * y

@njit(cache=True, fastmath=True)
def bi(W, x, y):
    n = W.shape[0]; x = x * n; y = y * n; fx = np.floor(x); fy = np.floor(y); a = int(fx) % n; b = int(fy) % n; x -= fx; y -= fy; a1 = (a + 1) % n; b1 = (b + 1) % n
    return (W[b, a] * (1 - x) + W[b, a1] * x) * (1 - y) + (W[b1, a] * (1 - x) + W[b1, a1] * x) * y

@njit(cache=True, fastmath=True)
def ss(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

ER = 6.36e6
@njit(cache=True, fastmath=True)
def dens(px, py, pz, V, D, Wm, P, lod):
    """P: 0 base,1 thick,2 noise scale,3 detail scale,4 erosion,5 density,6 weather scale,7 flatness,8 swirl"""
    alt = np.sqrt(px * px + (py + ER) ** 2 + pz * pz) - ER; h = (alt - P[0]) / P[1]
    if h <= 0 or h >= 1: return 0.0
    cov = bi(Wm, px / P[6], pz / P[6])
    if cov <= 0.02: return 0.0
    top = .22 + .78 * cov; prof = ss(0.0, .06, h) * (1 - ss(top * .55, top, h))
    if P[7] > 0: prof = prof * (1 - P[7]) + P[7] * ss(0, .25, h) * (1 - ss(.6, 1.0, h))
    b = tri(V, px / P[2], alt / P[2] * 1.15, pz / P[2]) * prof
    d = (b - (1 - cov)) / (cov + 1e-4)
    if d <= 0: return 0.0
    if lod == 0:
        e = tri(D, (px + alt * .3) / P[3], alt / P[3], pz / P[3]); e = e * (1 - ss(0., .25, h)) * .6 + (1 - e) * ss(.0, .25, h) * 1.0      # wispy below, billowy above
        e2 = tri(D, px / P[3] * 3.7, alt / P[3] * 3.7, pz / P[3] * 3.7)
        e3 = tri(D, px / P[3] * .41 + .3, alt / P[3] * .41, pz / P[3] * .41 + .7)
        q = (ss(.35, .8, 1 - e3) * .34 + ss(.25, .85, e) * .56 + ss(.3, .85, 1 - e2) * .42) * P[4]; d = (d - q) / (1 - min(q, .8))
    return max(0.0, min(1.0, d * 4.0)) * P[5]

@njit(cache=True, fastmath=True)
def hg(c, g): return (1 - g * g) / (1 + g * g - 2 * g * c) ** 1.5 * .0796

@njit(parallel=True, cache=True, fastmath=True)
def clouds(W, Hh, sun, V, D, Wm, P, scol, atop, abot, steps, fogd, glow, gcol):
    """returns rgb in-scatter (premultiplied), transmittance and mean distance for the upper part of the equirect"""
    out = np.zeros((Hh, W, 5), np.float32)
    lt = np.array([40., 110., 230., 430., 760., 1300.])
    for r in prange(Hh):
        el = (0.5 - (r + .5) / (W // 2)) * pi; cy = np.sin(el); ce = np.cos(el)
        if el < -0.004: continue
        for c in range(W):
            ph = ((c + .5) / W - .5) * 2 * pi; dx = ce * np.cos(ph); dz = ce * np.sin(ph); dy = max(cy, 1e-4)
            def_b = ER * dy
            t0 = -def_b + np.sqrt(def_b * def_b + 2 * ER * P[0] + P[0] ** 2); hh = P[0] + P[1]; t1 = -def_b + np.sqrt(def_b * def_b + 2 * ER * hh + hh * hh)
            if t0 > fogd * 5: out[r, c, 3] = 1; out[r, c, 4] = t0; continue
            t1 = min(t1, t0 + 16000.0)
            ns = int(steps * (1 + 1.0 * (1 - dy) ** 4)); ds = (t1 - t0) / ns
            j = ((h3(c, r, 7, 3) & 1023) / 1023); T = 1.0; R = 0.0; G = 0.0; B = 0.0; tw = 0.0; ww = 1e-6
            mu = dx * sun[0] + dy * sun[1] + dz * sun[2]
            t = t0 + ds * j; empty = 0
            while t < t1:
                px = dx * t; py = dy * t; pz = dz * t
                d = dens(px, py, pz, V, D, Wm, P, 0)
                if d <= 0:
                    empty += 1; t += ds * (1.0 if empty < 6 else 1.7); continue
                if empty >= 6: t -= ds * .8; empty = 0; continue
                empty = 0
                od = 0.0; pr = 0.0
                for k in range(6):
                    s = lt[k]; od += dens(px + sun[0] * s, py + sun[1] * s, pz + sun[2] * s, V, D, Wm, P, 1 if k > 1 else 0) * (s - pr); pr = s
                L = 0.0; a = 1.0; b = 1.0; g = 1.0
                for k in range(4):          # Wrenninge-style multiple scattering octaves
                    L += b * np.exp(-od * a) * (hg(mu, .72 * g) * .55 + hg(mu, -.22 * g) * .45 + .012); a *= .32; b *= .62; g *= .5
                L *= 1 - .55 * np.exp(-d * 260) * (1 - max(0., mu)) ** .5
                alt = np.sqrt(px * px + (py + ER) ** 2 + pz * pz) - ER; h = (alt - P[0]) / P[1]; amb = .30 + .70 * h
                st = np.exp(-d * ds); w = T * (1 - st); gl = 0.0
                if glow > 0:
                    gl = glow * ss(.60, .80, tri(V, px / 9000 + .3, alt / 9000, pz / 9000)) * ss(.45, .7, bi(Wm, px / P[6] * 1.7 + .31, pz / P[6] * 1.7 + .17)) * np.exp(-h * 2.0) * .5
                R += w * (L * scol[0] + atop[0] * amb + abot[0] * (1 - h) + gl * gcol[0])
                G += w * (L * scol[1] + atop[1] * amb + abot[1] * (1 - h) + gl * gcol[1])
                B += w * (L * scol[2] + atop[2] * amb + abot[2] * (1 - h) + gl * gcol[2])
                tw += w * t; ww += w; T *= st
                if T < .004: T = 0.0; break
                t += ds
            out[r, c, 0] = R; out[r, c, 1] = G; out[r, c, 2] = B; out[r, c, 3] = T; out[r, c, 4] = tw / ww if ww > 1e-5 else t0
    return out

def dirs(W, Hh):
    el = (0.5 - (np.arange(Hh) + .5) / (W // 2)) * pi; ph = ((np.arange(W) + .5) / W - .5) * 2 * pi
    ce = np.cos(el)[:, None].astype(np.float32); return ce * np.cos(ph)[None].astype(np.float32), np.repeat(np.sin(el)[:, None], W, 1).astype(np.float32), ce * np.sin(ph)[None].astype(np.float32)

def stops(e, st):
    """gradient over elevation in degrees; colours linear, interpolated smoothly"""
    x = np.array([s[0] for s in st], np.float32); c = np.stack([s[1] for s in st])
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(x, c)(np.clip(e, x[0], x[-1])).astype(np.float32)

def sunvec(el, az):
    el, az = np.radians(el), np.radians(az); return np.array([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])

def aces(x):
    return np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)

L_ = lambda r, g, b: srgb(r, g, b)
SKY = dict(
  noon=dict(sun=(52, 40), P=[1300, 1700, 6200, 1050, .62, .030, 52000, 0, 0], cov=(.52, .20, 0), seed=3, scol=(np.array([1., .95, .86]) * 11.5), atop=np.array([.36, .47, .66]) * .62, abot=np.array([.30, .33, .36]) * .22,
    grad=[(0, L_(196, 212, 224)), (3, L_(178, 203, 224)), (10, L_(136, 178, 216)), (25, L_(88, 142, 200)), (50, L_(52, 104, 174)), (90, L_(34, 78, 148))], fog=L_(190, 207, 220), fogd=26000,
    sunside=(L_(255, 244, 222), .30, 6, .12), cirrus=.55, cirtint=np.array([1., 1., 1.]) * .92, meta=dict(color=[1., .955, .87], intensity=3.4, sky=[.50, .66, .92], ground=[.30, .27, .19], hemi=1.0)),
  dawn=dict(sun=(9, -35), P=[1500, 1500, 6200, 1050, .60, .026, 60000, .1, 0], cov=(.46, .19, 0), seed=12, scol=np.array([1., .60, .36]) * 9.5, atop=np.array([.42, .44, .60]) * .50, abot=np.array([.52, .38, .36]) * .20,
    grad=[(0, L_(226, 196, 178)), (3, L_(232, 200, 178)), (9, L_(222, 198, 188)), (20, L_(172, 184, 204)), (42, L_(108, 142, 186)), (90, L_(60, 92, 144))], fog=L_(218, 192, 178), fogd=22000,
    sunside=(L_(255, 196, 126), .85, 5, .55), cirrus=.95, cirtint=np.array([1.0, .70, .58]), meta=dict(color=[1., .70, .45], intensity=2.6, sky=[.55, .60, .78], ground=[.32, .25, .20], hemi=.85)),
  sunset=dict(sun=(6, 160), P=[1600, 1900, 6800, 1100, .60, .030, 56000, .12, 0], cov=(.53, .20, 0), seed=21, scol=np.array([1., .42, .17]) * 9.5, atop=np.array([.30, .27, .46]) * .30, abot=np.array([.50, .25, .24]) * .13,
    grad=[(0, L_(204, 142, 116)), (3, L_(214, 150, 114)), (9, L_(190, 146, 134)), (20, L_(132, 128, 154)), (42, L_(74, 90, 138)), (90, L_(38, 50, 92))], fog=L_(188, 138, 118), fogd=24000,
    sunside=(L_(255, 158, 62), 1.1, 4.5, .55), cirrus=1.1, cirtint=np.array([1.0, .44, .26]), meta=dict(color=[1., .50, .24], intensity=2.8, sky=[.50, .42, .56], ground=[.30, .19, .14], hemi=.75)),
  overcast=dict(sun=(48, 75), P=[800, 1300, 4600, 1300, .50, .014, 30000, .35, 0], cov=(.80, .17, .56), seed=33, scol=np.array([1., .98, .95]) * 6.5, atop=np.array([.56, .63, .72]) * .42, abot=np.array([.44, .47, .50]) * .10,
    grad=[(0, L_(176, 184, 190)), (10, L_(196, 204, 210)), (90, L_(206, 214, 222))], fog=L_(168, 176, 182), fogd=16000,
    sunside=(L_(255, 250, 240), .1, 3, .1), cirrus=0, cirtint=np.ones(3), meta=dict(color=[.93, .96, 1.], intensity=1.3, sky=[.66, .72, .80], ground=[.30, .29, .26], hemi=1.5)),
  night=dict(sun=(38, -120), P=[1400, 1300, 6500, 1200, .66, .024, 60000, .1, 0], cov=(.43, .20, 0), seed=44, scol=np.array([.62, .76, 1.]) * .95, atop=np.array([.10, .15, .27]) * .16, abot=np.array([.10, .12, .18]) * .05,
    grad=[(0, L_(44, 58, 82)), (5, L_(38, 53, 80)), (16, L_(26, 40, 68)), (40, L_(15, 25, 50)), (90, L_(8, 15, 34))], fog=L_(42, 55, 78), fogd=26000,
    sunside=(L_(150, 178, 220), .22, 12, .05), cirrus=.10, cirtint=np.array([.6, .72, 1.]) * .30, meta=dict(color=[.60, .74, 1.], intensity=.95, sky=[.16, .23, .40], ground=[.07, .08, .10], hemi=.75)),
  blight=dict(sun=(30, 20), P=[1000, 2600, 6200, 1250, .60, .020, 46000, .1, 1], cov=(.66, .22, .20), seed=58, scol=np.array([.90, 1., .62]) * 2.6, atop=np.array([.32, .37, .30]) * .17, abot=np.array([.17, .22, .12]) * .07,
    grad=[(0, L_(104, 110, 80)), (6, L_(136, 144, 96)), (20, L_(134, 146, 104)), (90, L_(84, 100, 78))], fog=L_(92, 98, 72), fogd=15000, glow=.55, gcol=np.array([.55, 1.0, .22]),
    sunside=(L_(200, 224, 122), .5, 5, .30), cirrus=0, cirtint=np.ones(3), meta=dict(color=[.74, .92, .48], intensity=1.9, sky=[.36, .46, .26], ground=[.15, .15, .10], hemi=1.0)),
)

def weather(cov, seed, floor):
    n = 1024; m = fbm(n, 1.75, 5, 60, seed) * .8 + fbm(n, 1.4, 14, 90, seed + 1) * .45; m += .35 * fbm(n, 1.5, 2, 6, seed + 2)
    return np.clip(np.maximum(cov[0] + cov[1] * m, floor), 0, 1).astype(np.float32)

def cirrus(x, y, z, seed, amount):
    n = 2048; w1 = fbm(n, 1.9, 2, 14, seed); w2 = fbm(n, 1.9, 2, 14, seed + 1)
    fib = fbm(n, 1.45, 8, 400, seed + 2, (.30, 1.9)); fib = warp(fib, w1 * 34, w2 * 34); fib2 = warp(fbm(n, 1.3, 6, 300, seed + 5, (.4, 1.5)), w2 * 50, w1 * 50)
    env = smooth(.05, 1.5, fbm(n, 1.6, 2, 9, seed + 3) * .85 + fbm(n, 1.5, 6, 30, seed + 4) * .45)
    T = np.clip(env * (.42 + .24 * fib + .24 * fib2), 0, 1).astype(np.float32)
    k = 1 / np.maximum(y, .02); u = (x * k * .115 + .5) * n; v = (z * k * .115 + .5) * n
    c = map_coordinates(T, [np.mod(v, n), np.mod(u, n)], order=1, mode="grid-wrap")
    return 1 - np.exp(-1.7 * amount * c * smooth(.03, .26, y))

def render(name, W):
    k = SKY[name]; Hh = W // 4 + W // 256; sun = sunvec(*k["sun"]); x, y, z = dirs(W, Hh); e = np.degrees(np.arcsin(np.clip(y, -1, 1))); mu = np.clip(x * sun[0] + y * sun[1] + z * sun[2], -1, 1)
    bg = stops(e, k["grad"]); sc, amt, p, wide = k["sunside"]; azc = (x * sun[0] + z * sun[2]) / (np.hypot(x, z) * np.hypot(sun[0], sun[2]) + 1e-6)
    side = smooth(-.6, 1, azc) ** 2 * np.exp(-np.maximum(e, 0) / 16)
    bg = bg * (1 - .16 * (1 - side) * np.exp(-np.maximum(e, 0) / 20) * (wide > .3))[..., None] + sc * (wide * .42 * side)[..., None]
    ang = np.degrees(np.arccos(mu)); bg += sc * (amt * (.55 * np.exp(-ang / 9) + .28 * np.exp(-ang / 28)))[..., None]
    if name == "night": bg += stars(x, y, z, W, sun, ang)
    if k["cirrus"] > 0:
        a = cirrus(x, y, z, k["seed"] * 10 + 5, k["cirrus"]); phase = .62 + .75 * np.exp(-ang / 22) + .12 * mu
        bg = mix(bg, k["cirtint"].astype(np.float32) * phase[..., None], np.clip(a * (.80 if name != "night" else .5), 0, 1))
    V = volume(128, 0, 17); D = volume(96, 1, 5); Wm = weather(k["cov"], k["seed"], k["cov"][2])
    if name == "blight":      # drag the storm round a vortex centred above the sun's azimuth
        n = Wm.shape[0]; yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); cx, cy = 90, 40; X = (xx - cx + n / 2) % n - n / 2; Y = (yy - cy + n / 2) % n - n / 2; r = np.hypot(X, Y); t = 3.6 * np.exp(-r / 85)
        xs = X * np.cos(t) - Y * np.sin(t) + cx; ys = X * np.sin(t) + Y * np.cos(t) + cy; Wm = map_coordinates(Wm, [ys % n, xs % n], order=1, mode="grid-wrap"); Wm = np.clip(Wm - .38 * np.exp(-(r / 9) ** 2) + .16 * np.sin(np.arctan2(Y, X) * 3 - r * .13) * np.exp(-r / 130), 0, 1).astype(np.float32); Wm = blur(Wm, 5)
    P = np.array(k["P"], np.float64)
    o = clouds(W, Hh, sun, V, D, Wm, P, k["scol"].astype(np.float64), k["atop"].astype(np.float64), k["abot"].astype(np.float64), 110, float(k["fogd"]), k.get("glow", 0.), k.get("gcol", np.ones(3)).astype(np.float64))
    rgb, T, dist = o[..., :3], o[..., 3], o[..., 4]
    g = .7 * W / 4096     # tiny blur hides march jitter without softening shapes
    rgb = np.stack([gaussian_filter(rgb[..., i], g, mode=("nearest", "wrap")) for i in range(3)], -1); T = gaussian_filter(T, g, mode=("nearest", "wrap"))
    ap = np.exp(-(np.maximum(dist, 0) / k["fogd"]) ** 1.25)[..., None]; al = (1 - T)[..., None]
    C = bg * T[..., None] + rgb * ap + bg * al * (1 - ap)
    hz = (np.exp(-np.maximum(e, 0) / 2.6) * .85 + .15 * np.exp(-np.maximum(e, 0) / 9))[..., None]
    fogc = k["fog"] * (1 + .10 * side[..., None] * (sc / k["fog"].mean() * .5 - .3)); C = C * (1 - hz) + fogc * hz
    # soft shoulder so nothing clips hard
    m = C.max(-1, keepdims=True); s = np.where(m > .72, (.72 + .28 * (1 - np.exp(-(m - .72) / .42))) / np.maximum(m, 1e-6), 1); C = C * s
    lum = C.mean(-1, keepdims=True); C = lum + (C - lum) * 1.06
    full = np.zeros((W // 2, W, 3), np.float32); full[:Hh] = C; full[Hh:] = C[Hh - 1:Hh] * 0 + k["fog"]
    ramp = np.linspace(0, 1, W // 2 - Hh)[:, None, None]; gnd = np.array(k["meta"]["ground"], np.float32) * (k["fog"].mean() / .5)
    full[Hh:] = full[Hh:] * (1 - smooth(.0, .5, ramp)) + gnd * smooth(.0, .5, ramp); b = 6 * W // 4096 + 1; full[Hh - 3 * b:Hh + 3 * b] = gaussian_filter(full, (b, b, 0), mode=("nearest", "wrap", "nearest"))[Hh - 3 * b:Hh + 3 * b]
    return full, sun

def stars(x, y, z, W, moon, ang):
    r = np.random.default_rng(5); Hh = y.shape[0]; o = np.zeros((Hh, W, 3), np.float32); nrm = np.array([.45, .52, -.73]); nrm /= np.linalg.norm(nrm)
    # milky way
    s = x * nrm[0] + y * nrm[1] + z * nrm[2]; n = 1024; N1 = fbm(n, 1.7, 3, 200, 70); N2 = fbm(n, 1.6, 4, 260, 71)
    q1 = np.cross(nrm, [0, 1., 0]); q1 /= np.linalg.norm(q1); q2 = np.cross(nrm, q1); u = (np.arctan2(x * q2[0] + y * q2[1] + z * q2[2], x * q1[0] + y * q1[1] + z * q1[2]) / (2 * pi) + .5) * n * 2; v = (s * .5 + .5) * n * .64; nn = map_coordinates(N1, [v % n, u % n], order=1, mode="grid-wrap"); dd = map_coordinates(N2, [v % n, u % n], order=1, mode="grid-wrap")
    band = np.exp(-((s + .03 * nn) / .17) ** 2) * (.62 + .30 * nn) * (1 - .75 * smooth(.1, 1.4, dd) * np.exp(-(s / .08) ** 2)); band = np.clip(band, 0, 2)
    o += band[..., None] * np.array([.040, .048, .070], np.float32)
    m = 15000; d = r.normal(0, 1, (m, 3)); d[:4500] -= (d[:4500] @ nrm)[:, None] * nrm * .85; d /= np.linalg.norm(d, axis=1, keepdims=True); d = d[d[:, 1] > .02]; m = len(d)
    mag = np.minimum(r.pareto(1.35, m) * .055 + .03, 1.6); tc = r.random(m); col = np.stack([.75 + .45 * tc, .85 + .1 * tc, 1.15 - .45 * tc], -1)
    cx = (np.arctan2(d[:, 2], d[:, 0]) / (2 * pi) + .5) * W; cy = (.5 - np.arcsin(d[:, 1]) / pi) * W / 2; sg = .62 * W / 4096 + .28
    for i in range(m):
        sx = sg * (1 + .5 * min(mag[i], 1)) ; st = 1 / max(.12, np.sqrt(1 - d[i, 1] ** 2)); R = 4; RX = int(4 * st) + 1; X = np.arange(int(cx[i]) - RX, int(cx[i]) + RX + 1); Y = np.arange(max(0, int(cy[i]) - R), min(Hh, int(cy[i]) + R + 1))
        if len(Y) == 0: continue
        a = np.exp(-((X + .5 - cx[i]) / (sx * st)) ** 2)[None] * np.exp(-((Y + .5 - cy[i]) / sx) ** 2)[:, None]; o[np.ix_(Y, X % W)] += (a * mag[i])[..., None] * col[i]
    # moon: 1.5 degree disc, soft limb, maria
    f = moon; up = np.array([0, 1., 0]); rt = np.cross(up, f); rt /= np.linalg.norm(rt); uu = np.cross(f, rt); a = (x * rt[0] + y * rt[1] + z * rt[2]) / np.sin(np.radians(.95)); b = (x * uu[0] + y * uu[1] + z * uu[2]) / np.sin(np.radians(.95)); rr = np.hypot(a, b); front = ang < 5
    M = fbm(512, 1.7, 2.5, 60, 81); mm = map_coordinates(M, [(b * 90 + 256) % 512, (a * 90 + 256) % 512], order=1, mode="grid-wrap"); disc = smooth(1.03, .95, rr) * front
    face = (.80 - .42 * smooth(-.1, 1.0, mm) + .06 * mm) * (1 - .22 * np.clip(rr, 0, 1) ** 4); o = o * (1 - disc)[..., None] + (disc * face)[..., None] * np.array([1.05, 1.03, .96], np.float32)
    return o.astype(np.float32)

if __name__ == "__main__":
    a = sys.argv[1:]; W = 4096; out = OUT
    if "--w" in a: i = a.index("--w"); W = int(a[i + 1]); out = a[i + 2]; a = a[:i]
    os.makedirs(out, exist_ok=True); meta = {}
    for n in a or list(SKY):
        t = time.time(); C, sun = render(n, W); im = (to_srgb(C) * 255 + np.random.default_rng(0).random(C.shape[:2] + (1,)) * .9).clip(0, 255).astype(np.uint8); q = 88; p = os.path.join(out, n + ".jpg")
        while True:
            Image.fromarray(im).save(p, quality=q, subsampling=2, optimize=True, progressive=True)
            if os.path.getsize(p) < 620e3 or q < 62: break
            q -= 4
        print(n, round(time.time() - t, 1), "s q", q, os.path.getsize(p) // 1024, "KB", flush=True)
    r3 = lambda v: [round(float(i), 4) for i in v]
    for n, k in SKY.items():
        m = k["meta"]; meta[n] = dict(file=f"sky/{n}.jpg", sunDirection=r3(sunvec(*k["sun"])), sunElevationDeg=k["sun"][0], sunAzimuthDeg=k["sun"][1], sunColor=m["color"], sunIntensity=m["intensity"], hemiSky=m["sky"], hemiGround=m["ground"], hemiIntensity=m["hemi"], fogColor=r3(k["fog"]), light="moon" if n == "night" else "sun")
    json.dump(dict(convention="three.js EquirectangularReflectionMapping: u = atan2(dir.z, dir.x)/(2*pi)+0.5, v = asin(dir.y)/pi+0.5 (v up, image top = zenith). Image centre column looks along +X, u=0.75 along +Z. sunDirection points from the ground TO the sun/moon, Y up. All colours linear RGB. JPGs are sRGB, display-referred.", skies=meta), open(os.path.join(OUT, "sky.json"), "w"), indent=1)
