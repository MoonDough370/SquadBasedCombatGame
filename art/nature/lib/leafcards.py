"""Foliage cards: twigs, leaves, needles and thorns are modelled as real geometry, then rendered orthographically in Cycles."""
import numpy as np
from . import bl
from .tex import fbm, srgb, smooth
from .glb import bleed
import bpy

def norm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

class Build:
    def __init__(s): s.p, s.i, s.uv, s.c, s.n = [], [], [], [], 0
    def add(s, p, i, uv, c):
        p = np.asarray(p, np.float32); s.p.append(p); s.i.append(np.asarray(i, np.int32).reshape(-1, 3) + s.n); s.uv.append(np.asarray(uv, np.float32)); c = np.asarray(c, np.float32); s.c.append(np.broadcast_to(c, (len(p), 3)).copy()); s.n += len(p)
    def tube(s, pts, r, col, sides=6):
        pts = np.asarray(pts, np.float32); m = len(pts); r = np.broadcast_to(np.asarray(r, np.float32), (m,)); t = norm(np.gradient(pts, axis=0)); a = norm(np.cross(t, [0.1, 0.03, 1.0])); b = np.cross(t, a)
        th = np.arange(sides) * 2 * np.pi / sides; p = pts[:, None] + (a[:, None] * np.cos(th)[None, :, None] + b[:, None] * np.sin(th)[None, :, None]) * r[:, None, None]
        I = []
        for k in range(m - 1):
            for j in range(sides): q = (j + 1) % sides; I += [(k * sides + j, k * sides + q, (k + 1) * sides + q), (k * sides + j, (k + 1) * sides + q, (k + 1) * sides + j)]
        s.add(p.reshape(-1, 3), I, np.full((m * sides, 2), .995), col)
    def leaf(s, o, d, nrm, L, outline, col, curl=.12, fold=.25, nu=16, r=None, tip=None):
        """outline(t)->half width relative to L. leaf blade is a curved grid"""
        d = norm(np.asarray(d, float)); nrm = np.asarray(nrm, float); nrm = norm(nrm - d * (nrm @ d)); x = np.cross(d, nrm); t = np.linspace(0, 1, nu); w = np.array([outline(q) for q in t]) * L; v = np.array([-1, -.5, 0, .5, 1.]); T, V = np.meshgrid(t, v, indexing="ij")
        bend = -curl * L * T ** 2 * 1.4; z = bend + fold * np.abs(V) * w[:, None] + (.02 * L * np.sin(T * 14 + V * 3)); p = np.asarray(o) + d * (T[..., None] * L) + x * (V * w[:, None])[..., None] + nrm * z[..., None]
        uv = np.stack([np.clip(.5 + V * w[:, None] / L * 1.0, 0, .98), T * .98], -1); I = []
        for a in range(nu - 1):
            for b in range(4): k = a * 5 + b; I += [(k, k + 1, k + 6), (k, k + 6, k + 5)]
        c = np.asarray(col)[None] * (1 + .10 * (T.reshape(-1, 1) - .5))
        if tip is not None: q = smooth(.55, 1.0, T.reshape(-1, 1)); c = c * (1 - q) + np.asarray(tip) * q
        s.add(p.reshape(-1, 3), I, uv.reshape(-1, 2), c)
    def quadblade(s, o, d, L, w, col, z=.0):
        d = norm(np.asarray(d, float)); x = norm(np.cross(d, [0, .0, 1.])); o = np.asarray(o); p = [o - x * w * .5, o + x * w * .5, o + d * L * .7 + x * w * .4, o + d * L * .7 - x * w * .4, o + d * L]; s.add(p, [(0, 1, 2), (0, 2, 3), (3, 2, 4)], np.full((5, 2), .995), col)
    def arrays(s, fit=True):
        p = np.concatenate(s.p)
        if fit:      # keep the stem at bottom centre and everything else inside the card
            k = min(.485 / max(.5 - p[:, 0].min(), p[:, 0].max() - .5), .985 / p[:, 1].max(), 1.0 / .8); p = (p - [.5, 0, 0]) * k + [.5, 0, 0]
        return p, np.concatenate(s.i), np.concatenate(s.uv), np.concatenate(s.c)

# half-width outlines, t along midrib with a petiole for t<~.1
def oval(w=.24, p=.8, pet=.10): return lambda t: .008 + (0 if t < pet else w * np.sin(np.pi * ((t - pet) / (1 - pet)) ** p) ** .9)
def oak(t): 
    if t < .1: return .01
    u = (t - .1) / .9; return .01 + .30 * np.sin(np.pi * u ** .85) ** .75 * (.62 + .42 * np.abs(np.sin(u * 11.0 + .5)) ** .8)
def birch(t):
    if t < .16: return .009
    u = (t - .16) / .84; return .009 + .82 * (u ** .5) * (1 - u) ** .95 * (.95 + .10 * ((u * 11) % 1))
def lance(w=.13): return lambda t: .006 + w * np.sin(np.pi * t ** .8) ** 1.1
def ragged(sd): return lambda t: .01 + (0 if t < .1 else .17 * np.sin(np.pi * ((t - .1) / .9) ** .7) * (.55 + .6 * abs(np.sin(t * 17 + sd))))

def leaf_detail(n=256, seed=0):
    y, x = np.mgrid[0:n, 0:n] / n; t = 1 - y; a = np.abs(x - .5); v = np.exp(-(a / .012) ** 2); s = ((t * 7 - a * 6.5) % 1); v = np.maximum(v, .55 * np.exp(-((s - .5) / .07) ** 2) * (a < .4)); m = fbm(n, 1.3, 3, 60, seed) * .06
    g = .86 + m + .20 * v - .07 * np.exp(-((s - .1) / .2) ** 2); o = np.stack([g * (1 + .05 * v), g, g * .95], -1); o[:12, -12:] = 1; return np.clip(o, 0, 1)

def bez(p0, p1, p2, n=9):
    t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 2 * np.asarray(p0) + 2 * t * (1 - t) * np.asarray(p1) + t * t * np.asarray(p2)

def jit(r, c, v=.14, h=.06): return np.asarray(c) * np.exp(r.normal(0, v)) * np.exp(r.normal(0, h, 3))

def spray(B, r, base, tip, stem_r, stem_col, nside, side_len, ang, place, depth=1, droop=0, zspread=.10, start=.16, bow=.07):
    """main stem with alternate side twigs. place(origin, dir, s, level) puts foliage"""
    base = np.asarray(base, float); tip = np.asarray(tip, float); L = np.linalg.norm(tip - base); mid = (base + tip) / 2 + np.array([r.normal(0, bow) * L, 0, r.normal(0, bow * .7) * L]); P = bez(base, mid, tip, 12); B.tube(P, np.linspace(stem_r, stem_r * .35, 12), stem_col); D = norm(np.gradient(P, axis=0))
    for k in range(nside):
        s = start + (.93 - start) * (k + r.uniform(-.25, .25)) / max(1, nside - 1); s = float(np.clip(s, .05, .97)); i = s * 11; a = int(i); o = P[a] + (P[min(a + 1, 11)] - P[a]) * (i - a); d = D[a]; side = 1 if k % 2 else -1; an = side * np.radians(ang + r.normal(0, 9)); q = np.array([d[0] * np.cos(an) - d[1] * np.sin(an), d[0] * np.sin(an) + d[1] * np.cos(an), r.normal(0, zspread * 3)])
        l = side_len * (np.sin(np.pi * (.18 + .74 * s)) ** .8) * r.uniform(.55, 1.25) * L; e = o + norm(q) * l + np.array([0, -droop * l, 0])
        if depth > 0: spray(B, r, o, e, stem_r * .5, stem_col, max(2, int(nside * .55)), side_len * .9, ang, place, depth - 1, droop, zspread, bow=0)
        else: B.tube(np.stack([o, e]), [stem_r * .4, stem_r * .22], stem_col, 4)
        place(o, norm(e - o), l, depth, e)
    place(P[-3], D[-1], L * .2, -1, P[-1])

def leaves_along(B, r, o, d, l, e, n, size, shape, pal, w, spread=70, facing=.9, tipc=None, petiole=0):
    o = np.asarray(o); e = np.asarray(e)
    for k in range(n):
        s = (k + r.random()) / n; p = o + (e - o) * (.12 + .88 * s) + r.normal(0, .004, 3); a = np.radians((1 if k % 2 else -1) * spread * r.uniform(.5, 1.15) * (1 - .55 * s)); q = np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a), r.normal(0, .35)]); nn = np.array([r.normal(0, .55), r.normal(.25, .5), facing + r.random() * .6]); p = p + np.array([0, 0, r.uniform(-.02, .10)])
        c = jit(r, pal[r.choice(len(pal), p=np.asarray(w) / np.sum(w))]); B.leaf(p, q, nn, size * r.uniform(.75, 1.2), shape(r) if callable(shape) and shape.__name__ == "mk" else shape, c, curl=r.uniform(.0, .3), tip=None if tipc is None or r.random() > .3 else jit(r, tipc))

BARK = dict(oak=srgb(92, 74, 56), birch=srgb(96, 66, 56), pine=srgb(104, 76, 54), dead=srgb(112, 102, 92), twisted=srgb(58, 48, 50), elder=srgb(150, 144, 130), acacia=srgb(108, 88, 66))
def card(kind, seed):
    """one 1x1 card, stem enters at bottom centre"""
    r = np.random.default_rng(seed); B = Build(); st = BARK.get(kind, srgb(90, 72, 54)); b, t = (.5, -.01, 0), (.5 + r.normal(0, .04), .90, .0)
    if kind == "oak":
        pal = [srgb(84, 106, 38), srgb(104, 126, 48), srgb(66, 88, 34), srgb(128, 138, 58)]
        def pl(o, d, l, dep, e):
            leaves_along(B, r, o, d, l, e, 5 if dep >= 1 else 3, .118, oak, pal, [4, 3, 3, 1])
            for a in r.permutation(np.linspace(-80, 80, 4)): q = np.radians(a + r.normal(0, 9)); B.leaf(np.asarray(e) + [0, 0, r.uniform(0, .10)], [d[0] * np.cos(q) - d[1] * np.sin(q), d[0] * np.sin(q) + d[1] * np.cos(q), r.normal(0, .3)], [r.normal(0, .4), r.normal(.2, .4), 1], .128 * r.uniform(.8, 1.15), oak, jit(r, pal[r.choice(4, p=[.4, .3, .2, .1])]), r.uniform(0, .25))
        spray(B, r, b, t, .010, st, 9, .52, 50, pl, 1)
    elif kind == "birch":
        pal = [srgb(110, 134, 50), srgb(134, 154, 62), srgb(88, 114, 44), srgb(166, 168, 76)]
        pl = lambda o, d, l, dep, e: leaves_along(B, r, o, d, l, e, 9 if dep >= 1 else 4, .078, birch, pal, [4, 3, 2, 1], 75)
        spray(B, r, b, t, .008, st, 11, .52, 40, pl, 1, droop=.22)
    elif kind == "pine":
        pal = [srgb(72, 96, 48), srgb(90, 114, 56), srgb(56, 80, 46), srgb(112, 128, 64)]
        def needles(o, e, n, L):
            o = np.asarray(o); e = np.asarray(e); d = norm(e - o)
            for k in range(n):
                s = r.random() ** .8; a = np.radians(r.choice([-1, 1]) * r.uniform(12, 62) * (1 - .4 * s)); q = np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a), r.normal(0, .5)]); c = jit(r, pal[r.choice(4, p=[.35, .3, .2, .15])], .16); z = r.uniform(-.04, .07); B.quadblade(o + (e - o) * s + [0, 0, z], q, L * r.uniform(.7, 1.15), .0052, c * (.72 + (z + .04) * 3.5))
        pl = lambda o, d, l, dep, e: needles(o, e, int(900 * l) + 20, .056)
        spray(B, r, b, (.5, .93, 0), 0.012, st, 11, .62, 46, pl, 1, droop=.06, zspread=.05, start=.08); needles(b, t, 300, .06)
    elif kind == "acacia":
        pal = [srgb(114, 124, 54), srgb(134, 140, 66), srgb(94, 106, 48), srgb(158, 150, 78)]
        def pinna(o, d, L):      # feathery bipinnate leaf
            e = np.asarray(o) + norm(np.asarray(d)) * L; B.tube(bez(o, (np.asarray(o) + e) / 2 + r.normal(0, .01, 3), e, 5), .0018, srgb(120, 116, 60), 3); c = jit(r, pal[r.choice(4, p=[.35, .3, .2, .15])]); m = 11
            for k in range(m):
                p = np.asarray(o) + (e - np.asarray(o)) * (k + 1) / m
                for sd in (-1, 1): a = sd * np.radians(62); q = [d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a), .2]; B.leaf(p, q, [r.normal(0, .3), .2, 1], L * .30 * np.sin(np.pi * (.2 + .7 * k / m)), oval(.20, 1., 0), c * np.exp(r.normal(0, .08)), 0, .1, 5)
        def pl(o, d, l, dep, e):
            for k in range(5 if dep >= 1 else 3): s = (k + r.random()) / 5; a = np.radians(r.uniform(-80, 80)); pinna(np.asarray(o) + (np.asarray(e) - o) * (.2 + .8 * s) + [0, 0, r.uniform(0, .08)], np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a), 0]), r.uniform(.12, .18))
        spray(B, r, b, t, .009, st, 9, .50, 56, pl, 1)
    elif kind == "elder":
        pal = [srgb(96, 128, 74), srgb(122, 150, 92), srgb(76, 106, 66), srgb(172, 182, 124), srgb(206, 190, 110)]
        def pl(o, d, l, dep, e):
            leaves_along(B, r, o, d, l, e, 8 if dep >= 1 else 4, .122, oval(.17, .78), pal, [4, 3, 2.4, 1, .45], 62)
            if r.random() < .07:       # small star blossoms
                for k in range(5): a = k * 1.2566; B.leaf(np.asarray(e) + [0, 0, .13], [np.cos(a), np.sin(a), .3], [0, 0, 1], .030, oval(.3, .9, 0), srgb(250, 240, 206), 0, .1, 6)
        spray(B, r, b, t, .010, st, 10, .50, 46, pl, 1, droop=.08)
    elif kind == "twisted":
        pal = [srgb(94, 52, 50), srgb(74, 42, 48), srgb(116, 66, 44), srgb(104, 104, 48)]
        def pl(o, d, l, dep, e):
            if r.random() < .85: leaves_along(B, r, o, d, l, e, 5 if dep >= 1 else 3, .115, ragged(r.random() * 6), pal, [4, 3, 1.5, 1], 70, tipc=srgb(40, 28, 28))
            for k in range(3): s = r.random(); a = r.uniform(-1.4, 1.4); B.quadblade(np.asarray(o) + (np.asarray(e) - o) * s, [d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a), 0], .045, .012, st * 1.2)
        spray(B, r, b, t, .016, st, 8, .54, 58, pl, 1, zspread=.08)
    elif kind == "dead":
        pl = lambda o, d, l, dep, e: None
        spray(B, r, b, t, .019, st, 9, .60, 44, pl, 2, zspread=.05)
    return B.arrays()

def shoot(arr, w, h, px, name, samples=24, key=1.25, sky=.95, detail=True, center=None):
    """render geometry spanning [0,w]x[0,h] units to an RGBA uint8 array of px[0] x px[1] (2x supersampled, colour bled)"""
    p, i, uv, c = arr; s = bl.reset(samples, sky); m = bl.material("leaf", bl.image(np.power(leaf_detail(), 1 / 2.2), "d") if detail else None, vcol=True, translucent=.12); bl.mesh("m", p, i, uv, c, mat=m)
    l = bpy.data.lights.new("k", "SUN"); l.energy = key; l.angle = .6; o = bpy.data.objects.new("k", l); s.collection.objects.link(o); from mathutils import Vector; o.rotation_euler = Vector((-.15, .75, -.65)).to_track_quat("-Z", "Y").to_euler()
    bl.ortho((w / 2, h / 2, 0), max(w, h), (px[0] * 2, px[1] * 2), (0, 0, 1), dist=5); a = bl.render(name).astype(np.float32); al = a[..., 3:] / 255; pm = np.concatenate([(a[..., :3] / 255) ** 2.2 * al, al], -1); pm = pm.reshape(px[1], 2, px[0], 2, 4).mean((1, 3)); rgb = (pm[..., :3] / np.maximum(pm[..., 3:], 1e-4)) ** (1 / 2.2)
    return bleed((np.concatenate([rgb, pm[..., 3:]], -1) * 255 + .5).clip(0, 255).astype(np.uint8), 90)
