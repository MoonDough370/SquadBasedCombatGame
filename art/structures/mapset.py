"""Campaign-map miniatures: one material ('map' atlas), 8 map units per 1024 px along U."""
import sys
from kit import *
from glb import build
MS = dict(ashlar=(0, 96), roof=(96, 96), obsidian=(192, 96), ivory=(288, 96), granite=(384, 96), planks=(480, 48), thatch=(528, 48), hide=(576, 48), foliage=(624, 96), ground=(720, 96), cliff=(816, 128), gold=(944, 24), bone=(968, 24), cells=(992, 32))
MC = ['warm', 'violet', 'gate', 'void', 'ember', 'boss', 'teal', 'red']; U = 8.
RED, SLATE, BROWN, GREEN, SILV = (.62, .10, .07), (.26, .34, .48), (.50, .25, .13), (.16, .40, .24), (.62, .72, .74)
sv = lambda n: ((MS[n][0] + 1.5) / 1024, (MS[n][0] + MS[n][1] - 1.5) / 1024)


def quads(m, P, st, tint=(1, 1, 1), vs=None, angle=35, rot=False, flip=False):
    """Grid P (nv, nu, 3) onto a strip; each v-row takes a full strip height unless vs (0..1 from the bottom) is given."""
    P = np.asarray(P, float); v0, v1 = sv(st); nv = len(P); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P.mean(0), axis=0), axis=1))] / U + m.g.random()
    if vs is not None: UV = np.stack(np.broadcast_arrays(d[None], (v1 + (v0 - v1) * np.asarray(vs, float))[:, None]), -1); m.grid(P, 'map', UV, tint=tint, angle=angle, flip=flip); return
    for j in range(nv - 1):   # split so the strip repeats
        t = np.asarray(tint); t = t.reshape(P.shape)[j:j + 2].reshape(-1, 3) if t.ndim == 2 else t; m.grid(P[j:j + 2], 'map', np.stack(np.broadcast_arrays(d[None], np.array([v1, v0])[:, None]), -1), tint=t, angle=angle, flip=flip)


LQ = [0]
def rows(h, unit=.55): return max(1, round(h / unit * (.45 if LQ[0] else 1)))


def bx(m, c, size, st='ashlar', tint=(1, 1, 1), a=0, taper=1., top=True, unit=.55, ttop=None):
    """Box standing on c (bottom centre)."""
    x, y, h = np.asarray(size, float); R = rotz(a); c = np.asarray(c, float); n = rows(h, unit); C4 = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * [x / 2, y / 2]
    for k in range(4): e = C4[k:k + 2]; P = np.array([[R @ np.r_[q * (1 + (taper - 1) * j / n), h * j / n] + c for q in e] for j in range(n + 1)]); quads(m, P, st, tint)
    if top: q = C4[:4] * taper; P = np.array([[R @ np.r_[q[0], h] + c, R @ np.r_[q[1], h] + c], [R @ np.r_[q[3], h] + c, R @ np.r_[q[2], h] + c]]); quads(m, P, st, ttop or np.array(tint) * .92, vs=[0, min(1, y / .75)])


def cyl(m, c, prof, n=8, st='ashlar', tint=(1, 1, 1), phase=None, unit=.55, vs=None, split=True, angle=40):
    c = np.asarray(c, float); pr = [prof[0]]
    for p, q in zip(prof[:-1], prof[1:]):
        k = rows(math.dist(p, q), unit) if split and vs is None else 1; pr += [tuple(np.array(p) + (np.array(q) - p) * (i + 1) / k) for i in range(k)]
    a = np.linspace(0, 2 * math.pi, n + 1) + (math.pi / n if phase is None else phase); P = np.array([[c + [math.cos(t) * r, math.sin(t) * r, z] for t in a] for r, z in pr]); quads(m, P, st, tint, vs=vs, angle=angle)


def crown(m, c, r, z, n, w=.10, h=.12, st='ashlar', tint=(1.05, 1.05, 1.02), k=None):
    """Tiny merlons round a tower."""
    k = k or n
    for i in range(k): t = 2 * math.pi * (i + .5) / k + math.pi / n; bx(m, (c[0] + math.cos(t) * r, c[1] + math.sin(t) * r, z), (w * 1.5, w, h), st, tint, t + math.pi / 2, unit=9)


def cone(m, c, r, h, n=8, tint=RED, flare=.0, st='roof'): cyl(m, c, [(r, 0), (r * (.52 - flare), h * .45), (.0, h)], n, st, tint, unit=.5, angle=30)


def win(m, c, ang, w=.11, h=.17, cell='warm'):
    """Window facing heading ang."""
    n = V3(math.cos(ang), math.sin(ang), 0); r = V3(-math.sin(ang), math.cos(ang), 0) * w / 2; u = V3(0, 0, h / 2); c = np.asarray(c, float) + n * .012; i = MC.index(cell); y0 = 992; U4 = np.array([[i * 32 + 2, y0 + 30], [i * 32 + 30, y0 + 30], [i * 32 + 30, y0 + 2], [i * 32 + 2, y0 + 2]]) / 1024; m.add([c - r - u, c + r - u, c + r + u, c - r + u], [(0, 1, 2, 3)], [U4], 'map')


def gable(m, c, size, rh, a=0, wall='ashlar', roof='roof', wt=(1, 1, 1), rt=RED, over=.07, wins=1, cell='warm', L=0):
    """Little house: bottom centre c, size (length along x, depth y, wall height)."""
    lx, dy, h = size; R = rotz(a); c = np.asarray(c, float); P = lambda x, y, z: R @ V3(x, y, z) + c; X, Y = lx / 2, dy / 2
    for s in (-1, 1): quads(m, [[P(-X * s, -Y * -s * -1 if False else s * Y * -1, 0), P(X * s, -s * Y, 0)], [P(-X * s, -s * Y, h), P(X * s, -s * Y, h)]] if s > 0 else [[P(X, Y, 0), P(-X, Y, 0)], [P(X, Y, h), P(-X, Y, h)]], wall, wt, vs=[0, min(1, h / .6)])
    v0, v1 = sv(wall)
    for s in (-1, 1): V = [P(s * X, -s * Y, 0), P(s * X, s * Y, 0), P(s * X, s * Y, h), P(s * X, 0, h + rh), P(s * X, -s * Y, h)]; f = h / (h + rh); m.add(V, [(0, 1, 2, 3, 4)], [np.array([[.1, v1], [.1 + dy / U, v1], [.1 + dy / U, v1 + (v0 - v1) * f], [.1 + dy / U / 2, v0], [.1, v1 + (v0 - v1) * f]])], 'map', tint=wt)
    e = over * rh / Y; O = X + over; th = .05
    for s in (-1, 1): A = [P(-O * s, -s * (Y + over), h - e), P(O * s, -s * (Y + over), h - e)] if s > 0 else [P(O, Y + over, h - e), P(-O, Y + over, h - e)]; B = [P(-O * s, 0, h + rh + th), P(O * s, 0, h + rh + th)] if s > 0 else [P(O, 0, h + rh + th), P(-O, 0, h + rh + th)]; quads(m, [A, B], roof, np.array(rt) * m.g.uniform(.82, 1.12), vs=[0, min(1, math.hypot(Y, rh) / .6)]); quads(m, [[q - [0, 0, th] for q in A], A], 'planks', (.6, .55, .5), vs=[0, .3])
    if wins and not L:
        for s in (-1, 1): d = R @ V3(0, -s, 0); win(m, P(m.g.uniform(-X * .5, X * .5), -s * Y, h * .55), math.atan2(d[1], d[0]), .09, .13, cell)
        d = R @ V3(1, 0, 0); win(m, P(X, 0, h * .8), math.atan2(d[1], d[0]), .09, .14, cell)


def curtain(m, p, q, h, th=.22, st='ashlar', tint=(1, 1, 1), L=0, mer=True, z0=-.1):
    """Wall between two 2D points with merlons."""
    p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; ln = np.linalg.norm(d); a = math.atan2(d[1], d[0]); c = (p + q) / 2; bx(m, (*c, z0), (ln, th, h - z0), st, tint, a)
    if mer and not L:
        k = max(2, round(ln / .33)); o = rotz(a)[:2, :2] @ np.array([0, -th * .3])
        for i in range(k): bx(m, (*(p + d * (i + .5) / k + o), h), (ln / k * .55, th * .42, .11), st, np.array(tint) * 1.05, a, unit=9)


def base(m, r, st='ground', tint=(1, 1, 1), n=18, bump=.06, h=.04, seed=0, L=0, sq=1., tint2=None):
    """Ragged ground disc that sinks below z=0 at the rim."""
    n = n if not L else 10; a = np.linspace(0, 2 * math.pi, n + 1); g = np.random.default_rng(seed + 5); j = g.uniform(.90, 1.08, n + 1); j[-1] = j[0]; R = np.array([1.0, .84, .5, .02]); Z = [-.18, h, h + bump * .4, h + bump * .4]; P = np.array([[[math.cos(t) * r * f * (jj if k < 2 else 1), math.sin(t) * r * f * sq * (jj if k < 2 else 1), z + (g.uniform(-.5, .5) * bump if k in (1, 2) else 0)] for t, jj in zip(a, j)] for k, (f, z) in enumerate(zip(R, Z))]); P[:, -1] = P[:, 0]
    v0, v1 = sv(st); UV = P[..., :2] / U; V = P.reshape(-1, 3); t2 = np.array(tint2 or tint); T = np.array(tint) * (np.linspace(0, 1, 4)[:, None, None] ** .7) + t2 * (1 - np.linspace(0, 1, 4)[:, None, None] ** .7); T = np.broadcast_to(T, P.shape).reshape(-1, 3); quads(m, P, st, T, angle=60)


def tree(m, c, h, r, tint=(.34, .46, .16), L=0, trunk=True, blobs=1):
    tint = tuple(np.array(tint) * 1.35)
    if trunk: cyl(m, c, [(.05 * h, 0), (.03 * h, h * .5)], 4, 'planks', (.6, .5, .42), unit=9)
    blob(m, (c[0], c[1], c[2] + h * .65), (r, r, h * .42), tint, L)


def blob(m, c, s, tint, L=0, st='foliage', seed=0, n=None):
    """Faceted clump."""
    n = n or (15 if not L else 9); g = m.g; i = np.arange(n) + .5; ph = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** .5) * i; p = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)] * g.uniform(.84, 1.12, (n, 1)) * np.asarray(s); h = ConvexHull(p); v0, v1 = sv(st); F, UV = [], []
    for t, e in zip(h.simplices, h.equations): t = tuple(t) if np.dot(np.cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]]), e[:3]) > 0 else (t[0], t[2], t[1]); F.append(t); q = p[list(t)]; e3 = e[:3]; tx = unit(V3(-e3[1], e3[0], 1e-6)) if abs(e3[2]) < .97 else V3(1, 0, 0); ty = np.cross(e3, tx); ext = max(.36, float(np.abs(p @ ty).max())); UV.append(np.c_[(q @ tx) / U + .3 + .07 * (len(F) % 5), v0 + (v1 - v0) * (.5 - .48 * (q @ ty) / ext)])
    hh = np.clip(.95 + .45 * p[:, 2:] / np.abs(p[:, 2]).max(), .5, 1.4); m.add(p + np.asarray(c), F, UV, 'map', tint=np.clip(np.asarray(tint) * hh, 0, 1), angle=55)


def spike(m, a, b, r, st='bone', n=5, tint=(1, 1, 1), mid=None):
    pts = [a, b] if mid is None else [a, *mid, b]; k = len(pts); tb(m, pts, np.linspace(r, .002, k), n, st, tint)


def tb(m, pts, r, n=6, st='planks', tint=(1, 1, 1), wrap=False):
    """Tube on a strip."""
    P = np.asarray(pts, float); r = np.broadcast_to(np.asarray(r, float), len(P)); T = np.gradient(P, axis=0) if len(P) > 2 else np.repeat([P[1] - P[0]], 2, 0); ref = V3(0, 0, 1) if abs(unit(T[0])[2]) < .9 else V3(1, 0, 0); x = unit(np.cross(T[0], ref)); v0, v1 = sv(st); G = []; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / U
    for p, t, q in zip(P, T, r): t = unit(t); x = unit(x - t * (x @ t)); y = np.cross(t, x); G.append([p + (x * math.cos(a) + y * math.sin(a)) * max(q, 1e-4) for a in np.linspace(0, 2 * math.pi, n + 1)])
    G = np.array(G); UV = np.array([[[d[i] + .2, v0 + (v1 - v0) * (j / n)] for j in range(n + 1)] for i in range(len(P))]); m.grid(G, 'map', UV, tint=tint, angle=65)


def flag(m, c, h, col, L=0, w=.5, a=.4):
    tb(m, [c, np.asarray(c) + [0, 0, h]], .018, 3, 'planks'); t = np.asarray(c, float) + [0, 0, h]; d = V3(math.cos(a), math.sin(a), 0); P = np.array([[t + d * w * i / 3 + V3(-d[1], d[0], 0) * .05 * math.sin(i * 2) - V3(0, 0, .30 * j * (1 - i / 4) + .02 * i) for i in range(4)] for j in (1, 0)]); v0, v1 = sv('roof'); UV = np.array([[[.3 + i * .01, v0 + .02 + j * .002] for i in range(4)] for j in (1, 0)]); m.grid(P, 'map', UV, tint=col, two=True)


def mt(name, seed, **k): return Model(name, seed, grime=(.35, .35), ao=(1.1, .28), var=.08, **k)


def tower(m, x, y, r, h, L, roof=RED, rh=None, st='ashlar', n=8, wins=2, tint=(1, 1, 1), z0=-.1, cell='warm', mer=True, facing=None):
    nn = n if not L else 6; cyl(m, (x, y, 0), [(r * 1.18, z0), (r, z0 + .3), (r, h - .16), (r * 1.18, h - .04), (r * 1.18, h + .10)], nn, st, tint)
    if roof is not None: cone(m, (x, y, h + .08), r * 1.36, rh or r * 3.0, nn, roof)
    else:
        cyl(m, (x, y, 0), [(r * 1.18, h + .10), (.001, h + .08)], nn, st, np.array(tint) * .8, split=False)
        if mer and not L: crown(m, (x, y), r * 1.08, h + .10, nn, w=r * .32, h=r * .42, st=st)
    if not L:
        f = facing if facing is not None else math.atan2(y, x) if x or y else -1.57
        for i in range(wins): win(m, (x + math.cos(f + (i % 2) * .8 - .4) * r * math.cos(math.pi / nn), y + math.sin(f + (i % 2) * .8 - .4) * r * math.cos(math.pi / nn), h * (.78 - .28 * i)), f + (i % 2) * .8 - .4, r * .38, r * .6, cell)


def ringwall(m, R, n, h, L, tw, gate_i=0, **k):
    """Polygonal town wall; gate side centred on -Y. Returns corner points."""
    a = np.array([-math.pi / 2 + math.pi / n + 2 * math.pi * i / n for i in range(n)]); P = np.c_[np.cos(a), np.sin(a)] * R
    for i in range(n):
        p, q = P[i - 1], P[i]
        if i == 0: g = (q - p) * .5 - unit(q - p) * .34; curtain(m, p, p + g, h, L=L, **k); curtain(m, q - g, q, h, L=L, **k)
        else: curtain(m, p, q, h, L=L, **k)
        tw(P[i], a[i])
    return P


def town_ashkeep(name, L):
    m = mt(name, 101); g = m.g; base(m, 4.6, tint=(.95, .92, .82), L=L); P = ringwall(m, 3.7, 8, .95, L, lambda p, a: tower(m, p[0], p[1], .33, 1.45, L, RED, .85, facing=a, wins=1)); Y = -3.7 * math.cos(math.pi / 8)
    for s in (-1, 1): tower(m, s * .48, Y - .08, .32, 1.75, L, RED, 1.0, facing=-1.57)
    bx(m, (0, Y, .62), (.6, .42, .65), 'ashlar'); win(m, (0, Y - .13, .34), -1.57, .62, .78, 'gate')
    for i, (r_, k, off) in enumerate(((2.75, 11, .28), (1.95, 8, .1))):   # rows of burghers' houses
        for j in range(k):
            t = -1.57 + off + 2 * math.pi * (j + .5) / k; x, y = math.cos(t) * r_, math.sin(t) * r_
            if (abs(x) < .35 and y < 0) or (L and j % 2): continue
            gable(m, (x, y, 0), (g.uniform(.5, .72), g.uniform(.36, .46), g.uniform(.34, .55)), g.uniform(.28, .4), t + math.pi / 2 + g.uniform(-.15, .15), 'thatch' if False else 'ashlar', 'roof', (1.05, .98, .85), [BROWN, (.58, .20, .11), (.42, .22, .14)][int(g.integers(3))], L=L)
    # citadel on its mound
    cyl(m, (0, .35, 0), [(1.45, 0), (1.2, .42), (.0, .46)], 10 if not L else 7, 'ground', (.62, .68, .42)); bx(m, (0, .35, .4), (1.35, 1.2, 1.35), 'ashlar', (1.04, 1.02, .97))
    for sx in (-1, 1):
        for sy in (-1, 1): tower(m, sx * .7, .35 + sy * .62, .25, 2.25 + .35 * (sy > 0), L, SLATE, .95, z0=.35, facing=math.atan2(sy, sx))
    gable(m, (0, .35, 1.75), (1.15, .95, .35), .75, 0, 'ashlar', 'roof', rt=SLATE, L=L); tower(m, 0, .55, .34, 3.7, L, SLATE, 1.35, z0=1.6, facing=-1.57, wins=2); flag(m, (0, .55, 5.05), .5, (.8, .06, .05), L)
    for x in (-.35, .35): win(m, (x, .35 - .6, 1.2), -1.57, .2, .38)
    win(m, (0, .35 - .6, .72), -1.57, .34, .5, 'gate')
    for x, y in ((-4.2, -1.2), (4.25, .9), (-3.9, 2.1), (3.6, -2.9)) if not L else (): tree(m, (x, y, 0), .8, .3)
    return m


def town_halftusk(name, L):
    m = mt(name, 102); g = m.g; base(m, 4.6, tint=(.72, .60, .46), L=L, bump=.12); T = (.10, .52, .52); n = 50 if not L else 24
    for i in range(n):   # palisade of leaning trunks
        t = -1.57 + 2 * math.pi * (i + .5) / n; r = 3.55 + g.uniform(-.12, .12)
        if abs(((t + 1.57 + math.pi) % (2 * math.pi)) - math.pi) < .26: continue
        d = V3(math.cos(t), math.sin(t), 0); h = g.uniform(1.0, 1.5); tb(m, [d * r - [0, 0, .1], d * (r + .08) + [0, 0, h * .72], d * (r + .14) + [0, 0, h]], [.165, .145, .0], 5 if not L else 3, 'planks', np.array([.8, .68, .56]) * g.uniform(.7, 1.1))
        if i % 4 == 0 and not L: spike(m, d * (r + .05) + [0, 0, .15], d * (r + .95) + [0, 0, .72], .06, 'planks', 4, (.9, .8, .65))
    for t in (.6, 2.55, -.35, -2.8): # crude watch towers
        x, y = math.cos(t) * 3.35, math.sin(t) * 3.35
        for sx in (-1, 1):
            for sy in (-1, 1): tb(m, [(x + sx * .34, y + sy * .34, 0), (x + sx * .22, y + sy * .22, 1.75)], .05, 4 if not L else 3, 'planks', (.7, .6, .5))
        bx(m, (x, y, 1.6), (.66, .66, .34), 'planks', (.85, .75, .62), t); cyl(m, (x, y, 0), [(.55, 2.1), (.0, 2.75)], 6 if not L else 4, 'hide', (.9, .62, .45)); [tb(m, [(x + a, y + b, 1.9), (x + a, y + b, 2.15)], .035, 3) for a, b in ((-.25, 0), (.25, 0))]
    # bone gate: two colossal tusks and a skull
    for s in (-1, 1): tb(m, [(s * .72, -3.6, -.1), (s * 1.0, -3.75, .9), (s * .82, -3.8, 1.75), (s * .22, -3.7, 2.45)], [.26, .23, .16, .0], 7 if not L else 5, 'bone'); bx(m, (s * .72, -3.6, 0), (.5, .5, .4), 'cliff', (.75, .72, .7), .3)
    tb(m, [(-1.0, -3.62, 1.35), (1.0, -3.62, 1.35)], .085, 5, 'planks'); mskull(m, (0, -3.72, 1.32), .62, L); win(m, (0, -3.35, .5), -1.57, 1.2, 1.1, 'void') if False else None
    # great war-hall: hide and timber beehive with ribs
    cyl(m, (0, .4, 0), [(1.55, 0), (1.45, .65), (1.0, 1.35), (.42, 1.85), (.3, 2.05)], 10 if not L else 7, 'hide', (.86, .62, .46), unit=.6); cyl(m, (0, .4, 0), [(.42, 2.0), (.5, 2.3), (.0, 3.0)], 7 if not L else 5, 'hide', np.array(T) * 1.5)
    for i in range(7 if not L else 4): t = 2 * math.pi * i / (7 if not L else 4) + .3; c, s_ = math.cos(t), math.sin(t); tb(m, [(c * 1.68, .4 + s_ * 1.68, 0), (c * 1.55, .4 + s_ * 1.55, .75), (c * 1.02, .4 + s_ * 1.02, 1.5), (c * .72, .4 + s_ * .72, 2.35)], [.11, .10, .08, 0], 5, 'bone')
    bx(m, (0, -1.02, 0), (.9, .5, .85), 'planks', (.8, .7, .6)); win(m, (0, -1.27, .40), -1.57, .6, .72, 'void'); mskull(m, (0, -1.3, .95), .42, L); 
    for i in range(9 if not L else 5): # tents
        t = -1.57 + .55 + (2 * math.pi - 1.1) * i / (8 if not L else 4); r = 2.55; x, y = math.cos(t) * r, math.sin(t) * r; h = g.uniform(.7, 1.0); cyl(m, (x, y, 0), [(h * .55, 0), (.04, h)], 6 if not L else 4, 'hide', np.array([[1., .74, .52], [.62, .5, .42], np.array(T) * 1.4][i % 3]), unit=9); [tb(m, [(x, y, h * .9), (x + .1 * math.cos(q), y + .1 * math.sin(q), h * 1.2)], [.02, .012], 3) for q in (0, 2, 4)] if not L else None
    cyl(m, (0, -2.1, .05), [(.3, 0), (.0, .1)], 7, 'cells', split=False) if False else embers(m, (0, -2.05, .06), .3, L); flag(m, (1.05, -3.65, 1.5), 1.1, T, L, .6); flag(m, (-1.05, -3.65, 1.5), 1.1, T, L, .6, 2.6); flag(m, (0, .4, 2.9), .9, T, L, .7); return m


def embers(m, c, r, L=0):
    n = 7; a = np.linspace(0, 2 * math.pi, n + 1)[:-1]; i = MC.index('ember'); m.add([np.asarray(c, float) + [math.cos(t) * r, math.sin(t) * r, 0] for t in a] + [np.asarray(c, float) + [0, 0, r * .5]], [(k, (k + 1) % n, n) for k in range(n)], [np.array([[i * 32 + 16 + 13 * math.cos(a[q % n]), 1008 + 13 * math.sin(a[q % n])] for q in (k, k + 1)] + [[i * 32 + 16, 1008]]) / 1024 for k in range(n)], 'map')
    if not L: [m.push(t=c) and rockm(m, (math.cos(t) * r * 1.25, math.sin(t) * r * 1.25, 0), (.17, .15, .13)) or m.pop() for t in a]


def rockm(m, c, s, tint=(.9, .88, .86), n=8, st='cliff'): blob(m, c, np.asarray(s) / 1.6, tint, 0, st, n=n)


def mskull(m, c, s, L=0, horns=0):
    """Low-poly skull facing -Y, height about s."""
    c = np.asarray(c, float); blob(m, c + [0, 0, .12 * s], (.40 * s, .44 * s, .38 * s), (1.05, 1.02, .95), L, 'bone', n=18 if not L else 10); bx(m, c + [0, -.22 * s, -.46 * s], (.40 * s, .36 * s, .34 * s), 'bone', (1, .97, .9), unit=9)
    for sx in (-1, 1): win(m, c + [sx * .16 * s, -.40 * s, .10 * s], -1.57, .19 * s, .21 * s, 'void')
    if horns:
        for sx in (-1, 1): t = np.linspace(-.6, 4.2, 9 if not L else 6); tb(m, np.c_[c[0] + sx * (.78 * s * horns + .52 * s * horns * -np.cos(t) * 1.0), c[1] + .04 - .10 * s * t, c[2] + .30 * s + .52 * s * horns * np.sin(t)], np.linspace(.17 * s * horns, .01, len(t)), 6 if not L else 4, 'bone', (.62, .48, .36))


def town_sylvan(name, L):
    m = mt(name, 103); g = m.g; base(m, 4.5, tint=(.50, .66, .30), tint2=(.42, .5, .24), L=L, bump=.14); LF, GO = (.55, .78, .28), (1., .86, .30)
    # world-tree: roots, twisted trunk, tiered canopy pierced by the high spire
    for i in range(7 if not L else 4): t = 2 * math.pi * i / (7 if not L else 4) + .2; c, s = math.cos(t), math.sin(t); tb(m, [(c * 1.9, .3 + s * 1.9, -.05), (c * 1.05, .3 + s * 1.05, .30), (c * .45, .3 + s * .45, 1.1)], [.05, .17, .26], 5, 'planks', (.72, .66, .56))
    cyl(m, (0, .3, 0), [(.85, 0), (.55, .8), (.42, 2.0), (.55, 3.0)], 9 if not L else 6, 'planks', (1.35, 1.25, 1.05), unit=.6)
    for i in range(6 if not L else 4): t = 2 * math.pi * i / (6 if not L else 4) + .5; c, s = math.cos(t), math.sin(t); tb(m, [(c * .4, .3 + s * .4, 2.2), (c * .95, .3 + s * .95, 2.95), (c * 1.35, .3 + s * 1.35, 3.25)], [.17, .11, .05], 5 if not L else 3, 'planks', (.72, .66, .56)); blob(m, (c * 1.35, .3 + s * 1.35, 3.35 + .25 * (i % 2)), (.95, .88, .60), [LF, (.32, .50, .20), GO][i % 3], L, n=24 if not L else 11)
    blob(m, (0, .3, 3.9), (1.25, 1.2, .70), LF, L, n=26 if not L else 12); blob(m, (.55, -.45, 4.05), (.7, .65, .45), (.52, .68, .24), L); blob(m, (-.6, -.25, 4.2), (.65, .6, .42), (.36, .55, .2), L)
    a = np.linspace(0, 4.4 * math.pi, 26 if not L else 14); tb(m, np.c_[np.cos(a) * (.98 - .26 * np.sin(a / 14 * 3)), .3 + np.sin(a) * (.98 - .26 * np.sin(a / 14 * 3)), .1 + a / a[-1] * 2.5], .075, 4 if not L else 3, 'ivory')   # stair ribbon
    spire = lambda x, y, r, h, col, f, n=8: (cyl(m, (x, y, 0), [(r * 1.25, -.05), (r * .86, h * .30), (r * .74, h * .72), (r * 1.12, h * .92), (r * 1.0, h)], n if not L else 6, 'ivory', unit=.75), cyl(m, (x, y, h - .02), [(r * 1.38, 0), (r * 1.0, r * 1.0), (r * .42, r * 2.7), (.0, r * 5.6)], n if not L else 6, 'roof', col, unit=.55), None if L else [win(m, (x + math.cos(f + q) * r * .78, y + math.sin(f + q) * r * .78, h * z), f + q, r * .5, r * 1.05, 'teal' if q == 0 else 'warm') for q, z in ((0, .6), (.9, .42), (-.9, .78))])
    spire(0, .3, .30, 4.9, SILV, -1.57)
    pts = [(-2.35, -1.05, .30, 2.5), (2.35, -1.0, .30, 2.7), (-2.5, 1.5, .27, 2.1), (2.35, 1.75, .29, 2.35), (0.1, 2.75, .32, 3.0), (-1.25, -2.35, .24, 1.75), (1.25, -2.35, .24, 1.75)]
    for i, (x, y, r, h) in enumerate(pts): spire(x, y, r, h, GREEN if i % 2 else SILV, math.atan2(y, x))
    for (i, j, z) in ((0, 5, 1.05), (1, 6, 1.05), (0, 2, 1.35), (1, 3, 1.35), (2, 4, 1.3), (3, 4, 1.3)):   # flying causeways
        p, q = np.array(pts[i][:2]), np.array(pts[j][:2]); k = 6 if not L else 3; t = np.linspace(0, 1, k); X = p + (q - p) * t[:, None]; zz = z + .26 * np.sin(np.pi * t); w = unit(np.array([-(q - p)[1], (q - p)[0]])) * .10; A = [np.c_[X + w * s, zz + dz] for s, dz in ((-1, -.10), (1, -.10), (1, .05), (-1, .05), (-1, -.10))]; quads(m, np.array(A), 'ivory', angle=20, flip=False)
    tb(m, [(-.75, -2.75, 0), (-.72, -2.85, .8), (-.35, -2.9, 1.35), (0, -2.92, 1.55), (.35, -2.9, 1.35), (.72, -2.85, .8), (.75, -2.75, 0)], [.1, .09, .08, .1, .08, .09, .1], 6 if not L else 4, 'ivory')   # leaf arch
    for i in range(15 if not L else 7): t = g.uniform(0, 6.28); r = g.uniform(3.1, 4.1); x, y = math.cos(t) * r, math.sin(t) * r; (abs(x) > .8 or y > 0) and tree(m, (x, y, 0), g.uniform(.8, 1.35), g.uniform(.3, .48), [LF, (.26, .42, .18), GO][int(g.integers(3))], L)
    return m


def snowy(m, P, line, tint):
    """Rock grid whose faces above a jagged line use the snow swatch."""
    nv, nu = P.shape[:2]; v0, v1 = sv('cliff'); F, UV = [], []; ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[1], axis=0), axis=1))] / U
    for j in range(nv - 1):
        for i in range(nu - 1):
            k = [j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i]; q = P.reshape(-1, 3)[k]; b = q[:, 2].mean() > line + .45 * math.sin(i * 2.1) + .25 * math.sin(i * 5.3 + j); F.append(tuple(k))
            UV.append(np.array([[300 + 640 * (i / nu), 1020], [300 + 640 * ((i + 1) / nu), 1020], [300 + 640 * ((i + 1) / nu), 996], [300 + 640 * (i / nu), 996]]) / 1024 if b else np.array([[ds[i], v1], [ds[i + 1], v1], [ds[i + 1], v0], [ds[i], v0]]))
    m.add(P.reshape(-1, 3), F, UV, 'map', tint=tint, angle=32)


def town_khazdur(name, L):
    m = mt(name, 104); g = m.g; base(m, 4.6, 'ground', (.72, .72, .70), L=L); n, k = (22, 9) if not L else (12, 6)
    # mountain: polar height field, steep at the front where the hold door is cut
    A = np.linspace(0, 2 * math.pi, n + 1); P = np.zeros((k + 1, n + 1, 3))
    for j in range(k + 1):
        f = 1 - j / k
        for i, t in enumerate(A): 
            c, s = math.cos(t), math.sin(t); R = 4.1 + .35 * math.sin(3 * t + 1) + .25 * math.sin(7 * t); x, y = c * R * f, s * R * f * .84 + .75; h = 4.9 * (1 - f) ** 1.15 * (1 + .20 * math.sin(3 * t + .8) * f) + .42 * math.sin(t * 5 + j * 1.9) * (1 - f) * f * 3 + g.uniform(-.2, .2) * (0 < j < k); P[j, i] = (x, y, h - .12 * (j == 0)); 
            if y < -1.55 and abs(x) < 2.2: P[j, i, 1] = max(y, -1.55 + g.uniform(-.03, .03)); 
            if y < -1.2 and abs(x) < 2.0: P[j, i, 2] = min(P[j, i, 2] * .35, .1) if y < -1.6 else P[j, i, 2]
    P[:, -1] = P[:, 0]; snowy(m, P, 2.55, (1.0, .98, .96))
    for x, y, h, r in ((-1.75, 1.3, 3.6, 1.15), (1.7, 1.7, 3.2, 1.2), (.2, 2.4, 3.7, 1.0)): pk = [(r, 0.3), (r * .62, h * .5), (r * .28, h * .82), (0, h)]; q = np.array([[[x + math.cos(t) * rr * (1 + .18 * math.sin(t * 3 + z)), y + math.sin(t) * rr, z + .15 * math.sin(t * 4 + z * 3) * (z < h)] for t in np.linspace(0, 2 * math.pi, 8 if not L else 6)] for rr, z in pk]); q[:, -1] = q[:, 0]; snowy(m, q, 2.35, (.95, .94, .93))
    # hold door: stepped granite portal
    for i, (w, h, y) in enumerate(((3.0, 2.35, -1.62), (2.4, 2.05, -1.86), (1.85, 1.75, -2.08))):
        q = [(-w / 2, 0), (w / 2, 0), (w / 2, h * .74), (w * .28, h), (-w * .28, h), (-w / 2, h * .74)]; V = [(a, y, b) for a, b in q] + [(a, y + .5, b) for a, b in q]; v0, v1 = sv('granite'); uv = np.array([[a / U + .2, v1 + (v0 - v1) * min(1, b / 2.4)] for a, b in q]); F = [tuple(range(6))]; UV = [uv]
        for e in range(1, 6): f_ = (e + 1) % 6; F.append((e, e + 6, f_ + 6, f_)); UV.append(np.array([[.1, v1], [.1, v0], [.18, v0], [.18, v1]]))
        m.add(V, F, UV, 'map', tint=(1.12, 1.12, 1.15) if i % 2 else (.92, .92, .95), angle=20)
    y = -2.10
    for s in (-1, 1): bx(m, (s * .34, y - .02, 0), (.62, .06, 1.28), 'gold', (.85, .62, .42), unit=.32); win(m, (s * .30, y - .06, .72), -1.57, .34, .5, 'red')
    bx(m, (0, y - .04, 1.30), (1.5, .16, .16), 'gold', unit=9); win(m, (0, y - .02, 1.53), -1.57, .3, .3, 'ember')
    for s in (-1, 1):   # squat towers + braziers + terraces
        for (x, yy, r, h) in ((2.35, -2.15, .50, 2.1), (3.25, -1.2, .42, 1.6)):
            c = (s * x, yy); bx(m, (*c, -.1), (r * 2.2, r * 2.2, .5), 'granite', (.8, .8, .84)); bx(m, (*c, .4), (r * 1.8, r * 1.8, h - .4), 'granite', taper=.88); bx(m, (*c, h), (r * 2.1, r * 2.1, .28), 'granite', (1.1, 1.1, 1.12), unit=9); bx(m, (*c, h + .28), (r * 1.5, r * 1.5, .38), 'gold', (.72, .46, .30), taper=.25, unit=9); 
            for q, f in ((0, -1.57), (s * 1, 0)): win(m, (c[0] + (math.cos(f) if f == 0 else 0) * q * r * .87, c[1] + (math.sin(f)) * r * .87, h * .72), f if q >= 0 else math.pi, r * .5, r * .72, 'warm') if f != 0 or True else None
        bx(m, (s * .98, -2.55, 0), (.34, .34, .62), 'granite', taper=.8); embers(m, (s * .98, -2.55, .63), .15, 1)
        curtain(m, *(((1.0, -2.95), (2.35, -2.75)) if s > 0 else ((-2.35, -2.75), (-1.0, -2.95))), .62, .26, 'granite', L=L)
    for i in range(4): bx(m, (0, -2.4 - .30 * i, -.12), (1.9 + .3 * i, .32, .36 - .08 * i), 'granite', (.86, .86, .9))
    for i in range(7 if not L else 3): t = g.uniform(3.6, 5.8); r = g.uniform(3.6, 4.2); x, yy = math.cos(t) * r, math.sin(t) * r; abs(x) > 1.3 and tree(m, (x, yy, 0), 1.0, .28, (.22, .32, .20), L)
    return m


def town_hollow(name, L):
    m = mt(name, 105); g = m.g; base(m, 4.6, tint=(.34, .32, .36), tint2=(.42, .40, .38), L=L, bump=.12); O = 'obsidian'; T = (1.25, 1.2, 1.35)
    # broken curtain
    n = 9; a = [-math.pi / 2 + math.pi / n + 2 * math.pi * i / n for i in range(n)]; P = np.c_[np.cos(a), np.sin(a)] * 3.7
    for i in range(n):
        p, q = P[i - 1], P[i]
        if i == 0: d = (q - p); curtain(m, p, p + d * .30, 1.0, .24, O, T, L); curtain(m, q - d * .30, q, 1.0, .24, O, T, L)
        elif i in (3, 6): d = q - p; curtain(m, p, p + d * .38, .75, .24, O, T, L); curtain(m, p + d * .72, q, .5, .24, O, T, L); rockm(m, (*(p + d * .55), .05), (.6, .5, .3), (.45, .42, .5))
        else: curtain(m, p, q, 1.0, .24, O, T, L)
        tw = g.uniform(1.5, 1.9) if i not in (3, 6) else .95; cyl(m, (*P[i], 0), [(.36, -.1), (.27, .4), (.26, tw - .2), (.37, tw)], 6, O, T); (cyl(m, (*P[i], tw), [(.37, 0), (.13, .55), (.0, 1.25)], 6, O, (.9, .85, 1.1)) if tw > 1 else None); None if L or tw < 1 else win(m, (P[i][0] + math.cos(a[i]) * .24, P[i][1] + math.sin(a[i]) * .24, tw * .62), a[i], .16, .32, 'violet')
    # great spire: stepped ziggurat, ribbed shaft, crown of blades
    for i, (w, h, z) in enumerate(((3.1, .5, 0), (2.4, .5, .5), (1.75, .5, 1.0))): bx(m, (0, .5, z), (w, w, h), O, T, taper=.93)
    for i in range(5 if not L else 3): bx(m, (0, .5 - 1.62 - .16 * i + .55, 0), (.75, .18, 1.0 - .2 * i), O, (1.5, 1.45, 1.6))
    cyl(m, (0, .5, 0), [(.78, 1.5), (.52, 2.3), (.42, 3.6), (.52, 4.1), (.30, 4.5), (.0, 6.6)], 6, O, T, unit=.6)
    for i in range(6): t = math.pi / 3 * i; c, s = math.cos(t), math.sin(t); tb(m, [(c * 1.12, .5 + s * 1.12, 1.4), (c * .80, .5 + s * .80, 2.6), (c * .60, .5 + s * .60, 3.7), (c * .92, .5 + s * .92, 4.9)], [.14, .10, .08, .0], 4, O, (1.1, 1.05, 1.25)); f = t + math.pi / 6; [win(m, (math.cos(f) * r, .5 + math.sin(f) * r, z), f, .24, h, 'violet') for z, r, h in ((2.0, .56, .52), (2.95, .415, .48), (3.75, .40, .3))] if not L or i % 2 else None
    win(m, (0, .5 - .885, 1.25), -1.57, .4, .46, 'violet')
    for i, (x, y, h) in enumerate(((-2.4, -.9, 1.7), (2.5, -.6, 2.0), (-2.3, 2.2, 1.9), (2.2, 2.4, 1.6))): m.push(rotx(g.uniform(-.09, .09)) @ roty(g.uniform(-.12, .12)), (x, y, 0)); bx(m, (0, 0, -.1), (.34, .34, h), O, T, .5, taper=.62); bx(m, (0, 0, h - .1), (.21, .21, .28), O, T, .5, taper=.05, unit=9); win(m, (0, -.135, h * .6), -1.57, .10, .34, 'violet') if not L else None; m.pop()
    for i in range(12 if not L else 5):   # mausoleums and graves
        t = -1.57 + .45 + (2 * math.pi - .9) * i / (11 if not L else 4); r = 2.85 if i % 2 else 2.35; x, y = math.cos(t) * r, math.sin(t) * r + .1; gable(m, (x, y, 0), (.52, .4, .32), .26, t + math.pi / 2, O, O, (1.7, 1.6, 1.75), (1.3, 1.2, 1.5), cell='violet', L=L)
    for s in (-1, 1): tb(m, [(s * .75, -3.45, -.1), (s * .92, -3.5, .8), (s * .55, -3.55, 1.5), (s * .05, -3.55, 1.75)], [.15, .13, .10, .03], 5, 'bone', (.92, .88, .8))   # rib gate
    mskull(m, (0, -3.55, 1.75), .55, L)
    for x, y in ((-3.9, -1.9), (3.95, -1.6), (3.6, 2.6), (-3.5, 2.9)) if not L else (): tb(m, [(x, y, 0), (x + .05, y, .55), (x - .12, y + .05, 1.1)], [.07, .045, .01], 4, 'planks', (.4, .37, .38)); tb(m, [(x + .04, y, .5), (x + .35, y - .1, .9)], [.035, .005], 3, 'planks', (.4, .37, .38)); tb(m, [(x, y, .7), (x - .35, y + .12, .95)], [.03, .005], 3, 'planks', (.4, .37, .38))
    return m


def town_horned(name, L):
    m = mt(name, 106); g = m.g; base(m, 4.6, tint=(.88, .66, .38), tint2=(.66, .56, .34), L=L, bump=.12); k = 11
    for i in range(k):   # ring of horned menhirs
        t = -1.57 + 2 * math.pi * (i + .5) / k; x, y = math.cos(t) * 3.35, math.sin(t) * 3.35; h = g.uniform(1.35, 1.75); m.push(rotz(t + math.pi / 2) @ rotx(g.uniform(-.06, .06)), (x, y, 0)); cyl(m, (0, 0, 0), [(.36, -.1), (.33, h * .5), (.25, h * .93), (.0, h)], 6 if not L else 5, 'cliff', np.array([.92, .84, .74]) * g.uniform(.85, 1.1), unit=.9)
        for s in (-1, 1): tb(m, [(s * .16, 0, h * .84), (s * .50, 0, h * .95), (s * .62, 0, h + .28), (s * .46, 0, h + .62)], [.12, .10, .065, .0], 5 if not L else 4, 'bone', (.80, .66, .5))
        if not L: win(m, (0, -.30, h * .52), -1.57, .22, .22, 'red') if i % 2 == 0 else tb(m, [(-.32, -.1, h * .38), (0, -.36, h * .34), (.32, -.1, h * .38)], .04, 3, 'thatch', (.8, .3, .2))
        m.pop()
        if i % 2 and not L: p = V3(math.cos(t + math.pi / k) * 3.35, math.sin(t + math.pi / k) * 3.35, 0); rockm(m, p, (.5, .4, .4), (.8, .72, .62))
    # altar mound with the great bull skull
    cyl(m, (0, .55, 0), [(1.75, 0), (1.45, .42), (1.35, .46)], 10 if not L else 7, 'ground', (.72, .52, .30), unit=9); cyl(m, (0, .55, 0), [(1.3, .44), (1.15, .80), (.001, .84)], 9 if not L else 6, 'cliff', (.9, .8, .68), unit=9)
    bull(m, (0, .55, 1.95), 1.5, L); tb(m, [(0, .95, .6), (0, .8, 1.6)], [.2, .16], 5, 'planks', (.7, .6, .5)); embers(m, (0, -.45, .5), .20, L)
    for i in range(6): bx(m, (0, -1.0 - .2 * i, -.05), (.9, .22, .46 - .07 * i), 'cliff', (.85, .75, .62), unit=9) if not L or i < 3 else None
    for i in range(8 if not L else 5):   # longhouses / hide tents
        t = -1.57 + .62 + (2 * math.pi - 1.24) * i / (7 if not L else 4); r = 2.45; x, y = math.cos(t) * r, math.sin(t) * r + .1; h = g.uniform(.7, .95); cl = [(1., .72, .42), (.72, .20, .13), (.86, .60, .38)][i % 3]; q = t + math.pi / 2; m.push(rotz(q), (x, y, 0)); gable(m, (0, 0, -.05), (.95, .62, .10), h, 0, 'hide', 'hide', cl, cl, wins=0, L=L); [tb(m, [(e * .5, -.12, h * .9), (e * .5, .14, h * 1.42)], [.025, .012], 3, 'planks') or tb(m, [(e * .5, .12, h * .9), (e * .5, -.14, h * 1.42)], [.025, .012], 3, 'planks') for e in (-1, 1)] if not L else None; m.pop()
    for s in (-1, 1): bx(m, (s * .75, -3.5, 0), (.42, .4, 1.55), 'cliff', (.9, .82, .7), taper=.85); flag(m, (s * 1.35, -3.3, 0), 2.4, (.62, .10, .06), L, .6, 0 if s > 0 else 3.14)
    bx(m, (0, -3.5, 1.52), (2.1, .42, .28), 'cliff', (.95, .86, .74), unit=9); bull(m, (0, -3.72, 1.72), .62, L); return m


def bull(m, c, s, L=0):
    """Bull skull effigy facing -Y with ring horns; s = height."""
    c = np.asarray(c, float); q = [(-.20, .30), (.20, .30), (.27, .12), (.15, -.12), (.10, -.42), (.13, -.52), (-.13, -.52), (-.10, -.42), (-.15, -.12), (-.27, .12)][::-1]; q = q[::-1] if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(q, q[1:] + q[:1])) < 0 else q; v0, v1 = sv('bone'); n = len(q); cen = c + [0, -.26 * s, 0]; V = [c + V3(a * s, -.06 * s, b * s) for a, b in q] + [cen + V3(a * s * .55, 0, b * s * .72) for a, b in q] + [c + V3(a * s * .9, .16 * s, b * s) for a, b in q]; uv = lambda i, r: [.2 + q[i % n][0] * r * .1, v1 + (v0 - v1) * (q[i % n][1] * r + .52) / .85]
    F = [tuple(range(n, 2 * n))] + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)] + [((i + 1) % n, i, i + 2 * n, (i + 1) % n + 2 * n) for i in range(n)]; UV = [np.array([uv(i, .7) for i in range(n)])] + [np.array([uv(i, 1), uv(i + 1, 1), uv(i + 1, .7), uv(i, .7)]) for i in range(n)] * 2; m.add(V, F, UV, 'map', tint=(1.08, 1.04, .94), angle=30)
    for x in (-1, 1): win(m, c + V3(x * .165 * s, -.20 * s, .09 * s), -1.57 - x * -.45, .12 * s, .11 * s, 'red'); t = np.linspace(-1.5, 3.3, 12 if not L else 7); tb(m, np.c_[c[0] + x * s * (.55 + .36 * np.cos(t - .0) * 1.0 + 0 * t), c[1] - .02 * t * s, c[2] + s * (.55 + .36 * np.sin(t))], np.linspace(.125, .01, len(t)) * s, 7 if not L else 5, 'bone', (.58, .36, .24)); tb(m, [c + V3(x * .16 * s, 0, .20 * s), c + V3(x * .38 * s, 0, .20 * s), c + V3(x * .60 * s, .0, .19 * s)], np.array([.12, .13, .125]) * s, 7 if not L else 5, 'bone', (.58, .36, .24))
    if s > 1: a = np.linspace(0, 2 * math.pi, 11 if not L else 7); tb(m, np.c_[c[0] + np.cos(a) * .13 * s, np.full(len(a), c[1] - .16 * s), c[2] - .58 * s + np.sin(a) * .13 * s], .028 * s, 5 if not L else 3, 'gold')


def map_castle(name, L):
    m = mt(name, 107); g = m.g; base(m, 3.6, tint=(.60, .62, .40), L=L); n = 14 if not L else 9; cyl(m, (0, 0, 0), [(3.0, 0), (2.4, .55), (2.2, .75), (.001, .78)], n, 'ground', (.62, .66, .42), unit=.7); m.push(t=(0, 0, .7))
    R = 1.95; P = ringwall(m, R, 6, .85, L, lambda p, a: tower(m, p[0], p[1], .32, 1.4, L, None, facing=a, wins=1)); Y = -R * math.cos(math.pi / 6)
    for s in (-1, 1): tower(m, s * .46, Y - .05, .29, 1.55, L, SLATE, .85, facing=-1.57, wins=1)
    bx(m, (0, Y, .55), (.6, .4, .6)); win(m, (0, Y - .13, .3), -1.57, .58, .7, 'gate'); bx(m, (.1, .35, 0), (1.15, 1.05, 1.9), 'ashlar', (1.03, 1.01, .96)); 
    for sx in (-1, 1):
        for sy in (-1, 1): tower(m, .1 + sx * .58, .35 + sy * .52, .19, 2.2, L, None, facing=math.atan2(sy, sx), wins=1)
    gable(m, (.1, .35, 1.9), (.95, .85, .12), .7, 0, rt=SLATE, wins=0, L=L); gable(m, (-1.05, -.15, 0), (.7, .42, .4), .32, 1.3, rt=BROWN, L=L); gable(m, (1.12, -.35, 0), (.6, .4, .36), .3, 1.9, rt=BROWN, L=L); flag(m, (.68, .87, 2.2), .8, (.8, .7, .5), L); [win(m, (.1 + x, .35 - .525, 1.25), -1.57, .16, .3) for x in (-.25, .25)]; m.pop()
    for i in range(4): bx(m, (0, -2.0 - .28 * i, 0), (.8, .30, .66 - .17 * i), 'ground', (.8, .72, .56), unit=9)
    for x, y in ((-2.9, 1.0), (2.9, -.9), (2.6, 1.7), (-2.6, -1.8)): tree(m, (x, y, .1), .9, .33, L=L)
    return m


def map_village(name, L):
    m = mt(name, 108); g = m.g; base(m, 4.1, tint=(.62, .64, .40), L=L)
    for (x, y, l, d, h, a, r) in ((-1.2, -.7, 1.0, .62, .42, .2, 0), (.35, -1.2, .85, .56, .40, -.5, 0), (1.5, -.25, 1.05, .62, .44, 1.2, 0), (-.95, .85, .9, .58, .42, 2.0, 0), (.45, .8, 1.15, .66, .5, .1, 1), (1.7, 1.35, .8, .55, .4, .6, 0), (-2.3, .3, .75, .5, .38, 1.3, 0), (-.35, -2.15, .8, .5, .38, .15, 0), (2.55, 1.0, .7, .48, .36, 1.9, 0)): gable(m, (x, y, 0), (l, d, h), d * .82, a, 'ashlar', 'thatch' if not r else 'roof', (1.08, 1.0, .86), (1., .92, .74) if not r else BROWN, .10, L=L); q = rotz(a) @ V3(l * .25, d * .2, 0); bx(m, (x + q[0], y + q[1], h), (.13, .13, d * .95), 'ashlar', (.8, .78, .74), a, unit=9)
    x, y = -.35, 2.15; cyl(m, (x, y, 0), [(.46, 0), (.32, 1.35)], 8 if not L else 6, 'ashlar', (1.1, 1.03, .9)); cone(m, (x, y, 1.33), .42, .5, 8 if not L else 6, BROWN); hub = V3(x, y - .46, 1.35)
    for k in range(4): t = k * math.pi / 2 + .45; d = V3(math.cos(t), 0, math.sin(t)); e = V3(-math.sin(t), 0, math.cos(t)) * .20; tb(m, [hub, hub + d * 1.05], .025, 3); P = np.array([[hub + d * r + e * s for r in (.25, 1.02)] for s in (0, 1)]); quads(m, P, 'thatch', (1.2, 1.15, 1.1), vs=[.3, .6]); quads(m, P, 'thatch', (1.1, 1.05, 1.), vs=[.3, .6], flip=True)
    for (x, y, w, d, a, c) in ((-2.35, -1.75, 1.3, .95, .3, (.95, .82, .34)), (2.3, -1.65, 1.25, 1.0, -.35, (.46, .60, .22)), (3.15, .0, .7, .9, .1, (.95, .80, .32)), (-2.2, 1.75, 1.2, .8, -.5, (.50, .36, .22))):   # fields
        R = rotz(a); n = 5 if not L else 2; P = np.array([[R @ V3(-w / 2 + w * i / (2 * n), y_, .07 + .05 * (i % 2)) + V3(x, y, 0) for i in range(2 * n + 1)] for y_ in (-d / 2, d / 2)]); quads(m, P, 'thatch', c, vs=[0, 1], angle=10)
    for x, y in ((-3.0, -.4), (3.4, .9), (-.95, 3.0), (-1.5, -2.6), (1.0, -2.5), (-3.0, 1.1)): tree(m, (x, y, .02), g.uniform(.7, 1.05), g.uniform(.28, .38), L=L)
    gable(m, (1.05, 2.25, 0), (1.15, .62, .62), .52, .25, 'ashlar', 'roof', (1.12, 1.05, .93), SLATE, L=L); q = rotz(.25) @ V3(-.7, 0, 0) + [1.05, 2.25, 0]; bx(m, q, (.42, .42, 1.25), 'ashlar', (1.12, 1.05, .93), .25); cone(m, q + [0, 0, 1.24], .34, .85, 4, SLATE)   # chapel
    if not L:
        for (x0, y0, x1, y1) in ((-3.0, -1.0, -1.75, -.85), (1.55, -2.25, 1.75, -1.1), (3.0, -.05, 2.1, .1), (-2.9, 1.25, -1.6, 1.05)):   # fences
            d = np.array([x1 - x0, y1 - y0]); tb(m, [(x0, y0, .15), (x1, y1, .15)], .018, 3, 'planks', (1.2, 1.1, 1.)); [tb(m, [(x0 + d[0] * k / 5, y0 + d[1] * k / 5, 0), (x0 + d[0] * k / 5, y0 + d[1] * k / 5, .21)], .022, 3, 'planks', (1.2, 1.1, 1.)) for k in range(6)]
        for x, y in ((.9, -.15), (-1.75, -.1), (1.9, -1.0)): cyl(m, (x, y, 0), [(.17, 0), (.15, .13), (.0, .27)], 6, 'thatch', (1.1, 1., .75), unit=9)
    cyl(m, (-.1, -.15, 0), [(.16, 0), (.16, .16), (.10, .16), (.09, .05)], 7 if not L else 5, 'cliff', unit=9); return m


def map_ruin(name, L):
    m = mt(name, 109); g = m.g; base(m, 3.4, tint=(.58, .60, .40), L=L, bump=.12); T = (.86, .87, .82); n = 10 if not L else 7; a = np.linspace(0, 2 * math.pi, n + 1); top = [2.3, 2.7, 2.5, 1.9, 1.3, .8, .55, .9, 1.4, 1.9, 2.3] if not L else [2.3, 2.7, 1.9, .8, .6, 1.4, 1.9, 2.3]
    for r, f in ((.85, False), (.66, True)): P = np.array([[[math.cos(t) * r - .9, math.sin(t) * r + .6, h * k / 4 - .05] for t, h in zip(a, top)] for k in range(5)]); quads(m, P, 'ashlar', np.array(T) * (.62 if f else 1), flip=f)
    quads(m, np.array([[[math.cos(t) * r - .9, math.sin(t) * r + .6, h - .05] for t, h in zip(a, top)] for r in (.85, .66)]), 'cliff', (1, .95, .88), vs=[0, .3])
    curtain(m, (-.1, 1.1), (1.5, 1.45), 1.05, .24, tint=T, L=L, mer=False); curtain(m, (1.5, 1.45), (2.0, .2), .7, .24, tint=T, L=L, mer=False); curtain(m, (2.1, -.3), (2.2, -1.1), .4, .24, tint=T, L=L, mer=False); curtain(m, (-1.9, -.4), (-1.6, -1.7), .5, .24, tint=T, L=L, mer=False)
    for x, h in ((.35, 1.35), (1.25, 1.35)): bx(m, (x, -.75, 0), (.24, .28, h), 'ashlar', T)
    t = np.linspace(math.pi, 0, 7 if not L else 4); O = np.array([[(.8 + math.cos(q) * r, y, 1.3 + math.sin(q) * r) for q in t] for r, y in ((.34, -.89), (.58, -.89), (.58, -.61), (.34, -.61), (.34, -.89))]); quads(m, O, 'ashlar', T, vs=[0, .33, .66, .9, 1.], angle=20)
    for i, h in enumerate((1.25, .75, 1.5, .4, 1.0)): x, y = -.7 + .62 * i, -1.95 + .06 * i; cyl(m, (x, y, 0), [(.19, 0), (.13, .12), (.125, h)], 7 if not L else 5, 'ashlar', (1.0, 1.0, .95), unit=.7); cyl(m, (x, y, 0), [(.125, h), (.001, h + .04)], 7 if not L else 5, 'cliff', unit=9)
    for i in range(16 if not L else 6): rockm(m, (np.clip(g.normal(0, 1.4), -2.5, 2.5), np.clip(g.normal(0, 1.2), -2.2, 2.2), .08), (g.uniform(.3, .6), g.uniform(.25, .5), g.uniform(.3, .5)), (.85, .84, .78), 7)
    for x, y, h in ((-2.4, 1.3, 1.1), (2.6, 1.2, .9), (-.2, .55, .8), (2.7, -1.3, .8)): tree(m, (x, y, 0), h, h * .4, (.34, .44, .18), L=L)
    blob(m, (-1.6, .5, .5), (.3, .4, .55), (.30, .42, .17), L); return m


def lod(fn):
    def f(name, L): LQ[0] = L; return fn(name, L)
    return f


I_ = lambda fn, **k: (lod(fn), C(group='map', collision=C(type='none'), **k)); C = lambda **k: k
ITEMS = {f'map_town_{f}': I_(fn, faction=f) for f, fn in dict(ashkeep=town_ashkeep, halftusk=town_halftusk, sylvan=town_sylvan, khazdur=town_khazdur, hollow=town_hollow, horned=town_horned).items()} | dict(map_castle=I_(map_castle), map_village=I_(map_village), map_ruin=I_(map_ruin))
TEXSET = dict(map=dict(emissive=True, nq=74))
if __name__ == '__main__': build('map', ITEMS, TEXSET, sys.argv[1:] or None)
