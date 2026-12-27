"""Modelling kit.  Everything is modelled Z-up in metres with the front facing -Y (Blender convention); the GLB writer
converts to Y-up / front +Z.  Geometry goes through bpy meshes (welding, smoothing, triangulation), vertex AO through embree."""
import os, sys, json, math
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, bpy
from scipy.spatial import ConvexHull
HERE = os.path.dirname(os.path.abspath(__file__)); TEX = f'{HERE}/tex_cache'
STRIPS = dict(planks=(0, 240), beamA=(240, 84), beamB=(324, 84), log=(408, 104), bark=(512, 104), cells=(616, 128),
              band=(744, 48), plate=(792, 72), rope=(864, 32), bone=(896, 64), leather=(960, 64))
CELLS = ['endsq', 'endround', 'window', 'void', 'barreltop', 'boss', 'shutter', 'glow']
FSTRIPS = dict(canvas=(0, 448), hide=(448, 448), fur=(896, 80), hem=(976, 48))
_g = np.random.default_rng(200); _e = np.r_[0, np.cumsum(np.ones(4) + _g.uniform(-.17, .17, 4))]; _e = np.round(_e / _e[-1] * 240)
BOARDS = [(float(_e[i]), float(_e[i + 1] - _e[i])) for i in range(4)]
SCALE = dict(rock=2., stone=4., rubble=3., slate=3., thatch=3., plaster=4., trim=4., fabric=3., map=4., cloth=1.)
RECTS = np.array(json.load(open(f'{TEX}/stone_rects.json'))) if os.path.exists(f'{TEX}/stone_rects.json') else np.zeros((1, 4))
V3 = lambda *a: np.array(a, float)


def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
def rotz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def roty(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])
def rotx(a): c, s = math.cos(a), math.sin(a); return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])


def vnoise(p, scale=1., seed=0):
    """Cheap smooth 3D noise (-1..1): sum of random-phase sines."""
    g = np.random.default_rng(seed + 991); p = np.asarray(p, float) / scale; o = 0
    for i in range(6):
        d = unit(g.normal(size=3)) * g.uniform(.7, 2.4) * 2; o = o + np.sin(p @ d + g.uniform(0, 6.3))
    return o / 3.2


class Model:
    def __init__(s, name, seed=0, grime=(1.4, .5), ground=True, ao=(2.2, .30), var=.10):
        s.name = name; s.parts = []; s.children = []; s.g = np.random.default_rng(seed); s.grime = grime; s.ground = ground
        s.aop = ao; s.var = var; s.xf = []; s.pivot = V3(0, 0, 0)

    def child(s, name, pivot, **k):
        """Separate node. Geometry is given in the parent's space; pivot becomes the node origin."""
        c = Model(name, int(s.g.integers(1e9)), s.grime, s.ground, s.aop, s.var); c.pivot = np.asarray(pivot, float); s.children.append(c); return c

    # transform stack -----------------------------------------------------
    def push(s, R=None, t=(0, 0, 0)): s.xf.append((np.eye(3) if R is None else np.asarray(R, float), np.asarray(t, float))); return s
    def pop(s): s.xf.pop()

    def add(s, V, F, UV, mat, tint=(1, 1, 1), angle=35, vc=None, weight=None):
        """V nx3, F list of index tuples, UV list (per face) of kx2 arrays in glTF convention, tint rgb (linear mult) or nx3"""
        V = np.asarray(V, float).reshape(-1, 3)
        for R, t in reversed(s.xf): V = V @ R.T + t
        t = np.asarray(tint, float); t = np.broadcast_to(t, (len(V), 3)) if t.ndim == 1 else t
        s.parts.append(dict(V=V, F=F, UV=UV, mat=mat, tint=t, angle=angle))

    def toff(s, mat): return s.g.random(2) if mat != 'stone' else np.array([s.g.integers(0, 4) / 4 + s.g.random() * .1, s.g.integers(0, 10) / 10])

    # ---- faces with planar projection
    def polys(s, V, F, mat, uv='world', off=None, **k):
        """uv='world': box projection in local coords (4 m tile keeps courses horizontal). 'block': each face shows a single ashlar."""
        V = np.asarray(V, float); sc = SCALE[mat]; UV = []; off = np.zeros(2) if off is None else np.asarray(off)
        for f in F:
            P = V[list(f)]; n = np.zeros(3)
            for i in range(1, len(P) - 1): n += np.cross(P[i] - P[0], P[i + 1] - P[0])
            a = np.abs(n); ax = int(np.argmax(a * [1, 1, 1.05]))
            if ax == 2: q = np.c_[P[:, 0], P[:, 1]]
            elif ax == 1: q = np.c_[P[:, 0] * -np.sign(n[1]), P[:, 2]]
            else: q = np.c_[P[:, 1] * np.sign(n[0]), P[:, 2]]
            if uv == 'block':
                lo, hi = q.min(0), q.max(0); sz = np.maximum(hi - lo, .02); q = q - lo
                if sz[1] > sz[0] * 1.15: q = q[:, ::-1]; sz = sz[::-1]
                asp = RECTS[:, 2] / RECTS[:, 3]; c = np.abs(np.log(asp / (sz[0] / sz[1]))) + s.g.random(len(RECTS)) * .35
                r = RECTS[int(np.argmin(c))]; q = q / sz
                q = np.c_[(r[0] + 3 + q[:, 0] * (r[2] - 6)) / 1024, (r[1] + 3 + (1 - q[:, 1]) * (r[3] - 6)) / 1024]
            else: q = np.c_[q[:, 0] / sc + off[0], -q[:, 1] / sc + off[1]]
            UV.append(q)
        s.add(V, F, UV, mat, **k)

    def box(s, c, size, mat='stone', R=None, uv=None, skip='', taper=1., off=None, **k):
        """c = centre. skip: any of 'b' bottom 't' top. taper = top scale."""
        x, y, z = np.asarray(size, float) / 2
        V = np.array([[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z], [-x * taper, -y * taper, z], [x * taper, -y * taper, z], [x * taper, y * taper, z], [-x * taper, y * taper, z]])
        V = V @ (np.eye(3) if R is None else R).T + np.asarray(c, float)
        F = dict(b=(3, 2, 1, 0), t=(4, 5, 6, 7), f=(0, 1, 5, 4), r=(1, 2, 6, 5), k=(2, 3, 7, 6), l=(3, 0, 4, 7)); F = [v for q, v in F.items() if q not in skip]
        s.polys(V, F, mat, uv or ('block' if mat == 'stone' and max(size) < 1.6 else 'world'), off=off, **k)

    def chipbox(s, c, size, mat='stone', R=None, chips=3, amt=.12, bevel=0, uv=None, jit=.03, skipb=False, taper=1., **k):
        """Box with corners / edges knocked off by random planes (convex)."""
        h = np.asarray(size, float) / 2; P = _boxpoly(h, taper, s.g, jit); g = s.g; m = min(size)
        corners = [np.array(q) for q in np.ndindex(2, 2, 2)]
        for i in range(chips):
            q = corners[g.integers(8)] * 2. - 1
            if g.random() < .45: q[g.integers(3)] = 0
            n = unit(q * g.uniform(.5, 1.4, 3)); d = (np.abs(n) * h).sum() - m * amt * g.uniform(.4, 1.4); P = _clip(P, n, d)
        if bevel:
            for sx in (-1, 1):
                for sy in (-1, 1): n = unit([sx, sy, 0]); P = _clip(P, n, (np.abs(n) * h).sum() - bevel)
        V, F = _poly2mesh(P); V = V @ (np.eye(3) if R is None else R).T + np.asarray(c, float)
        if skipb: F = [f for f in F if not np.allclose(V[list(f), 2], V[:, 2].min(), atol=1e-4)]
        s.polys(V, F, mat, uv or ('block' if mat == 'stone' and max(size) < 1.8 else 'world'), angle=20, **k)

    def rock(s, c, size, mat='rubble', n=11, uv='rock', R=None, flat=0, **k):
        """Random convex boulder."""
        g = s.g; p = g.normal(size=(n, 3)); p /= np.linalg.norm(p, axis=1)[:, None]; p *= g.uniform(.82, 1.08, (n, 1)); p = p * np.asarray(size) / 2
        if flat: p[:, 2] = np.maximum(p[:, 2], -np.asarray(size)[2] * flat)
        if R is not None: p = p @ R.T
        h = ConvexHull(p); F = []
        for t, e in zip(h.simplices, h.equations):
            a, b, d = p[t]; F.append(tuple(t) if np.dot(np.cross(b - a, d - a), e[:3]) > 0 else (t[0], t[2], t[1]))
        used = sorted({i for f in F for i in f}); m = {j: i for i, j in enumerate(used)}; F = [tuple(m[i] for i in f) for f in F]; p = p[used]
        if uv == 'strip': v0, v1 = s.strip('bone', 6); q = p / np.abs(p).max() * .5 + .5; s.add(p + np.asarray(c), F, [np.c_[q[list(f), 0] * .08, v0 + (v1 - v0) * q[list(f), 2]] for f in F], 'trim', angle=60, **k)
        elif uv == 'rock': s.polys(p + np.asarray(c), F, mat, 'world', off=g.random(2), angle=k.pop('angle', 28), **k)
        else: s.polys(p + np.asarray(c), F, mat, uv, angle=k.pop('angle', 28), **k)

    def tris_by_mat(s): return {p['mat']: sum(len(f) - 2 for f in p['F']) for p in s.parts}

    def grid(s, P, mat, UV, flip=False, angle=50, two=False, **k):
        """P (nv, nu, 3) UV (nv, nu, 2). Default winding: normal = du x dv."""
        nv, nu = P.shape[:2]; V = P.reshape(-1, 3); uv = np.asarray(UV).reshape(-1, 2); F = []
        for j in range(nv - 1):
            for i in range(nu - 1):
                a = j * nu + i; f = (a, a + 1, a + nu + 1, a + nu); q = V[list(f)]
                if np.linalg.norm(q[0] - q[1]) < 1e-5: f = (f[0], f[2], f[3])
                elif np.linalg.norm(q[2] - q[3]) < 1e-5: f = (f[0], f[1], f[2])
                elif np.linalg.norm(q[0] - q[3]) < 1e-5: f = (f[0], f[1], f[2])
                elif np.linalg.norm(q[1] - q[2]) < 1e-5: f = (f[0], f[1], f[3])
                F.append(f[::-1] if flip else f)
        if two:
            F = [t for f in F for t in ([f] if len(f) == 3 else [(f[0], f[1], f[2]), (f[0], f[2], f[3])])]   # same diagonal on both sides, or the layers cut through each other
            n = len(V); V = np.r_[V, V]; F = F + [tuple(i + n for i in f[::-1]) for f in F]; uv = np.r_[uv, uv]
            if 'tint' in k and np.ndim(k['tint']) == 2: k['tint'] = np.r_[k['tint'], k['tint']]
        s.add(V, F, [uv[list(f)] for f in F], mat, angle=angle, **k)

    # ---- trim-sheet pieces
    def strip(s, name, inset=1.5):
        if name.startswith('board'):
            y, h = BOARDS[int(name[5:]) if len(name) > 5 else int(s.g.integers(4))]
        elif name in FSTRIPS: y, h = FSTRIPS[name]
        else: y, h = STRIPS[name]
        return (y + inset) / 1024, (y + h - inset) / 1024

    def cellrect(s, name, inset=2):
        i = CELLS.index(name); y = STRIPS['cells'][0]; return (i * 128 + inset) / 1024, (y + inset) / 1024, (i * 128 + 128 - inset) / 1024, (y + 128 - inset) / 1024

    def cell(s, c, right, up, w, h, name, crop=None, **k):
        """Quad showing one cell; normal = right x up."""
        c, r, u = np.asarray(c, float), unit(right) * w / 2, unit(up) * h / 2; u0, v0, u1, v1 = s.cellrect(name)
        if crop: u0, u1 = u0 + (u1 - u0) * crop[0], u0 + (u1 - u0) * crop[2]; v0, v1 = v0 + (v1 - v0) * crop[1], v0 + (v1 - v0) * crop[3]
        s.add([c - r - u, c + r - u, c + r + u, c - r + u], [(0, 1, 2, 3)], [np.array([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])], 'trim', **k)

    def beam(s, a, b, w=.2, h=None, strip='beamA', up=(0, 0, 1), caps='ab', taper=1., bow=0., segs=1, sides='tbfk', jit=.012, end='endsq', mat='trim', roll=0, **k):
        """Rectangular timber a->b, w across, h along `up`. sides: t top b bottom f / k = +-w sides."""
        a, b = np.asarray(a, float), np.asarray(b, float); h = h or w; L = np.linalg.norm(b - a); d = (b - a) / L
        x = np.cross(d, up); x = unit(x) if np.linalg.norm(x) > 1e-3 else unit(np.cross(d, [0, 1, .01])); y = np.cross(x, d)
        if roll: x, y = x * math.cos(roll) + y * math.sin(roll), y * math.cos(roll) - x * math.sin(roll)
        g = s.g; V = []; j = jit if jit else 0
        for i in range(segs + 1):
            t = i / segs; sc = 1 + (taper - 1) * t; c = a + (b - a) * t + y * bow * math.sin(math.pi * t)
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)): V.append(c + x * (sx * w / 2 * sc + g.uniform(-j, j)) + y * (sy * h / 2 * sc + g.uniform(-j, j)))
        F, UV = [], []; ln = L / SCALE['trim']
        for q, fc in enumerate('bftk'):
            if fc not in sides: continue
            v0, v1 = s.strip(strip) if strip != 'board' else s.strip('board'); u0 = g.random()
            for i in range(segs):
                o = i * 4; F.append((o + q, o + (q + 1) % 4, o + 4 + (q + 1) % 4, o + 4 + q)); ua, ub = u0 + ln * i / segs, u0 + ln * (i + 1) / segs
                UV.append(np.array([[ua, v0], [ua, v1], [ub, v1], [ub, v0]]))
        u0, v0, u1, v1 = s.cellrect(end) if end in CELLS else (0, 0, .02, .02); sq = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
        if end not in CELLS: va, vb = s.strip(end); sq = np.array([[.1, va], [.1 + w / 4, va], [.1 + w / 4, vb], [.1, vb]])
        if 'a' in caps: F.append((3, 2, 1, 0)); UV.append(sq)
        if 'b' in caps: o = segs * 4; F.append((o, o + 1, o + 2, o + 3)); UV.append(sq)
        s.add(V, [f[::-1] for f in F], [u[::-1] for u in UV], mat, angle=25, **k)

    def tube(s, pts, r, n=8, strip='log', caps='ab', end='endround', mat='trim', phase=0., wrap=1, usc=1., angle=62, squash=None, **k):
        """Round section swept along pts; r scalar or per point (0 = pointed)."""
        P = np.asarray(pts, float); m = len(P); r = np.broadcast_to(np.asarray(r, float), (m,)); T = np.gradient(P, axis=0) if m > 2 else np.repeat([P[1] - P[0]], 2, 0)
        T = np.array([unit(t) for t in T]); ref = np.array([0, 0, 1.]) if abs(T[0][2]) < .9 else np.array([1., 0, 0]); x = unit(np.cross(T[0], ref)); V = []; UV = []; F = []; g = s.g
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; u0 = g.random(); v0, v1 = s.strip(strip, 1.)
        for i in range(m):
            x = unit(x - T[i] * (x @ T[i])); y = np.cross(T[i], x)
            for q in range(n):
                a = 2 * math.pi * q / n + phase; sx, sy = squash or (1, 1); V.append(P[i] + (x * math.cos(a) * sx + y * math.sin(a) * sy) * max(r[i], 1e-4))
        for i in range(m - 1):
            ua, ub = u0 + dist[i] * usc / 4, u0 + dist[i + 1] * usc / 4
            for q in range(n):
                q2 = (q + 1) % n; va = v0 + (v1 - v0) * ((q * wrap / n) % 1); vb = v0 + (v1 - v0) * (((q + 1) * wrap / n - 1e-6) % 1)
                a, b, c, d = i * n + q, i * n + q2, (i + 1) * n + q2, (i + 1) * n + q
                if r[i + 1] <= 1e-3: F.append((a, b, c)); UV.append(np.array([[ua, va], [ua, vb], [ub, (va + vb) / 2]]))
                elif r[i] <= 1e-3: F.append((a, c, d)); UV.append(np.array([[ua, (va + vb) / 2], [ub, vb], [ub, va]]))
                else: F.append((a, b, c, d)); UV.append(np.array([[ua, va], [ua, vb], [ub, vb], [ub, va]]))
        an = np.arange(n) * 2 * math.pi / n
        if end in CELLS: u0, v0, u1, v1 = s.cellrect(end); disc = np.c_[(u0 + u1) / 2 + np.cos(an) * (u1 - u0) / 2 * .97, (v0 + v1) / 2 + np.sin(an) * (v1 - v0) / 2 * .97]
        else: va, vb = s.strip(end); disc = np.c_[.3 + np.cos(an) * .03, (va + vb) / 2 + np.sin(an) * (vb - va) / 2]
        if 'a' in caps and r[0] > 1e-3: F.append(tuple(range(n))[::-1]); UV.append(disc[::-1])
        if 'b' in caps and r[-1] > 1e-3: F.append(tuple((m - 1) * n + q for q in range(n))); UV.append(disc)
        s.add(V, F, UV, mat, angle=angle, **k)

    def stake(s, a, b, r, n=6, tip=.35, strip='log', **k):
        a, b = np.asarray(a, float), np.asarray(b, float); d = unit(b - a); m = b - d * tip
        s.tube([a, m], [r, r * .9], n, strip, caps='', **k); s.tube([m, b], [r * .9, 0], n, 'board1', caps='', angle=25, **k)

    def boards(s, o, along, across, th=.05, w=.24, strip='board', gap=.012, jit=.04, tilt=.012, skip=(), sides='tbfk', wj=.25, tint=None, **k):
        """Individually modelled planks filling the parallelogram o, along (grain), across. Thickness follows along x across."""
        o, along, across = [np.asarray(q, float) for q in (o, along, across)]; W = np.linalg.norm(across); L = np.linalg.norm(along); da, dc = along / L, across / W; nrm = unit(np.cross(da, dc))
        n = max(1, round(W / w)); ws = 1 + s.g.uniform(-wj, wj, n); e = np.r_[0, np.cumsum(ws)] / ws.sum() * W
        for i in range(n):
            if i in skip: continue
            c = o + dc * (e[i] + e[i + 1]) / 2 + nrm * s.g.uniform(-.4, .4) * th * .5; j0, j1 = s.g.uniform(-jit, jit, 2); tl = s.g.uniform(-tilt, tilt, 2)
            tt = s.g.uniform(.78, 1.12) * (np.asarray(tint) if tint is not None else np.ones(3))
            s.beam(c + da * j0 + dc * tl[0], c + along + da * j1 + dc * tl[1], e[i + 1] - e[i] - gap, th, strip, up=nrm, sides=sides, jit=.004, tint=tt, **k)

    def panel(s, o, along, across, strip='planks', mat='trim', nu=1, nv=None, flip=False, **k):
        """Flat boarded face using the plank strip (0.94 m of boards per repeat). Normal = along x across."""
        o, along, across = [np.asarray(q, float) for q in (o, along, across)]; W = np.linalg.norm(across); L = np.linalg.norm(along); y, h = (STRIPS | FSTRIPS)[strip]
        cov = h / 1024 * SCALE[mat]; n = nv or max(1, math.ceil(W / cov - .15)); v0, v1 = s.strip(strip)
        for i in range(n):
            f = min(1, W / n / cov); u0 = s.g.random(); st = s.g.uniform(0, 1 - f); a, b = v0 + (v1 - v0) * st, v0 + (v1 - v0) * (st + f)
            P = np.array([[o + along * q / nu + across * (i + r) / n for q in range(nu + 1)] for r in (0, 1)]); UV = np.array([[[u0 + L * q / nu / SCALE[mat], c] for q in range(nu + 1)] for c in (a, b)])
            s.grid(P, mat, UV, flip=flip, **k)

    def lathe(s, prof, n=16, mat='stone', c=(0, 0, 0), arc=None, urep=None, flip=False, angle=40, strip=None, noise=0., jitn=None, tint=(1, 1, 1), **k):
        """Surface of revolution, prof [(r, z)] bottom -> top (outward normals)."""
        arc = arc or (math.pi / n, 2 * math.pi + math.pi / n)   # full turn: a flat faces the front
        prof = np.asarray(prof, float); a = np.linspace(arc[0], arc[1], n + 1); P = np.zeros((len(prof), n + 1, 3)); UV = np.zeros((len(prof), n + 1, 2)); sc = SCALE[mat]
        rm = prof[:, 0].max(); per = (arc[1] - arc[0]) * rm / sc; per = urep or (max(1, round(per * 2)) / 2 if arc[1] - arc[0] > 6 else per)
        ds = np.r_[0, np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]; ver = np.abs(np.diff(prof[:, 1])).sum() > np.abs(np.diff(prof[:, 0])).sum() * 2
        for j, (r, z) in enumerate(prof):
            P[j] = np.c_[np.cos(a) * r, np.sin(a) * r, np.full(n + 1, z)] + np.asarray(c)
            UV[j] = np.c_[(a - arc[0]) / (arc[1] - arc[0]) * per, np.full(n + 1, -(z if ver else ds[j]) / sc)]
        if strip:
            v0, v1 = s.strip(strip); q = ds / ds[-1]; UV[..., 1] = (v1 + (v0 - v1) * q)[:, None]
        if noise:
            q = vnoise(P, 1.6, 3) * noise
            if arc[1] - arc[0] > 6: q[:, -1] = q[:, 0]
            P[..., 0] += np.cos(a) * q; P[..., 1] += np.sin(a) * q
        if np.ndim(tint) == 2: tint = np.repeat(np.asarray(tint)[:, None], n + 1, 1).reshape(-1, 3)
        s.grid(P, mat, UV, flip=flip, angle=angle, tint=tint, **k)

    def prism(s, outline, o, ax, ay, depth, mat='stone', caps='fk', side=True, uv='world', off=None, angle=30, sidemat=None, **k):
        """Extrude a closed 2D outline (CCW seen from the front). front plane at o, spanned by ax, ay; extends away from the viewer by depth."""
        o, ax, ay = [np.asarray(q, float) for q in (o, ax, ay)]; nr = np.cross(ax, ay); Q = np.asarray(outline, float); n = len(Q)
        A = o + Q[:, :1] * ax + Q[:, 1:] * ay; B = A - nr * depth; V = np.r_[A, B]; F = []
        if 'f' in caps: F.append(tuple(range(n)))
        if 'k' in caps: F.append(tuple(range(2 * n - 1, n - 1, -1)))
        if F: s.polys(V, F, mat, uv, off=off, angle=angle, **k)
        if side: s.polys(V, [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)], sidemat or mat, uv, off=off, angle=angle, **k)

    def roof(s, eA, eB, rB, rA, mat='slate', th=.14, sag=.12, nu=6, nv=4, wob=.03, curve=0., under=True, v0=0., tint=(1, 1, 1), edge='board', **k):
        """One roof slope: eave A->B (left to right seen from outside), ridge above. Sags, has thickness."""
        eA, eB, rB, rA = [np.asarray(q, float) for q in (eA, eB, rB, rA)]; P = np.zeros((nv + 1, nu + 1, 3)); UV = np.zeros((nv + 1, nu + 1, 2)); sc = SCALE[mat]; nr = unit(np.cross(eB - eA, rA - eA)); LS = np.linalg.norm((rA + rB) / 2 - (eA + eB) / 2)
        ex = unit(eB - eA)
        for j in range(nv + 1):
            t = j / nv
            for i in range(nu + 1):
                q = i / nu; p = (eA * (1 - q) + eB * q) * (1 - t) + (rA * (1 - q) + rB * q) * t
                p = p - V3(0, 0, 1) * sag * math.sin(math.pi * q) * (.35 + .65 * t) + nr * (curve * -math.sin(math.pi * t)); p = p + nr * (wob * vnoise(p, 1.3, 7) if 0 < i < nu else 0)
                P[j, i] = p; UV[j, i] = [(p @ ex) / sc, ((1 - t) * LS) / sc + v0]
        T = P + nr * th; s.grid(T, mat, UV, tint=tint, **k)
        if under: s.grid(P[[0, -1]] if nv > 1 else P, 'trim', _stripuv(s, 'planks', P[[0, -1]]), flip=True, tint=(.6, .55, .5))
        # visible thickness on the eave and the two verges
        for a, b in ((P[0], T[0]), (P[::-1, 0], T[::-1, 0]), (P[:, -1], T[:, -1])):
            if mat == 'thatch':
                d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))] / sc; uv = np.array([np.c_[d, 0 * d + .275], np.c_[d, 0 * d + .275 - th / sc]]); s.grid(np.array([a, b]), mat, uv, tint=np.asarray(tint) * .8)
            else: s.grid(np.array([a, b]), 'trim', _stripuv(s, edge, np.array([a, b])), tint=(.8, .8, .8))

    def sdf(s, f, lo, hi, res, tris, mat='trim', strip='bone', angle=70, R=None, t=(0, 0, 0), scale=1., usc=1., **k):
        """Marching-cubes blob, decimated."""
        from skimage.measure import marching_cubes; import fast_simplification as fs
        lo, hi = np.asarray(lo, float), np.asarray(hi, float); n = np.maximum(((hi - lo) / res).astype(int), 4) + 1; ax = [np.linspace(lo[i], hi[i], n[i]) for i in range(3)]
        X = np.stack(np.meshgrid(*ax, indexing='ij'), -1); d = f(X); V, F, _, _ = marching_cubes(d, 0, spacing=tuple((hi - lo) / (n - 1))); V = V + lo; F = F[:, ::-1] if _vol(V, F) < 0 else F
        V, F = fs.simplify(V.astype(np.float32), F.astype(np.int32), target_count=tris, agg=3); V = V.astype(float); F = F if _vol(V, F) > 0 else F[:, ::-1]
        if strip: v0, v1 = s.strip(strip, 4); z = (V[:, 2] - V[:, 2].min()) / np.ptp(V[:, 2]); uv = np.c_[(V[:, 0] + V[:, 1] * .6) / 4 * scale * usc + s.g.random(), v1 + (v0 - v1) * z]
        W = V * scale; W = W @ (np.eye(3) if R is None else R).T + np.asarray(t); F = [tuple(map(int, q)) for q in F]
        if strip: s.add(W, F, [uv[list(q)] for q in F], mat, angle=angle, **k)
        else: s.polys(W, F, mat, 'world', off=s.g.random(2), angle=angle, **k)


def _vol(V, F): a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; return np.einsum('ij,ij', a, np.cross(b, c))


def _stripuv(s, strip, P):
    v0, v1 = s.strip(strip); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[0], axis=0), axis=1))] / 4 + s.g.random(); UV = np.zeros(P.shape[:2] + (2,)); n = len(P)
    for j in range(n): UV[j] = np.c_[d, np.full(len(d), v1 + (v0 - v1) * j / (n - 1))]
    return UV


def _boxpoly(h, taper, g, jit):
    x, y, z = h; j = lambda: g.uniform(-jit, jit, 3) * min(h) if jit else 0
    # tilted planes instead of moved corners keep it convex and planar
    P = [np.array(q, float) for q in ([[-9, -9, -9], [-9, 9, -9], [9, 9, -9], [9, -9, -9]], [[-9, -9, 9], [9, -9, 9], [9, 9, 9], [-9, 9, 9]], [[-9, -9, -9], [9, -9, -9], [9, -9, 9], [-9, -9, 9]],
                                      [[9, -9, -9], [9, 9, -9], [9, 9, 9], [9, -9, 9]], [[9, 9, -9], [-9, 9, -9], [-9, 9, 9], [9, 9, 9]], [[-9, 9, -9], [-9, -9, -9], [-9, -9, 9], [-9, 9, 9]])]
    P = [q * max(h) for q in P]; tl = (1 - taper)
    for n, d in (([1, 0, tl * x / (2 * z)], x * (1 + taper) / 2), ([-1, 0, tl * x / (2 * z)], x * (1 + taper) / 2), ([0, 1, tl * y / (2 * z)], y * (1 + taper) / 2), ([0, -1, tl * y / (2 * z)], y * (1 + taper) / 2), ([0, 0, 1], z), ([0, 0, -1], z)):
        nn = np.asarray(n, float); 
        if n != [0, 0, -1]: nn = nn + g.normal(0, jit * .6, 3) if jit else nn
        P = _clip(P, nn, d)
    return P


def _clip(P, n, d):
    out, cap = [], []
    for q in P:
        s = q @ n - d; k = len(q); r = []
        for i in range(k):
            a, b = s[i], s[(i + 1) % k]
            if a <= 1e-9: r.append(q[i])
            if (a < -1e-9 and b > 1e-9) or (a > 1e-9 and b < -1e-9): p = q[i] + (q[(i + 1) % k] - q[i]) * (a / (a - b)); r.append(p); cap.append(p)
        if len(r) >= 3: out.append(np.array(r))
    if len(cap) >= 3:
        c = np.array(cap); m = c.mean(0); x = unit(np.cross(n, [0.3, .5, .8])); y = unit(np.cross(n, x)); an = np.arctan2((c - m) @ y, (c - m) @ x); c = c[np.argsort(an)]
        keep = [0]
        for i in range(1, len(c)):
            if np.linalg.norm(c[i] - c[keep[-1]]) > 1e-5: keep.append(i)
        if len(keep) > 1 and np.linalg.norm(c[keep[-1]] - c[keep[0]]) < 1e-5: keep.pop()
        if len(keep) >= 3: out.append(c[keep])
    return out


def _poly2mesh(P):
    V = np.concatenate(P); u, inv = np.unique(np.round(V, 5), axis=0, return_inverse=True); inv = inv.ravel(); F = []; o = 0
    for q in P:
        f = []
        for i in inv[o:o + len(q)]:
            if not f or f[-1] != i: f.append(int(i))
        if len(f) > 1 and f[0] == f[-1]: f.pop()
        if len(f) >= 3: F.append(tuple(f))
        o += len(q)
    return u, F


# ================================================================== finalise
def _bpymesh(m):
    """All parts -> one bpy mesh; returns triangle soup arrays."""
    VV, FF, UU, MM, TT, AA = [], [], [], [], [], []; mats = []; o = 0
    for p in m.parts:
        V, inv = np.unique(np.round(p['V'], 5), axis=0, return_inverse=True); inv = inv.ravel()
        if p['mat'] not in mats: mats.append(p['mat'])
        VV.append(V)
        for f, u in zip(p['F'], p['UV']):
            f = list(f); q = [int(inv[i]) for i in f]
            keep = [i for i in range(len(q)) if q[i] != q[i - 1]]
            if len(set(q[i] for i in keep)) < 3 or len(set(q[i] for i in keep)) != len(keep): continue
            FF.append([q[i] + o for i in keep]); UU.append(np.asarray(u)[keep]); MM.append(mats.index(p['mat'])); TT.append(p['tint'][[f[i] for i in keep]]); AA.append(p['angle'])
        o += len(V)
    me = bpy.data.meshes.new(m.name); me.from_pydata(np.concatenate(VV).tolist(), [], FF); me.polygons.foreach_set('material_index', np.array(MM, np.int32)); me.polygons.foreach_set('use_smooth', np.ones(len(FF), bool))
    # sharp edges by each part's own angle
    me.update(); fn = np.zeros(len(me.polygons) * 3, np.float32); me.polygons.foreach_get('normal', fn); fn = fn.reshape(-1, 3)
    if len(me.polygons) != len(FF): raise RuntimeError('polygon count changed')
    ls = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ls); lt = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt)
    le = np.zeros(len(me.loops), np.int32); me.loops.foreach_get('edge_index', le); pl = np.repeat(np.arange(len(ls)), lt); order = np.argsort(le, kind='stable'); e, first, cnt = np.unique(le[order], return_index=True, return_counts=True)
    sharp = np.ones(len(me.edges), bool); two = cnt == 2; a, b = pl[order[first[two]]], pl[order[first[two] + 1]]; ang = np.degrees(np.arccos(np.clip((fn[a] * fn[b]).sum(1), -1, 1))); AA = np.array(AA, float); sharp[e[two]] = ang > np.minimum(AA[a], AA[b])
    at = me.attributes.new('sharp_edge', 'BOOLEAN', 'EDGE'); at.data.foreach_set('value', sharp); me.update()
    cn = np.zeros(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', cn); cn = cn.reshape(-1, 3)
    me.calc_loop_triangles(); tl = np.zeros(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('loops', tl); tp = np.zeros(len(me.loop_triangles), np.int32); me.loop_triangles.foreach_get('polygon_index', tp)
    lv = np.zeros(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv); co = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    # order of loops equals order of FF corners
    uv = np.concatenate(UU); tint = np.concatenate(TT); bpy.data.meshes.remove(me)
    pos = co[lv]; tri = tl.reshape(-1, 3); ar = np.linalg.norm(np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]]), axis=1) > 1e-8
    return dict(pos=pos, nrm=cn, uv=uv, tint=tint, tri=tri[ar], tmat=np.array(MM)[tp][ar], mats=mats, fnl=fn[pl], cen=(np.add.reduceat(pos, ls, axis=0) / lt[:, None])[pl])


def _cull(m, d, tris, nr=28):
    """Drop triangles nobody can see (backs of stones set in a wall, timber ends inside other timber...)."""
    t = d['tri']; A, B, C = [d['pos'][t[:, i]].astype(float) for i in range(3)]; fn = np.cross(B - A, C - A); fn /= np.linalg.norm(fn, axis=1)[:, None] + 1e-12; c = (A + B + C) / 3
    S = np.stack([c, A * .9 + c * .1, B * .9 + c * .1, C * .9 + c * .1, (A + B) / 2 * .94 + c * .06, (B + C) / 2 * .94 + c * .06, (A + C) / 2 * .94 + c * .06], 1); k = S.shape[1]; n = len(t); T = tris; ng = len(tris)
    if m.ground: b = 400.; T = np.r_[tris, np.array([[[-b, -b, -.01], [b, -b, -.01], [b, b, -.01]], [[-b, -b, -.01], [b, b, -.01], [-b, b, -.01]]])]
    sc = _scene(T); fT = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); g = np.random.default_rng(3); D = g.normal(size=(n, k, nr, 3)); D /= np.linalg.norm(D, axis=-1)[..., None]; D = D + fn[:, None, None] * 1.02; D /= np.linalg.norm(D, axis=-1)[..., None]
    O = (S + fn[:, None] * .006)[:, :, None].repeat(nr, 2).reshape(-1, 3).astype(np.float32); D = D.reshape(-1, 3).astype(np.float32); r = sc.run(O, D, output=1); p = np.asarray(r['primID']); tf = np.asarray(r['tfar']); hit = p >= 0
    back = np.zeros(len(p), bool); back[hit] = (fT[p[hit]] * D[hit]).sum(1) > 0; vis = (~hit) | (~back & (tf > np.where(p >= ng, .25, .12)))
    back = back.reshape(n, k, nr).mean(2); vis = vis.reshape(n, k, nr).mean(2); hid = ((back > .45) | (vis < .035)).all(1)
    big = np.flatnonzero(hid & (np.linalg.norm(np.cross(B - A, C - A), axis=1) * .5 > .12))
    if len(big):   # second look at large triangles: a small visible patch between the 7 samples must not open a hole
        kk = 90; u = np.sqrt(g.random((len(big), kk))); v = g.random((len(big), kk)); X = A[big][:, None] * (1 - u)[..., None] + B[big][:, None] * (u * (1 - v))[..., None] + C[big][:, None] * (u * v)[..., None] + fn[big][:, None] * .006; Dd = g.normal(size=(len(big), kk, 16, 3)); Dd /= np.linalg.norm(Dd, axis=-1)[..., None]; Dd = Dd + fn[big][:, None, None] * 1.02; Dd /= np.linalg.norm(Dd, axis=-1)[..., None]; Dd = Dd.reshape(-1, 3).astype(np.float32)
        r = sc.run(X[:, :, None].repeat(16, 2).reshape(-1, 3).astype(np.float32), Dd, output=1); p = np.asarray(r['primID']); tf = np.asarray(r['tfar']); hit = p >= 0; bk = np.zeros(len(p), bool); bk[hit] = (fT[p[hit]] * Dd[hit]).sum(1) > 0; vs = (~hit) | (~bk & (tf > np.where(p >= ng, .25, .12))); sh = (len(big), kk, 16); hid[big] = ((bk.reshape(sh).mean(2) > .4) | (vs.reshape(sh).mean(2) < .06)).all(1)
    if os.environ.get('AUDIT'):   # inside-out surfaces: open space behind, solid in front
        O2 = (c - fn * .02)[:, None].repeat(40, 1).reshape(-1, 3).astype(np.float32); D2 = g.normal(size=(n, 40, 3)); D2 /= np.linalg.norm(D2, axis=-1)[..., None]; D2 = (D2 - fn[:, None] * 1.02); D2 /= np.linalg.norm(D2, axis=-1)[..., None]; r = sc.run(O2, D2.reshape(-1, 3).astype(np.float32), output=1); p2 = np.asarray(r['primID']).reshape(n, 40); esc = ((p2 < 0) | (p2 >= ng)).mean(1)
        O3 = (c + fn * .02)[:, None].repeat(40, 1).reshape(-1, 3).astype(np.float32); r = sc.run(O3, (-D2).reshape(-1, 3).astype(np.float32), output=1); p3 = np.asarray(r['primID']).reshape(n, 40); esc3 = ((p3 < 0) | (p3 >= ng)).mean(1); bad = (esc > .3) & (esc3 < .06)
        if bad.any(): print('  AUDIT', m.name, {d['mats'][i]: int(bad[d['tmat'] == i].sum()) for i in set(d['tmat'][bad].tolist())}, np.round(c[bad][:4], 2).tolist())
    d['tri'] = t[~hid]; d['tmat'] = d['tmat'][~hid]


def _scene(tris):
    from embreex import rtcore_scene as rs; from embreex.mesh_construction import TriangleMesh
    sc = rs.EmbreeScene(); TriangleMesh(sc, tris.astype(np.float32)); return sc


def _ao(m, d, tris, nr=56):
    dist, floor = m.aop; key = np.round(np.c_[d['pos'] * 200, d['nrm'] * 20]).astype(np.int64); _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    cnt = np.bincount(inv); pull = d['pos'] * .62 + d['cen'] * .38; PP = np.stack([np.bincount(inv, pull[:, i]) / cnt for i in range(3)], 1); P, Nn = d['pos'][idx].astype(float), d['nrm'][idx].astype(float); fn = d['fnl'][idx].astype(float); g = np.random.default_rng(5); T = tris
    if m.ground: b = 400.; T = np.r_[tris, np.array([[[-b, -b, -.01], [b, -b, -.01], [b, b, -.01]], [[-b, -b, -.01], [b, b, -.01], [-b, b, -.01]]])]
    sc = _scene(T); fnT = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n = len(P); u, v = (np.arange(nr) + .5) / nr, (np.arange(nr) * .618034) % 1; rr = np.sqrt(u); loc = np.c_[rr * np.cos(2 * np.pi * v), rr * np.sin(2 * np.pi * v), np.sqrt(1 - u)]
    h = np.where(np.abs(Nn[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]]); tx = np.cross(h, Nn); tx /= np.linalg.norm(tx, axis=1)[:, None] + 1e-9; ty = np.cross(Nn, tx); D = tx[:, None] * loc[None, :, :1] + ty[:, None] * loc[None, :, 1:2] + Nn[:, None] * loc[None, :, 2:]
    D = D.reshape(-1, 3).astype(np.float32); A = []
    for Q in (P, PP):    # at the vertex and pulled into its faces (corners buried in joints must not blacken a whole beam)
        O = np.repeat((Q + Nn * .015 + fn * .012)[:, None], nr, 1).reshape(-1, 3).astype(np.float32); r = sc.run(O, D, output=1); pid = np.asarray(r['primID']); tf = np.asarray(r['tfar']); hit = pid >= 0
        back = np.zeros(len(pid), bool); back[hit] = (fnT[pid[hit]] * D[hit]).sum(1) > 0
        occ = np.where(hit & ~back, np.clip(1 - tf / dist, 0, 1) ** .8, 0) * .75 + np.where(hit & ~back, np.clip(1 - tf / (dist * .22), 0, 1), 0) * .25
        A.append((1 - occ.reshape(n, nr).mean(1), back.reshape(n, nr).mean(1)))
    (a0, b0), (a1, b1) = A; a1 = np.where(b1 > .4, .55, a1); a = np.where(b0 > .3, a1 * .95, a0 * .35 + a1 * .65); a = np.clip(a, 0, 1) ** 1.35
    return (floor + (1 - floor) * a)[inv]


def finalize(m, extra=None, root=None):
    """-> dict(name, prims=[(mat, pos, nrm, uv, col, idx)], tris, children)"""
    kids = [_bpymesh(c) for c in m.children]; d = _bpymesh(m) if m.parts else None; ds = ([d] if d else []) + kids; tris = np.concatenate([q['pos'][q['tri']] for q in ds])
    for mm, q in zip(([m] if d else []) + m.children, ds): _cull(mm, q, tris)
    def fin(mm, q):
        if not mm.cloth_raw:
            ao = _ao(mm, q, tris); P = q['pos'].astype(float); w = 1 + mm.var * vnoise(P, 1.9, 1) * .8 + mm.var * .5 * vnoise(P, .6, 2); c = q['tint'] * (ao * w)[:, None] * (1 + mm.var * .9 * vnoise(P, 3.4, 9)[:, None] * np.array([.5, .15, -.55]))
            if mm.grime:
                H, st = mm.grime; k = np.clip(1 - (P[:, 2] + .25 * H * vnoise(P, 1.1, 4)) / H, 0, 1) ** 1.3 * st; c = c * (1 - k[:, None] * (1 - np.array([.52, .52, .34])))
        else: c = q['tint']
        prims = []; c = np.clip(c, 0, 1); P = q['pos'] - mm.pivot; X = np.c_[P[:, 0], P[:, 2], -P[:, 1]]; Nn = np.c_[q['nrm'][:, 0], q['nrm'][:, 2], -q['nrm'][:, 1]]
        for i, mt in enumerate(q['mats']):
            t = q['tri'][q['tmat'] == i]
            if not len(t): continue
            ix = t.ravel(); C = np.round(c[ix] * 255).astype(np.uint8); C = np.c_[C, np.full(len(C), 255, np.uint8)]
            key = np.c_[np.round(X[ix] * 4000), np.round(Nn[ix] * 40), np.round(q['uv'][ix] * 4096), C[:, :3] // 3].astype(np.int64); _, fi, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            ordr = np.argsort(fi); rk = np.empty_like(ordr); rk[ordr] = np.arange(len(ordr)); fi = fi[ordr]; inv = rk[inv.ravel()]
            uv = q['uv'][ix][fi]; prims.append((mt, X[ix][fi], Nn[ix][fi], uv, C[fi], inv.reshape(-1, 3)))
        pv = mm.pivot; return dict(name=mm.name, prims=prims, tris=sum(len(p[5]) for p in prims), t=[pv[0], pv[2], -pv[1]], children=[])
    r = fin(m, d) if d else dict(name=m.name, prims=[], tris=0, t=[0, 0, 0], children=[])
    r['children'] = [fin(c, q) for c, q in zip(m.children, kids)]; r['total'] = r['tris'] + sum(c['tris'] for c in r['children']); return r


Model.cloth_raw = False
