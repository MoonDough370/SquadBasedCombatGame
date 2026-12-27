"""Architectural pieces shared by the castle, village and ruins.  Facade pieces are modelled in a local frame:
x = right, z = up, -y = out of the wall, wall surface at y = 0.  Use `with face(m, pos, theta)` (theta = outward heading, -90 = front)."""
from contextlib import contextmanager
from kit import *
ST = lambda g, a=.86, b=1.1: tuple(g.uniform(a, b) * np.array([1, .99, .97]))


@contextmanager
def face(m, pos=(0, 0, 0), theta=-90):
    m.push(rotz(math.radians(theta + 90)), pos)
    try: yield m
    finally: m.pop()


def archcurve(w, spring, n=8, pointed=0.):
    """Points (x, z) left spring -> right spring. pointed 0 = round, >0 = gothic."""
    r = w / 2
    if not pointed: a = np.linspace(math.pi, 0, n + 1); return np.c_[np.cos(a) * r, spring + np.sin(a) * r]
    R = r * (1 + pointed); cx = R - r; a1 = math.acos(cx / R); k = n // 2; a = np.linspace(0, a1, k + 1); L = np.c_[cx - np.cos(a) * R, spring + np.sin(a) * R]; return np.r_[L, (L * [-1, 1])[::-1][1:]]


def voussoirs(m, w, spring, n, th, dep, y0=-.1, pointed=0., key=True, L=0, mat='stone', tint=1.):
    """Arch ring of separate wedge stones, front at y0."""
    c = archcurve(w, spring, n, pointed); o = archcurve(w + 2 * th, spring, n, pointed)
    for i in range(n):
        g = m.g; e = g.uniform(0, .035); q = [c[i], o[i], o[i + 1], c[i + 1]]
        if key and n % 2 and i == n // 2: q[1] = q[1] + [-.03, .12]; q[2] = q[2] + [.03, .12]; e += .05
        ctr = np.mean(q, 0); q = [ctr + (p - ctr) * .975 for p in q]; m.prism(q[::-1], (0, y0 - e, 0), (1, 0, 0), (0, 0, 1), dep + e, mat, caps='f', uv='block' if mat == 'stone' else 'world', tint=np.array(ST(g)) * tint)


def jambs(m, w, h, th, dep, y0=-.1, n=4, tint=1.):
    for sx in (-1, 1):
        z = 0
        for i in range(n):
            hh = h / n; ww = th * (1.35 if i % 2 else 1.0); m.chipbox((sx * (w / 2 + ww / 2), y0 + dep / 2, z + hh / 2), (ww, dep, hh * .975), chips=1, amt=.08, tint=np.array(ST(m.g)) * tint); z += hh


def vboards(m, x0, x1, top, y, n, bot=0., th=0., tint=1., back=False, strip='board'):
    """Vertical boards whose tops follow top(x)."""
    xs = np.linspace(x0, x1, n + 1)
    for i in range(n):
        a, b = xs[i] + .008, xs[i + 1] - .008; za, zb = top(a), top(b); v0, v1 = m.strip(strip); u = m.g.random(); yy = y + m.g.uniform(-.012, .012); t = tint * m.g.uniform(.75, 1.1)
        if max(za, zb) - bot < .05: continue
        for s, sg in ((yy - th / 2, 1), (yy + th / 2, -1)):
            if sg < 0 and not back: continue
            V = [(a, s, bot), (b, s, bot), (b, s, zb), (a, s, za)]; U = np.array([[u + bot / 4, v0], [u + bot / 4, v1], [u + zb / 4, v1], [u + za / 4, v0]]); m.add(V, [(0, 1, 2, 3) if sg > 0 else (3, 2, 1, 0)], [U if sg > 0 else U[::-1]], 'trim', tint=(t, t, t))
        if th:
            c0, c1 = v0, v0 + (v1 - v0) * .3
            for x, sg, zt in ((a, -1, za), (b, 1, zb)):
                V = [(x, yy - th / 2, bot), (x, yy + th / 2, bot), (x, yy + th / 2, zt), (x, yy - th / 2, zt)]; U = np.array([[u, c0], [u, c1], [u + zt / 4, c1], [u + zt / 4, c0]]); m.add(V, [(0, 1, 2, 3) if sg > 0 else (3, 2, 1, 0)], [U if sg > 0 else U[::-1]], 'trim', tint=(t * .8,) * 3)
            m.add([(a, yy - th / 2, za), (b, yy - th / 2, zb), (b, yy + th / 2, zb), (a, yy + th / 2, za)], [(0, 1, 2, 3)], [np.array([[u, c0], [u + .05, c0], [u + .05, c1], [u, c1]])], 'trim', tint=(t,) * 3)


def door(m, w=1.2, h=2.2, L=0, stone=True, pointed=0., th=.26, n=7):
    sp = h - w / 2 * (1 if not pointed else math.sqrt(1 + 2 * pointed)); c = archcurve(w, sp, 8 if not pointed else 8, pointed); top = lambda x: float(np.interp(x, c[:, 0], c[:, 1]))
    vboards(m, -w / 2, w / 2, top, -.03, 5 if not L else 2, tint=.85)
    if not L:
        for z in (h * .22, h * .62): m.beam((-w / 2, -.05, z), (w * .42, -.05, z), .02, .09, 'band', caps='', sides='tbk', jit=0)
        m.tube([(w * .3 + .07 * math.cos(a), -.08, h * .42 + .07 * math.sin(a)) for a in np.linspace(0, 6.28, 7)], .014, 4, 'plate', caps='')
    if stone: jambs(m, w, sp, th, .34, -.16, 3 if not L else 1); voussoirs(m, w, sp, n if not L else 4, th, .34, -.16, pointed, L=L)


def window(m, w=.8, h=1.5, L=0, pointed=.6, th=.17, sill=True, cell='window', n=6, frame=True, fine=True, gy=-.075):
    sp = h - w / 2 * (1 if not pointed else math.sqrt(1 + 2 * pointed)); c = archcurve(w, sp, n if not L else 4, pointed); P = np.r_[[[-w / 2, 0], [w / 2, 0]], c[::-1]]; u0, v0, u1, v1 = m.cellrect(cell)
    P = P[[0, 1] + list(range(3, len(P) - 1))] if np.allclose(P[1], P[2]) else P; asp = min(1., 2 * w / h)
    U = np.c_[u0 + (P[:, 0] / w + .5) * (u1 - u0), v1 - (P[:, 1] / h) * (v1 - v0)]; m.add(np.c_[P[:, 0], 0 * P[:, 0] + gy, P[:, 1]], [tuple(range(len(P)))], [U], 'trim')
    if frame:
        jambs(m, w, sp, th, .22, -.12, 2 if not L and fine else 1); voussoirs(m, w, sp, n if not L else 4, th, .22, -.12, pointed, key=False)
        if sill: m.chipbox((0, -.1, -.09), (w + 2.6 * th, .3, .18), chips=1)


def slit(m, z=0, h=1.3, L=0, cross=True):
    """Arrow loop with dressed surround."""
    m.box((0, 0, z), (.13, .10, h), 'trim', uv='world', tint=(.02, .02, .02))
    if cross: m.box((0, 0, z + .12), (.5, .099, .12), 'trim', uv='world', tint=(.02, .02, .02))
    if L: return
    for sx in (-1, 1):
        m.chipbox((sx * .235, -.05, z - h * .28), (.34, .13, h * .42), chips=1, amt=.1, tint=ST(m.g)); m.chipbox((sx * .22, -.05, z + h * .36), (.30, .13, h * .27), chips=1, amt=.1, tint=ST(m.g))
    m.chipbox((0, -.06, z + h / 2 + .11), (.8, .17, .22), chips=1)


def crenel(m, length, L=0, merlon=1.4, gap=1.0, th=.7, base=1.0, mer=1.0, proj=.2, corb=.6, drop=.75, inner=0., cap=True, chip=True, n=None, skipm=(), ends=True, cz=.22):
    """Parapet along local x (0..length), wall face at y=0, walkway level z=0. Projects `proj`, sits on corbels."""
    n = n or max(1, round(length / (merlon + gap))); per = length / n; mw = per * merlon / (merlon + gap); y0, y1 = -proj, th - proj; g = m.g
    # parapet base wall (front grid so AO/grime has vertices)
    for y, sg in ((y0, 1), (y1, -1)):
        nu = max(1, round(length / (1.2 if not L else 4))); X = np.linspace(0, length, nu + 1); P = np.array([[[x, y, z] for x in X] for z in ((-.35 if sg > 0 else 0.), base)]); off = m.toff('stone'); UV = np.stack([P[..., 0] * sg / 4 + off[0], -P[..., 2] / 4 + off[1]], -1)
        m.grid(P, 'stone', UV, flip=sg < 0)
    m.box((length / 2, (y0 + y1) / 2, base), (length, th, .02), uv='world', skip='bfkrl' if not ends else 'bfk')
    if ends: m.box((length / 2, (y0 + y1) / 2, base / 2 - .17), (length, th, base + .34), uv='world', skip='tbfk')
    if proj:
        if L or not corb: m.polys([(0, y0, -.35), (length, y0, -.35), (length, 0, -drop), (0, 0, -drop)], [(3, 2, 1, 0)], 'stone', tint=(.75, .75, .75))
        else:
            m.polys([(0, y0, -.35), (length, y0, -.35), (length, 0, -.35), (0, 0, -.35)], [(3, 2, 1, 0)], 'stone', tint=(.6, .6, .6)); k = max(1, round(length / corb))
            for i in range(k):
                x = (i + .5) * length / k; w = .27; Q = [(0, -.35), (0, -drop - .12), (-proj * .45, -drop + .08), (-proj * .55, -.5), (-proj - .02, -.46), (-proj - .02, -.35)]
                V = [(x + s * w / 2, a, b) for s in (-1, 1) for a, b in Q]; q = len(Q); F = [tuple(range(q)), tuple(range(q, 2 * q))[::-1]] + [(j, j + 1, j + 1 + q, j + q)[::-1] for j in range(1, q - 1)]; m.polys(V, F, 'stone', 'block', tint=ST(g, .8, 1.05))
    for i in range(n):
        if i in skipm: continue
        x = (i + .5) * per; hh = mer - (cz if cap else 0)
        if L: m.box((x, (y0 + y1) / 2, base + mer / 2), (mw, th, mer), skip='b', uv='world', off=m.toff('stone'), tint=ST(g)); continue
        m.chipbox((x, (y0 + y1) / 2, base + hh / 2), (mw, th, hh), uv='world', off=m.toff('stone'), chips=2 if chip else 0, amt=.14, tint=ST(g), skipb=True)
        if cap:
            a, b, c = mw / 2 + .06, th / 2 + .07, base + hh; y = (y0 + y1) / 2; V = [(x - a, y - b, c), (x + a, y - b, c), (x + a, y + b, c), (x - a, y + b, c), (x - a, y - b, c + cz * .45), (x + a, y - b, c + cz * .45), (x + a, y + b, c + cz * .45), (x - a, y + b, c + cz * .45), (x - a * .8, y, c + cz), (x + a * .8, y, c + cz)]
            V = np.array(V) + g.uniform(-.015, .015, (10, 3)); m.polys(V, [(3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 9, 8), (6, 7, 8, 9), (5, 6, 9), (7, 4, 8)], 'stone', 'block', tint=np.array(ST(g)) * 1.06)


def wallgrid(m, x0, x1, prof, nu, mat='stone', back=False, disp=.05, fade=True, nmid=1, tint=(1, 1, 1), seed=0, off=(0, 0)):
    """Vertical-ish wall face spanning x, following profile [(y, z)]; -y outwards (or +y if back). Displaced, fades to exact at the ends."""
    X = np.linspace(x0, x1, nu + 1); pr = [prof[0]]
    for a, b in zip(prof[:-1], prof[1:]): pr += [tuple(np.array(a) + (np.array(b) - a) * (k + 1) / nmid) for k in range(nmid)]
    P = np.array([[[x, y, z] for x in X] for y, z in pr], float); d = vnoise(P, 1.7, seed) * disp; sg = 1 if back else -1; sc = SCALE[mat]
    if fade: e = np.clip(np.minimum(X - x0, x1 - X) / .8, 0, 1); d = d * e[None]
    P[..., 1] += d * sg; UV = np.stack([-sg * P[..., 0] / sc + off[0], -P[..., 2] / sc + off[1]], -1); m.grid(P, mat, UV, flip=back, angle=40, tint=tint)


def popstones(m, n, x0, x1, z0, z1, avoid=(), y=0., mat='stone', dep=(.05, .11)):
    """Individual ashlars standing proud of the wall face (local frame)."""
    g = m.g
    for i in range(n):
        for _ in range(12):
            w, x, z = g.uniform(.5, 1.1), g.uniform(x0 + .6, x1 - .6), g.integers(round(z0 / .4), round(z1 / .4)) * .4 + .2
            if all(not (a - w / 2 - .1 < x < b + w / 2 + .1 and c - .2 < z < d + .2) for a, b, c, d in avoid): break
        else: continue
        d = g.uniform(*dep); m.chipbox((x, y(z) if callable(y) else y, z), (w, d * 2, .385), chips=2, amt=.2, tint=ST(g, .85, 1.18))


def band(m, x0, x1, z, h=.22, proj=.12, y=0., L=0, mat='stone', tint=1.05, seg=1.5):
    """String course."""
    V = [(x, a, b) for x in (x0, x1) for a, b in ((y, z - h / 2), (y - proj * .6, z - h / 2), (y - proj, z - h * .1), (y - proj, z + h * .25), (y, z + h / 2 + .06))]; n = max(1, round((x1 - x0) / (seg if not L else 6))); g = m.g
    for i in range(n):
        a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n; e = 0 if L else .008; Q = np.array(V); Q[:5, 0], Q[5:, 0] = a + e, b - e; j = g.uniform(-.012, .012) if not L else 0; Q[1:4, 1] += j; Q[6:9, 1] += j
        m.polys(Q, [(0, 1, 6, 5)[::-1], (1, 2, 7, 6)[::-1], (2, 3, 8, 7)[::-1], (3, 4, 9, 8)[::-1]], mat, 'block' if mat == 'stone' else 'world', tint=np.array(ST(g, .92, 1.1)) * tint)
