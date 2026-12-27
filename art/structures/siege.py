"""Siege equipment. Front (business end) = -Y here = +Z in the GLB."""
import sys
from arch import *
from glb import build


def wheel(m, c, r, w=.22, L=0, axis=0, solid=True, spokes=8):
    """Cart / siege wheel in the YZ plane (axis x)."""
    c = np.asarray(c, float); n = 14 if not L else 8
    if solid:
        a = np.arange(n) / n * 2 * math.pi; ring = [[(c[0] + s * w / 2, c[1] + math.cos(t) * r, c[2] + math.sin(t) * r) for t in a] for s in (-1, 1)]; u0, v0, u1, v1 = m.cellrect('barreltop'); k = .5 + .5 * .82
        uv = np.c_[(u0 + u1) / 2 + np.cos(a) * (u1 - u0) / 2 * .86, (v0 + v1) / 2 - np.sin(a) * (v1 - v0) / 2 * .86]; m.add(ring[0] + ring[1], [tuple(range(n))[::-1], tuple(range(n, 2 * n))], [uv[::-1], uv], 'trim')
        m.tube([c - [w / 2, 0, 0], c + [w / 2, 0, 0]], r, n, 'band', caps='', usc=0) if False else None
        P = np.array([[ [c[0] + s * w / 2, c[1] + math.cos(t) * r, c[2] + math.sin(t) * r] for t in np.linspace(0, 2 * math.pi, n + 1)] for s in (-1, 1)]); m.grid(P, 'trim', uvs(m, 'band', P), angle=60)
    else:
        for s, rr in ((1, r), (-1, r - .1)):
            P = np.array([[[c[0] + q * w / 2, c[1] + math.cos(t) * rr, c[2] + math.sin(t) * rr] for t in np.linspace(0, 2 * math.pi, n + 1)] for q in (-1, 1)]); m.grid(P, 'trim', uvs(m, 'band' if s > 0 else 'board0', P), flip=s < 0, angle=60)
        for q in (-1, 1):
            P = np.array([[[c[0] + q * w / 2, c[1] + math.cos(t) * rr, c[2] + math.sin(t) * rr] for t in np.linspace(0, 2 * math.pi, n + 1)] for rr in (r - .1, r)]); m.grid(P, 'trim', uvs(m, 'board1', P), flip=q > 0)
        for i in range(spokes if not L else 4): t = i / (spokes if not L else 4) * 2 * math.pi; d = V3(0, math.cos(t), math.sin(t)); m.beam(c + d * .08, c + d * (r - .08), .05, .07, 'board', up=(1, 0, 0), caps='')
    m.tube([c - [w * .95, 0, 0], c + [w * .95, 0, 0]], r * .17, 7 if not L else 5, 'board2', end='boss')


def uvs(m, st, P):
    from kit import _stripuv
    return _stripuv(m, st, P)


def hides(m, P, th=0., strip='hide', scale=1., tint=(1, 1, 1), hem=True):
    """Drape a grid P (nv, nu, 3) with patched hides; V across the strip."""
    P = np.array(P); q = m.g.uniform(-.09, .09, P.shape[:2]); ed = np.ones(P.shape[:2]); ed[1:-1, 1:-1] = 0; cx = P.mean((0, 1)); P = P + (P - cx) * (q * ed)[..., None]
    v0, v1 = m.strip(strip, 6); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[0], axis=0), axis=1))] / 3 * scale; e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, 0], axis=0), axis=1))]; e = e / max(e[-1], 1.25 / scale)
    UV = np.stack(np.broadcast_arrays(d[None] + m.g.random(), (v1 + (v0 - v1) * e)[:, None]), -1); m.grid(P, 'fabric', UV, two=True, tint=tint, angle=60)


def drape(a, b, c, d, nu, nv, sag=.1, seed=0, amp=.05):
    """Bilinear a-b (bottom) d-c (top) with sag between supports + ripples."""
    a, b, c, d = [np.asarray(q, float) for q in (a, b, c, d)]; n = unit(np.cross(b - a, d - a)); P = np.zeros((nv + 1, nu + 1, 3))
    for j in range(nv + 1):
        for i in range(nu + 1): u, v = i / nu, j / nv; p = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v; P[j, i] = p - n * sag * math.sin(math.pi * v) * (.6 + .4 * math.sin(math.pi * u)) + n * amp * vnoise(p, .7, seed)
    return P


def rope(m, pts, r=.025, L=0, **k): m.tube(pts, r, 5 if not L else 3, 'rope', caps='', wrap=1, **k)


def lash(m, c, axis, r, L, w=.16):
    """Rope lashing around a joint."""
    if L: return
    a = unit(axis); m.tube([np.asarray(c) - a * w / 2, c, np.asarray(c) + a * w / 2], [r, r * 1.12, r], 6, 'rope', caps='', wrap=3)


def ram(name, L):
    m = Model(name, 21, grime=(.9, .5), ao=(1.8, .28)); X, Y = 1.45, 3.0; g = m.g
    for sx in (-1, 1):
        m.beam((sx * X, -Y - .3, .75), (sx * X, Y + .3, .75), .3, .3, 'beamA')
        for y in (-2.1, 0, 2.1): wheel(m, (sx * (X + .35), y, .62), .62, .24, L)
        for y in (-Y + .2, 0, Y - .2): m.beam((sx * X, y, .85), (sx * .10, y, 3.55), .24, .24, 'beamB', up=(0, 1, 0)); lash(m, (sx * X * .86, y, 1.25), (sx * -.47, 0, 1), .2, L)
        if not L:
            m.beam((sx * X, -Y + .2, 1.0), (sx * .82, 0, 2.2), .14, .14, 'board'); m.beam((sx * X, Y - .2, 1.0), (sx * .82, 0, 2.2), .14, .14, 'board')
            for z, xx in ((1.55, 1.12), (2.55, .60)): m.beam((sx * (xx + .1), -Y, z), (sx * (xx + .1), Y, z), .12, .16, 'board')
        # planked roof slope with hides nailed over it
        a, b = V3(sx * 2.05, 0, 1.35), V3(sx * .02, 0, 3.88); al = b - a
        if not L: 
            o = a + [0, -Y - .45, 0] if sx > 0 else a + [0, Y + .45, 0]; m.boards(o, al, (0, (2 * Y + .9) * (1 if sx > 0 else -1), 0), .06, .34, jit=.1, sides='tbfk', caps='ab')
        else: s_ = -1 if sx > 0 else 1; m.panel(a + [0, s_ * (Y + .45), 0], al, (0, -s_ * (2 * Y + .9), 0)); m.panel(a + [0, -s_ * (Y + .45), 0], al, (0, s_ * (2 * Y + .9), 0))
        nr = unit(np.cross(al, (0, -sx, 0))); 
        for k, (y0, y1, t0, t1) in enumerate(((-3.3, -.6, .12, .98), (-.9, 1.7, .02, .92), (1.4, 3.35, .25, 1.0))):
            p = lambda y, t: a + al * t + nr * (.075 + .02 * k) + V3(0, y, 0); q = (p(y0, t0), p(y1, t0 + .05), p(y1, t1), p(y0, t1 - .03)) if sx > 0 else (p(y1, t0), p(y0, t0 + .05), p(y0, t1), p(y1, t1 - .03)); hides(m, drape(*q, 5 if not L else 2, 4 if not L else 1, -.02, k + 3, .035), tint=ST(g, .8, 1.1))
    m.beam((0, -Y - .55, 3.86), (0, Y + .55, 3.86), .26, .22, 'beamA')
    for y in (-Y + .2, 0, Y - .2): m.beam((-X - .2, y, .78), (X + .2, y, .78), .22, .24, 'beamB'); m.beam((-.62, y, 3.0), (.62, y, 3.0), .16, .2, 'beamB')
    for y in (-2.1, 0, 2.1): m.tube([(-X - .5, y, .62), (X + .5, y, .62)], .09, 6, 'log', end='boss')
    if not L:
        for sx in (-1, 1): m.tube([(sx * .1, -Y - .5, 3.95), (sx * .35, -Y - .95, 4.3), (sx * .2, -Y - 1.1, 4.75)], [.09, .07, 0], 6, 'bone', caps='')
    r = m.child('ram_log', (0, 0, 3.0)); zc = 1.75; r.tube([(0, 2.9, zc), (0, 1, zc), (0, -2.9, zc)], [.24, .27, .29], 9 if not L else 6, 'bark', caps='a'); r.tube([(0, -2.75, zc), (0, -3.25, zc)], [.335, .345], 9 if not L else 6, 'plate', caps='a', end='plate')
    for y in (-2.0, -.6, 1.9) if not L else (): r.tube([(0, y - .09, zc), (0, y + .09, zc)], .30, 9, 'band', caps='')
    if not L:   # iron ram's head: forehead wedge + curled horns
        def f(P):
            x, y, z = P[..., 0], P[..., 1], P[..., 2]; d1 = np.sqrt((x / .27) ** 2 + ((y + .1) / .42) ** 2 + (z / .30) ** 2) - 1; d2 = np.sqrt((x / .17) ** 2 + ((y + .52) / .30) ** 2 + ((z + .10) / .17) ** 2) - 1; d = np.minimum(d1 * .3, d2 * .2); br = np.sqrt(((np.abs(x) - .14) / .1) ** 2 + ((y + .38) / .12) ** 2 + ((z - .12) / .07) ** 2) - 1; return np.minimum(d, br * .08)
        r.sdf(f, (-.4, -1, -.45), (.4, .5, .45), .045, 170, strip='plate', t=(0, -3.4, zc), tint=(1.15, 1.12, 1.1))
        for sx in (-1, 1): a = np.linspace(-.6, 4.4, 10); r.tube(np.c_[sx * (.20 + .05 * np.arange(10) * .7), -3.42 + .30 * -np.sin(a) * np.linspace(.9, .75, 10) + .12, zc + .10 + .30 * np.cos(a) * np.linspace(.9, .75, 10)], np.linspace(.105, .015, 10), 6, 'bone', caps='', usc=2)
    else: r.tube([(0, -3.25, zc), (0, -3.9, zc)], [.33, .12], 6, 'plate', end='plate')
    for y in (-2.0, 1.9):
        for sx in (-1, 1): rope(r, [(sx * .30, y, zc - .02), (sx * .45, y, 3.0)], .03, L)
        if not L: rope(r, [(math.cos(a) * .31, y + .13, zc + math.sin(a) * .31) for a in np.linspace(math.pi, 2 * math.pi, 7)], .03)
    return m


def ladder(name, L):
    m = Model(name, 22, grime=(.8, .4)); W = .36
    for sx in (-1, 1):
        n = 5 if not L else 3; z = np.linspace(0, 10.2, n); m.tube(np.c_[sx * (W + .05 - .07 * z / 10) + m.g.uniform(-.012, .012, n), m.g.uniform(-.012, .012, n), z], np.linspace(.062, .05, n), 6 if not L else 4, 'log')
        m.tube([(sx * (W - .03), .02, 9.75), (sx * (W - .03), .02, 10.3), (sx * (W - .03), -.18, 10.45), (sx * (W - .03), -.45, 10.35), (sx * (W - .03), -.50, 10.0)] if not L else [(sx * (W - .03), 0, 10.2), (sx * (W - .03), -.45, 10.3), (sx * (W - .03), -.5, 10.)], [.032, .034, .034, .03, 0] if not L else [.03, .03, 0], 5 if not L else 3, 'plate', caps='')
    k = 27
    for i in range(k):
        z = .35 + i * 9.3 / (k - 1); w = W + .13 - .07 * z / 10; m.tube([(-w, -.01, z + m.g.uniform(-.02, .02)), (w, -.01, z + m.g.uniform(-.02, .02))], .032, 5 if not L else 3, 'board', caps='ab' if not L else '')
        if not L and i % 4 == 0:
            for sx in (-1, 1): m.tube([(sx * (w - .1), 0, z - .06), (sx * (w - .1), 0, z + .06)], .078, 6, 'rope', caps='', wrap=2)
    return m


def siege_tower(name, L):
    m = Model(name, 23, grime=(1.4, .5), ao=(2.4, .28)); g = m.g; X0, Y0, X1, Y1 = 2.1, 2.3, 1.75, 1.9; Hw = 8.3; T = 10.3
    leg = lambda sx, sy, z: V3(sx * (X0 + (X1 - X0) * z / T), sy * (Y0 + (Y1 - Y0) * z / T), z)
    for sx in (-1, 1):
        for sy in (-1, 1): m.beam(leg(sx, sy, .5), leg(sx, sy, T if sy > 0 else Hw + 1.6), .3, .3, 'beamA', up=(0, 1, 0))
        m.beam((sx * (X0 + .05), -Y0 - .7, .85), (sx * (X0 + .05), Y0 + .7, .85), .34, .36, 'beamA')
        for y in (-1.75, 1.75): wheel(m, (sx * (X0 + .48), y, .85), .85, .3, L)
    for y in (-1.75, 1.75): m.tube([(-X0 - .72, y, .85), (X0 + .72, y, .85)], .11, 6, 'log', end='boss')
    for z in (.95, 3.4, 5.85, Hw - .15):
        for sy in (-1, 1): m.beam(leg(-1.08, sy, z), leg(1.08, sy, z), .22, .26, 'beamB')
        for sx in (-1, 1): m.beam(leg(sx, -1.08, z), leg(sx, 1.08, z), .22, .26, 'beamB')
        a, b = leg(-1, -1, z), leg(1, 1, z)
        if z > 1: m.panel((a[0], a[1], z + .14), (b[0] - a[0], 0, 0), (0, b[1] - a[1], 0)); m.panel((a[0], b[1], z + .08), (b[0] - a[0], 0, 0), (0, a[1] - b[1], 0), tint=(.5, .5, .5))
    # planked sides, front and hides
    for sx in (-1, 1):
        for z0, z1 in ((1.15, 3.35), (3.55, 5.8), (6.0, 8.1)):
            p, q = leg(sx, sx * -1, z0) + [sx * .13, 0, 0], leg(sx, sx * -1, z1) + [sx * .13, 0, 0]; al = leg(sx, sx, z0) - leg(sx, -sx, z0)
            if not L: m.boards(p, al, q - p, .06, .36, jit=.12, sides='tbk' if False else 'tbfk', skip=(int(g.integers(9)),))
            else: m.panel(p, al, q - p); m.panel(p + al, -al, q - p)
            if not L: m.beam(leg(sx, -1, z0) + [sx * .2, 0, 0], leg(sx, 1, z1) + [sx * .2, 0, 0], .12, .2, 'beamB', up=(sx, 0, 0))
        P = drape(*[leg(sx, s_, z) + V3(sx * .28, 0, 0) for s_, z in (((-sx * .95), 4.3), ((sx * .55), 4.0), ((sx * .62), 7.5), ((-sx * .9), 7.7))], 5 if not L else 2, 5 if not L else 2, -.05, 5, .06); hides(m, P, tint=(.95, .92, .9))
    a, b = leg(-1, -1, 1.1), leg(1, -1, 1.1); c, d = leg(1, -1, 8.05), leg(-1, -1, 8.05); of = V3(0, -.16, 0)
    if not L: m.boards(d + of, a - d, b - a, .06, .38, jit=.12, caps='ab', sides='tbfk')
    else: m.panel(d + of, a - d, b - a)
    for k, (u0, u1, z0, z1) in enumerate(((-.92, -.02, 1.7, 4.3), (.12, .95, 2.9, 5.6), (-.75, .1, 4.9, 7.5))): hides(m, drape(leg(u0, -1, z0) + of * 1.7, leg(u1, -1, z0 - .1) + of * 1.7, leg(u1, -1, z1) + of * 1.7, leg(u0, -1, z1 - .1) + of * 1.7, 4 if not L else 2, 4 if not L else 1, -.05, 11 + k, .06), tint=ST(g, .8, 1.1))
    # fighting platform walls
    for sx in (-1, 1):
        n = 9 if not L else 3
        for i in range(n):
            y0, y1 = -Y1 + 2 * Y1 * i / n, -Y1 + 2 * Y1 * (i + 1) / n; h = 1.35 + (.55 if i % 2 == 0 else 0) + g.uniform(-.05, .05) if not L else 1.6; m.beam((sx * 1.93, (y0 + y1) / 2, Hw), (sx * 1.9, (y0 + y1) / 2, Hw + h), (y1 - y0) * .95, .08, 'board', up=(1, 0, 0), caps='b')
    m.beam((-1.95, 1.95, Hw + 1.1), (1.95, 1.95, Hw + 1.1), .12, .16, 'board'); 
    # bridge (its own node, hinged at the front lip; modelled lowered)
    b_ = m.child('tower_bridge', (0, -2.05, Hw)); 
    if not L: b_.boards((-1.35, -2.05, Hw), (0, -3.0, 0), (2.7, 0, 0), .09, .34, jit=.06, sides='tbfk')
    else: b_.panel((-1.35, -2.05, Hw), (0, -3, 0), (2.7, 0, 0)); b_.panel((1.35, -2.05, Hw - .08), (0, -3, 0), (-2.7, 0, 0))
    for y in (-2.4, -3.5, -4.7): b_.beam((-1.45, y, Hw - .12), (1.45, y, Hw - .12), .14, .14, 'beamB')
    for x in (-1.05, -.35, .35, 1.05): b_.tube([(x, -5.0, Hw - .04), (x, -5.2, Hw - .05), (x, -5.42, Hw - .22)], [.05, .04, 0], 5, 'plate', caps='')
    for sx in (-1, 1): rope(b_, [(sx * 1.4, -4.7, Hw), (sx * 1.7, -2.05, Hw + 1.55)], .035, L)
    # ladder at the back
    for sx in (-1, 1): m.beam((sx * .35, 2.75, 0), (sx * .35, 2.12, Hw + .9), .09, .1, 'board')
    for i in range(22 if not L else 8): z = .4 + i * (8.2 / (22 if not L else 8)); m.tube([(-.42, 2.75 - .63 * z / 9.2, z), (.42, 2.75 - .63 * z / 9.2, z)], .032, 4, 'board', caps='')
    if not L:
        for sx in (-1, 1): m.beam(leg(sx, 1, 1.1), leg(-sx, 1, 5.7), .14, .18, 'beamB', up=(0, 1, 0)); m.tube([(sx * 1.62, -2.0, Hw + 1.5), (sx * 1.75, -2.35, Hw + 1.85), (sx * 1.7, -2.4, Hw + 2.35)], [.08, .06, 0], 6, 'bone', caps='')
        for sx in (-1, 1): m.tube([(sx * 1.8, 1.9, T - .1), (sx * 1.8, 1.9, T + 1.6)], .04, 5, 'log', caps=''); P = np.array([[[sx * 1.8 + .02 + .24 * i * -sx, 1.9 + .07 * math.sin(i * 1.7), T + 1.55 - .75 * j * (1 - i / 5.2) - .04 * i] for i in range(5)] for j in (1, 0)]); m.grid(P, 'trim', uvs(m, 'leather', P), two=True, tint=(1, .16, .1))
    return m


def trebuchet(name, L):
    m = Model(name, 24, grime=(1.0, .5), ao=(2.2, .28)); g = m.g; AX = 4.6
    for sx in (-1, 1):
        m.beam((sx * 1.3, -4.0, .28), (sx * 1.3, 4.2, .28), .36, .36, 'beamA'); f = lambda y, z: V3(sx * (1.3 - .35 * z / AX), y, z)
        m.beam(f(-2.6, .4), f(-.05, AX + .15), .30, .30, 'beamA', up=(1, 0, 0)); m.beam(f(2.6, .4), f(.05, AX + .15), .30, .30, 'beamA', up=(1, 0, 0)); m.beam(f(0, .4), f(0, AX - .1), .24, .24, 'beamB', up=(1, 0, 0)); m.beam(f(-1.55, 1.95), f(1.55, 1.95), .16, .22, 'beamB')
        m.beam((sx * 2.6, 0, .28), f(0, 3.1), .2, .2, 'beamB', up=(0, 1, 0)); m.box((sx * .95, 0, AX + .12), (.34, .62, .5), 'trim', uv='world', tint=(.6, .5, .42)) if L else m.beam((sx * .95, -.33, AX + .14), (sx * .95, .33, AX + .14), .36, .46, 'plate', end='plate')
        if not L:
            for y in (-2.6, 2.6): lash(m, f(y * .92, .66), f(y * .1, AX) - f(y, .4), .25, L)
            m.cell((sx * 1.15, 0, AX + .14), (0, sx, 0), (0, 0, 1), .4, .4, 'boss')
    for y in (-3.7, -2.6, 0, 2.6, 3.9): m.beam((-1.75 if y else -2.8, y, .28), (1.75 if y else 2.8, y, .28), .28, .3, 'beamB')
    m.tube([(-1.35, 0, AX), (1.35, 0, AX)], .13, 7, 'plate', end='boss')
    m.panel((-1.1, 1.0, .47), (0, 3.0, 0), (2.2, 0, 0)) if L else m.boards((-1.0, .3, .47), (0, 3.6, 0), (2.0, 0, 0), .06, .3, sides='bfk', jit=.08)
    if not L:   # windlass
        m.tube([(-1.5, 3.2, .95), (1.5, 3.2, .95)], .15, 8, 'log', end='endround')
        for sx in (-1, 1):
            m.beam((sx * 1.3, 3.2, .4), (sx * 1.3, 3.2, 1.2), .2, .26, 'beamB', up=(0, 1, 0))
            for q in range(4): t = q * math.pi / 2 + .4; m.tube([(sx * 1.62, 3.2, .95), (sx * 1.62, 3.2 + math.cos(t) * .62, .95 + math.sin(t) * .62)], .032, 5, 'log')
        m.tube([(-.35, 3.2, .95), (.35, 3.2, .95)], .19, 8, 'rope', caps='', wrap=4)
        for i in range(5): m.rock((g.uniform(1.9, 2.9), 2.2 + g.uniform(-.6, .9), .3 + .34 * (i == 4)), (.6, .56, .55), 'trim', n=16, uv='world', tint=(.5, .5, .5)) if False else None
    arm = m.child('treb_arm', (0, 0, AX)); s0, s1 = V3(0, -1.75, AX + 1.05), V3(0, 6.1, AX - 3.55); d = unit(s1 - s0)   # rest pose: long end down at the back
    arm.beam(s0, s0 + (s1 - s0) * .45, .42, .5, 'beamA', caps='a', taper=.86, segs=1 if L else 2); arm.beam(s0 + (s1 - s0) * .45, s1, .36, .42, 'beamA', caps='b', taper=.5, segs=1 if L else 2)
    for t in (.08, .2, .32, .46, .6) if not L else (): p = s0 + (s1 - s0) * t; w = np.interp(t, [0, .45, 1], [.44, .39, .2]); arm.beam(p - d * .07, p + d * .07, w + .05, w * 1.19 + .05, 'band', up=(0, 0, 1), caps='ab', end='plate')
    arm.tube([(-.95, 0, AX), (.95, 0, AX)], .12, 7 if not L else 5, 'plate', caps='')
    # hanging counterweight box is a child of its own so the engine can keep it vertical
    hx = s0 + d * .35; cw = m.child('treb_weight', hx); z = hx[2]
    for sx in (-1, 1): cw.beam(hx + V3(sx * .42, 0, .15), hx + V3(sx * .55, 0, -1.25), .14, .2, 'beamB', up=(0, 1, 0))
    cw.tube([hx - V3(.55, 0, 0), hx + V3(.55, 0, 0)], .08, 6, 'plate', end='boss'); b0 = hx + V3(0, 0, -2.0)
    for sy in (-1, 1):
        o = b0 + V3(-.78 * sy * -1, sy * .66, -.65); cw.boards(b0 + V3(sy * .8, sy * .68, -.62), (-sy * 1.6, 0, 0), (0, 0, 1.25), .07, .3, sides='tbfk', jit=.03) if not L else cw.panel(b0 + V3(sy * .8, sy * .68, -.62), (-sy * 1.6, 0, 0), (0, 0, 1.25)); 
        cw.boards(b0 + V3(sy * -.76 * -1, -sy * .66, -.62), (0, sy * 1.32, 0), (0, 0, 1.25), .07, .3, sides='tbfk', jit=.03) if not L else cw.panel(b0 + V3(sy * .78, -sy * .66, -.62), (0, sy * 1.32, 0), (0, 0, 1.25))
    for sx in (-1, 1):
        for sy in (-1, 1): cw.beam(b0 + V3(sx * .8, sy * .68, -.72), b0 + V3(sx * .8, sy * .68, .75), .16, .16, 'beamA', up=(0, 1, 0))
    cw.box(b0 + V3(0, 0, -.62), (1.55, 1.3, .08), 'trim', uv='world', tint=(.5, .4, .3)); cw.box(b0 + V3(0, 0, .3), (1.5, 1.28, .1), 'trim', uv='world', tint=(.32, .28, .24))
    if not L:
        for i in range(9): cw.chipbox(b0 + V3(g.uniform(-.5, .5), g.uniform(-.4, .4), .42 + .08 * (i % 3)), (.5, .42, .36), 'trim', R=rotz(g.uniform(0, 3)) @ rotx(g.uniform(-.4, .4)), uv='world', tint=(.62, .62, .62)) if False else cw.rock(b0 + V3(g.uniform(-.5, .5), g.uniform(-.4, .4), .42 + .07 * (i % 3)), (.55, .5, .45), 'rock', n=9)
    # sling
    pch = V3(0, 3.0, .62); 
    for sx in (-1, 1): rope(arm, [s1 - d * .1, (sx * .12, 4.6, .55), pch + V3(sx * .28, .1, .1)], .028, L)
    P = np.array([[[x, 3.0 + y, .56 + .55 * (x * x + y * y) * 1.6] for x in np.linspace(-.42, .42, 5 if not L else 3)] for y in np.linspace(-.36, .36, 4 if not L else 3)]); arm.grid(P, 'trim', uvs(m, 'leather', P), two=True)
    return m


def ballista(name, L):
    m = Model(name, 25, grime=(.5, .45), ao=(1.4, .3)); g = m.g; z = 1.35
    for sx in (-1, 1): m.beam((sx * .75, .95, .08), (0, .1, 1.05), .13, .15, 'beamB', up=(0, 0, 1))
    m.beam((0, -1.05, .08), (0, .1, 1.05), .14, .15, 'beamB'); m.beam((0, .1, .05), (0, .1, 1.2), .2, .2, 'beamA', up=(0, 1, 0)); m.beam((-.72, .9, .3), (.72, .9, .3), .09, .1, 'board'); m.tube([(0, .1, 1.08), (0, .1, 1.24)], .17, 8 if not L else 5, 'plate', end='boss')
    m.push(rotx(math.radians(-7)), (0, .1, z)); T = m   # tilted stock
    T.beam((0, -1.25, 0), (0, 1.75, 0), .22, .2, 'beamA'); T.beam((-.075, -1.25, .12), (-.075, 1.35, .12), .05, .06, 'board', caps='ab'); T.beam((.075, -1.25, .12), (.075, 1.35, .12), .05, .06, 'board', caps='ab')
    for zz in (.38, -.22): T.beam((-.66, -1.05, zz), (.66, -1.05, zz), .22, .1, 'beamB'); T.beam((-.6, -1.17, zz), (.6, -1.17, zz), .02, .11, 'band', caps='', sides='tbkf')
    for sx in (-1, 1):
        for xx in (.2, .6): T.beam((sx * xx, -1.05, -.2), (sx * xx, -1.05, .36), .1, .2, 'board', up=(0, 1, 0), caps='')
        T.tube([(sx * .4, -1.05, -.36), (sx * .4, -1.05, .52)], .085, 8 if not L else 5, 'rope', caps='', wrap=3)
        for zz in (.5, -.34): T.tube([(sx * .4, -1.05, zz - .04), (sx * .4, -1.05, zz + .04)], .12, 8 if not L else 5, 'plate', end='boss')
        n = 5 if not L else 3; q = np.linspace(0, 1, n); T.tube(np.c_[sx * (.4 + 1.15 * q), -1.05 + .55 * q ** 1.6, .08 + 0 * q], np.linspace(.075, .04, n), 6 if not L else 4, 'log'); rope(T, [(sx * 1.52, -.51, .08), (0, .95, .16)], .014, L)
        if not L: T.beam((sx * .1, .5, -.05), (sx * .24, 1.05, -.05), .04, .05, 'board'); T.tube([(sx * 1.5, -.54, .02), (sx * 1.5, -.54, .14)], .055, 6, 'rope', caps='')
    T.tube([(-.34, 1.6, 0), (.34, 1.6, 0)], .07, 7, 'log', end='endround')
    for sx in (-1, 1):
        for k in range(4 if not L else 2): t = k * math.pi / (2 if not L else 1) + .5; T.tube([(sx * .36, 1.6, 0), (sx * .36, 1.6 + .34 * math.cos(t), .34 * math.sin(t))], .02, 4, 'log', caps='b')
    T.tube([(0, .95, .17), (0, -1.55, .17)], .024, 6 if not L else 4, 'log'); T.tube([(0, -1.5, .17), (0, -1.6, .17), (0, -1.95, .17)], [.03, .065, 0], 4, 'plate', caps='')
    for t in (0, 2.09, 4.19) if not L else (): v = V3(math.sin(t), 0, math.cos(t)); T.add([V3(0, .9, .17), V3(0, .45, .17), V3(0, .55, .17) + v * .11, V3(0, .9, .17) + v * .13], [(0, 1, 2, 3), (3, 2, 1, 0)], [np.array([[.1, .955], [.2, .955], [.2, .99], [.1, .99]])] * 2, 'trim')
    m.pop()
    if not L:   # spare bolts leaning on the frame
        for i in range(3): x = .55 + .09 * i; m.tube([(x, .75, .05), (x + .05, .55, 1.5)], .02, 5, 'log', caps=''); m.tube([(x + .05, .55, 1.5), (x + .06, .53, 1.7)], [.045, 0], 4, 'plate', caps='')
    return m


def boulder(name, L):
    m = Model(name, 26, grime=None, ground=False, var=.2); g = m.g; n = 46 if not L else 16; a = np.arange(n) + .5; ph = np.arccos(1 - 2 * a / n); th = math.pi * (1 + 5 ** .5) * a; p = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]; p *= (.30 * (1 + .10 * vnoise(p, .9, 3)))[:, None] * g.uniform(.95, 1.03, (n, 1)) * [1.05, .98, .93]
    h = ConvexHull(p); F = [tuple(t) if np.dot(np.cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]]), e[:3]) > 0 else (t[0], t[2], t[1]) for t, e in zip(h.simplices, h.equations)]; V = p
    m.polys(V, F, 'rock', off=(.2, .3), angle=34, tint=(.92, .9, .88)); return m


C = lambda **k: k
ITEMS = dict(
    ram=(ram, C(group='siege', length=7.6, notes='roofed ram, crew space inside 2.6 m wide; ram_log swings along Z about its pivot (rope hangers), head points +Z', collision=C(type='box', size=[4.2, 4.0, 7.0]))),
    ladder=(ladder, C(group='siege', notes='stands vertical, 10 m rungs, hooks face +Z; lean it by rotating about X at the origin', collision=C(type='none'))),
    siege_tower=(siege_tower, C(group='siege', walkway=C(y=8.3), notes='tower_bridge is modelled lowered (3.0 m reach, tip at z=5.05); rotate it about X at its pivot by -80..-90 deg to raise', collision=C(type='box', size=[4.7, 10.3, 5.0]))),
    trebuchet=(trebuchet, C(group='siege', notes='throws towards +Z. Rest pose: long arm down at the back (-Z). treb_arm pivots about X at the axle (y=4.6); rotate about X by about +150 deg for the release; treb_weight hangs from the short end - re-position it each frame from arm-space point treb_weight_in_arm and keep it upright', treb_weight_in_arm=[0, .870, 1.443], collision=C(type='box', size=[5.6, 5.0, 8.4]))),
    ballista=(ballista, C(group='siege', notes='shoots towards +Z, bolt loaded', muzzle=[0, 1.65, 1.8], collision=C(type='box', size=[3.0, 1.9, 3.2]))),
    boulder_shot=(boulder, C(group='siege', notes='centred on its origin, radius 0.3', collision=C(type='sphere', radius=.3))),
)
TEXSET = dict(rock=dict(base=512, normal=256, orm=128), trim=dict(normal=512), fabric=dict(normal=512))
if __name__ == '__main__': build('siege', ITEMS, TEXSET, sys.argv[1:] or None)
