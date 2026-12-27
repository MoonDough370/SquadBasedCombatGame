"""Castle siege kit. Front (attacker side) = -Y here = +Z in the GLB."""
import sys
from arch import *
from glb import build
W2, YO, YI, H = 6., -2., 1.5, 8.
TAL = [(-2.62, 0.), (-2.30, 1.0), (-2.06, 1.9)]


def ends(m, prof=None):
    o = [(YI, 0), (YI, H), (-2., H), (-2., 1.9), (-2.62, 0)]
    for x, sg in ((-W2, -1), (W2, 1)): m.polys([(x, y, z) for y, z in o], [tuple(range(5)) if sg > 0 else tuple(range(5))[::-1]][::1], 'stone')


def butt(m, x, L, w=1.1, zt=5.4):
    with face(m, (x, YO, 0)):
        V = [(-w / 2, 0, 0), (w / 2, 0, 0)]; pr = [(-1.05, 0), (-.72, 1.9), (-.62, 1.95), (-.5, 4.4), (0, zt)]; g = m.g
        for i, (a, b) in enumerate(zip(pr[:-1], pr[1:])):
            Q = [(-w / 2, 0, a[1]), (w / 2, 0, a[1]), (w / 2, a[0], a[1]), (-w / 2, a[0], a[1]), (-w / 2, 0, b[1]), (w / 2, 0, b[1]), (w / 2, b[0], b[1]), (-w / 2, b[0], b[1])]
            m.polys(Q, [(3, 2, 6, 7), (2, 1, 5, 6), (0, 3, 7, 4)], 'stone', off=(.3, 0), tint=ST(g, .95, 1.08))
        if not L:
            for z in (.2, .6, 1.0, 1.4, 2.2, 3.0, 3.8):
                yy = np.interp(z, [p[1] for p in pr], [p[0] for p in pr]); s = m.g.choice([-1, 1]); m.chipbox((s * .12, yy + .16, z + .2), (w * .82, .5, .385), chips=2, amt=.15, tint=ST(g))
            m.chipbox((0, -.28, 4.5), (w + .16, .62, .2), chips=2, R=rotx(math.radians(-22)))


def wall(name, L):
    m = Model(name, 1, grime=(2.2, .55)); g = m.g
    wallgrid(m, -W2, W2, TAL, 12 if not L else 8, 'rubble', disp=.09); wallgrid(m, -W2, W2, [(YO, 1.9), (YO, 7.0), (YO, 8.0)], 12 if not L else 8, nmid=3 if not L else 2, disp=.05); wallgrid(m, -W2, W2, [(YI, 0), (YI, H)], 8 if not L else 6, back=True, nmid=5 if not L else 4, disp=.05)
    with face(m, (0, YO, 0)):
        band(m, -W2, W2, 1.95, .26, .14, L=L)
        for x in (-1.8, 1.8) if not L else (): 
            with face(m, (x, 0, 0)): slit(m, 4.6, 1.3, L)
        if not L: popstones(m, 22, -W2, W2, 2.2, 6.8, [(-4.4, -2.8, 0, 5.6), (2.8, 4.4, 0, 5.6), (-2.4, -1.2, 3.6, 5.6), (1.2, 2.4, 3.6, 5.6)])
    for x in (-3.6, 3.6): butt(m, x, L)
    m.push(t=(-W2, YO, H)); crenel(m, 12, L, proj=.35, th=.85, ends=True); m.pop()
    # walkway flags + inner lip stones
    nu, nv = (12, 3) if not L else (3, 1); P = np.array([[[x, y, H] for x in np.linspace(-W2, W2, nu + 1)] for y in np.linspace(-1.5, YI, nv + 1)]); P[1:-1, 1:-1, 2] -= abs(vnoise(P[1:-1, 1:-1], .9, 5)) * .025; m.grid(P, 'stone', P[..., :2] * [1, -1] / 4 + [.1, .2], tint=(.86, .84, .8))
    if not L:
        for i in range(9): m.chipbox((-W2 + (i + .5) * 12 / 9, YI - .1, H - .06), (12 / 9 - .02, .42, .26), chips=2, amt=.2, tint=ST(g))
    else: m.box((0, YI + .02, H - .1), (12, .2, .24), uv='world', skip='b')
    # blind relieving arches on the courtyard side
    with face(m, (0, YI, 0), 90):
        for x in (-4, 0, 4):
            with face(m, (x, 0, 0)):
                c = archcurve(2.6, 3.4, 8 if not L else 4); Q = np.r_[[[-1.3, 0], [1.3, 0]], c[::-1]][[0, 1] + list(range(3, len(c) + 1))]; m.polys(np.c_[Q[:, 0], 0 * Q[:, 0] - .02 - .05, Q[:, 1]], [tuple(range(len(Q)))], 'rubble', tint=(.78, .76, .72))
                if not L: voussoirs(m, 2.6, 3.4, 9, .42, .3, -.13); jambs(m, 2.6, 3.4, .36, .3, -.12, 5)
    ends(m); return m


def rubble_mound(m, L, h, xs, ys, seed, res=(15, 19), amp=.2):
    """Height-field h(x, y) -> lumpy scree with a ragged outline."""
    nu, nv = res if not L else (7, 8); X = np.linspace(*xs, nu + 1); Y = np.linspace(*ys, nv + 1); P = np.array([[[x, y, 0] for x in X] for y in Y], float); g = np.random.default_rng(seed)
    P[1:-1, 1:-1, :2] += g.uniform(-.3, .3, (nv - 1, nu - 1, 2)) * [(xs[1] - xs[0]) / nu, (ys[1] - ys[0]) / nv]; z = h(P[..., 0], P[..., 1]); P[..., 2] = z + (g.uniform(-1, 1, z.shape) * amp * .55 + vnoise(P * [1, 1, 0], .9, seed) * amp * .6) * np.clip(z * 2, .15, 1) - .10 * (z < .06)
    V = P.reshape(-1, 3); F = [f for f in ((j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)) if V[list(f), 2].max() > .0]
    uv = V[:, :2] * [1, -1] / 3.6; col = np.clip(.62 + .30 * (V[:, 2:] / 1.6) + .16 * vnoise(V, .7, 8)[:, None], .4, 1) * [1, .93, .82]; m.add(V, F, [uv[list(f)] for f in F], 'rubble', tint=col, angle=24)


def ramp_h(x, y):
    """Climbable profile through the breach (also in the manifest): saddle 1.6 m, slopes ~20 deg."""
    c = np.interp(np.abs(y + .2), [0, 1.2, 5.4, 6.2], [1.6, 1.5, .12, 0]); s = np.clip(1.25 - (np.abs(x) / np.interp(np.abs(y + .2), [0, 2, 6.2], [4.6, 5.0, 2.6])) ** 2.4, 0, 1); sh = np.interp(np.abs(x), [0, 1.9, 3.4, 5.4, 6], [0, 0, 1.0, .4, 0]) * np.interp(np.abs(y + .2), [0, 2.4, 4.6], [1, .8, 0]); return c * s + sh


def breach(name, L):
    m = Model(name, 3, grime=(2.0, .5)); g = m.g; tops = {-1: [(-6, 8), (-5.1, 8), (-5.0, 7.2), (-4.3, 6.9), (-4.15, 5.6), (-3.5, 5.3), (-3.35, 3.9), (-2.75, 3.4), (-2.6, 2.1), (-1.9, 1.2), (-1.6, .3)], 1: [(1.4, .2), (1.75, 1.3), (2.3, 1.7), (2.5, 3.0), (3.2, 3.4), (3.35, 4.7), (4.0, 5.2), (4.15, 6.5), (4.9, 6.9), (5.0, 8), (6, 8)]}
    for sd, pr in tops.items():
        X = np.array([p[0] for p in pr]); Zf = np.array([p[1] for p in pr])
        Yc = np.array([-2., -1.0, .3, 1.5]) if not L else np.array([-2., 1.5]); T = np.zeros((len(Yc), len(X), 3))
        for j, y in enumerate(Yc):
            sh = g.uniform(-.28, .28, len(X)); sh[[0, 1] if sd < 0 else [-1, -2]] = 0; dz = g.uniform(-.3, .3, len(X)) * (Zf < 7.9); T[j] = np.c_[X + sh, np.full(len(X), y), np.clip(Zf + dz, .1, 8)]
        T[:, 0 if sd < 0 else -1, 2] = 8
        m.grid(T, 'rubble', np.stack([T[..., 1] / 3, -(T[..., 2] + T[..., 0] * sd) / 3], -1), angle=30, tint=(.9, .84, .76))
        for row, back in ((T[0], False), (T[-1], True)):
            for mt, z0, z1f, ys in (('rubble', 0, lambda z: np.minimum(z, 1.9), 1), ('stone', 1.9, lambda z: np.maximum(z, 1.9), 0)):
                nk = 5 if not L and mt == 'stone' else 1; P = np.zeros((nk + 1, len(X), 3)); zt = z1f(row[:, 2])
                for k in range(nk + 1): P[k] = np.c_[row[:, 0], row[:, 1], np.minimum(z0, zt) + (zt - np.minimum(z0, zt)) * k / nk]
                if not back: P[..., 1] -= np.clip((1.9 - P[..., 2]) / 1.9, 0, 1) * .6
                sc = SCALE[mt]; m.grid(P, mt, np.stack([P[..., 0] * (-1 if back else 1) / sc, -P[..., 2] / sc], -1), flip=back, angle=40)
        if not L:
            for i in range(1, len(X) - 1):   # torn courses
                for j in range(3):
                    y = g.uniform(-1.8, 1.3); z = np.interp(y, Yc, T[:, i, 2]); m.chipbox((np.interp(y, Yc, T[:, i, 0]) + g.uniform(-.3, .3), y, z + g.uniform(-.1, .1)), (g.uniform(.6, 1.0), g.uniform(.5, .8), .4), R=rotz(g.uniform(-.2, .2)) @ rotx(g.uniform(-.12, .12)), chips=2, amt=.22, tint=ST(g, .85, 1.15))
        with face(m, (0, YO, 0)): band(m, -6 if sd < 0 else 2.6, -2.7 if sd < 0 else 6, 1.95, .26, .14, L=L)
        x0 = -6. if sd < 0 else 4.9; m.push(t=(x0, YO, H)); crenel(m, 1.1, L, proj=.35, th=.85, n=1, merlon=.8, gap=.3, mer=.8); m.pop()
    rubble_mound(m, L, ramp_h, (-6, 6), (-6.8, 6.4), 4)
    if not L:
        for i in range(66):
            x, y = g.normal(0, 2.5), g.normal(-.4, 3.0); x = np.clip(x, -5.8, 5.8); s = g.uniform(.25, .95) * (1.15 if abs(x) > 1.6 else .6); z = float(ramp_h(np.array(x), np.array(y)))
            R = rotz(g.uniform(0, 6)) @ rotx(g.uniform(-.5, .5)) @ roty(g.uniform(-.4, .4)); c = (x, y, z + s * .06)
            if i % 5 < 3: m.chipbox(c, (s * 1.4, s, s * .7), R=R, chips=1, amt=.25, tint=ST(g, .8, 1.15))
            else: m.rock(c, (s * 1.2, s, s * .8), n=9, R=R, tint=ST(g, .8, 1.1))
        m.beam((-2.6, -3.2, .5), (1.2, -1.6, 2.2), .3, .26, segs=1); m.beam((2.9, 2.5, .4), (1.0, .4, 2.0), .24, .22)
    ends(m); return m


def ring(m, R, z, L, N=12, **k):
    """Crenellated ring on an n-gon of circumradius R."""
    a = np.linspace(0, 2 * math.pi, N + 1) + math.pi / N
    for i in range(N):
        p, q = np.array([math.cos(a[i]), math.sin(a[i])]) * R, np.array([math.cos(a[i + 1]), math.sin(a[i + 1])]) * R; th = math.degrees((a[i] + a[i + 1]) / 2); ln = np.linalg.norm(q - p)
        with face(m, (*((p + q) / 2), z), th): m.push(t=(-ln / 2, 0, 0)); crenel(m, ln, L, ends=False, **k); m.pop()


TR = 4.65


def tower(name, L, doors=(180, 90), gdoor=135):
    m = Model(name, 5, grime=(2.6, .55), ao=(2.4, .3)); g = m.g; n = 24 if not L else 12
    m.lathe([(5.25, 0), (4.95, 1.0), (TR + .05, 2.1)], n, 'rubble', noise=.05, tint=(.96, .94, .9)); m.lathe([(TR, 2.1)] + [(TR, z) for z in ((3.6, 5.2, 6.8, 8.4, 10.0, 11.2, 12.1) if not L else (4.4, 7.4, 11.2, 12.1))], n, 'stone', urep=7, noise=.03)
    m.lathe([(TR, 2.0), (TR + .14, 2.03), (TR + .14, 2.22), (TR, 2.34)], n, 'stone', urep=7, tint=(1.05, 1.03, 1.)); m.lathe([(TR, 7.75), (TR + .1, 7.8), (TR + .1, 7.95), (TR, 8.0)] if not L else [(TR, 7.7), (TR + .1, 7.85), (TR, 8.)], n, 'stone', urep=7)
    ring(m, TR + .16, 12, L, 12, proj=.32, merlon=1.35, gap=.95, n=1, drop=.8, th=.6, base=.95, mer=1.05, corb=.62)
    m.lathe([(TR + .1, 12.0), (0.01, 12.02)], n, 'stone', tint=(.8, .78, .74)); r = TR * math.cos(math.pi / n)
    for th in doors:
        t = math.radians(th)
        with face(m, (math.cos(t) * r, math.sin(t) * r, 8.0), th): door(m, 1.2, 2.25, L)
    if gdoor is not None:
        t = math.radians(gdoor); 
        with face(m, (math.cos(t) * (r + .22), math.sin(t) * (r + .22), 0), gdoor): door(m, 1.4, 2.5, L); m.box((0, .27, 1.45), (2.3, .5, 2.9), skip='kb', uv='world')
    if not L:
        for k, (th, z) in enumerate([(-90, 5.0), (-30, 6.0), (-150, 6.0), (-60, 9.6), (-120, 9.6), (0, 4.4), (30, 9.8), (225 - 90 + 90, 4.2)]):
            if any(abs((th - d + 180) % 360 - 180) < 20 for d in doors) and z > 6.5: continue
            t = math.radians(th)
            with face(m, (math.cos(t) * r, math.sin(t) * r, 0), th): slit(m, z, 1.2, L)
        for i in range(26):
            th = g.uniform(0, 360); z = g.integers(6, 28) * .4 + .2
            if any(abs((th - d + 180) % 360 - 180) < 28 for d in tuple(doors) + (gdoor or 0,)) : continue
            t = math.radians(th)
            with face(m, (math.cos(t) * r, math.sin(t) * r, 0), th): popstones(m, 1, -.9, .9, z - .1, z + .3)
    return m


def tower_mid(name, L): return tower(name, L, (180, 0), 90)


def cone(m, R, z0, z1, n, L, flare=.35, posts=0, zp=0, tint=(1, 1, 1)):
    h = z1 - z0; pr = [(R, z0), (R * .80, z0 + h * .14), (R * .5, z0 + h * .44), (.12, z1)]; m.lathe(pr, n, 'slate', angle=30, tint=tint); m.lathe([(0.01, z0 + .25), (R - .02, z0 - .01)], n, 'trim', strip='planks', flip=False, tint=(.45, .4, .36))
    m.lathe([(R, z0 - .12), (R + .04, z0 + .02)], n, 'trim', strip='board1', tint=(.8, .8, .8)); m.tube([(0, 0, z1 - .15), (0, 0, z1 + .25), (0, 0, z1 + .5), (0, 0, z1 + 1.3)], [.14, .10, .03, .02], 6, 'plate', caps='')
    if not L: m.rock((0, 0, z1 + .42), (.3, .3, .3), 'trim', n=10, uv='world', tint=(.5, .4, .15))


def tower_roof(name, L):
    m = Model(name, 6, grime=None, ground=False); n = 24 if not L else 12; cone(m, 5.35, 14.15, 20.4, n, L)
    for i in range(8 if not L else 4):
        a = 2 * math.pi * i / (8 if not L else 4) + .2; c, s = math.cos(a), math.sin(a); m.beam((c * 3.9, s * 3.9, 12), (c * 3.9, s * 3.9, 14.5), .24, sides='tbfk', caps='')
        if not L: m.beam((c * 3.9, s * 3.9, 13.2), (c * 4.9, s * 4.9, 14.2), .14, caps='')
    # weathered pennant
    P = np.array([[[.03 + .28 * i, .1 * math.sin(i * 1.4), 21.6 - .5 * j * (1 - i / 7) - .03 * i - .02 * (1 - j) * i] for i in range(6)] for j in (1, 0)]); v0, v1 = m.strip('canvas') ; m.grid(P, 'trim', _uvs(m, 'leather', P), two=True, tint=(1.0, .12, .08)); return m


def _uvs(m, st, P):
    from kit import _stripuv
    return _stripuv(m, st, P)


def gatehouse(name, L):
    m = Model(name, 7, grime=(2.2, .55), ao=(2.6, .28)); g = m.g; YF = -2.6; n = 12 if not L else 6; c = archcurve(5., 3., n); zt = 8.
    # front and rear faces around the archway
    for y, back in ((YF, False), (YI, True)):
        X = np.r_[-6, -4.2, c[:, 0], 4.2, 6]; B = np.r_[0, 0, c[:, 1], 0, 0]; X = np.insert(X, [3, len(X) - 3 + 0], [-2.5, 2.5]) if False else X; sc = 4.
        P = np.array([[[x, y, b + (zt - b) * k / 3] for x, b in zip(X, B)] for k in range(4)]); u = P[..., 0] * (-1 if back else 1) / sc
        inner = slice(2, 3 + n); m.grid(P[:, inner], 'stone', np.stack([u, -P[..., 2] / sc], -1)[:, inner], flip=back)
        for a, b in ((-6, -2.5), (2.5, 6)):
            Q = np.array([[[x, y, z] for x in np.linspace(a, b, 4 if not L else 2)] for z in ((0, 1.5, 3, 5.5, 8) if not L else (0, 8))]); m.grid(Q, 'stone', np.stack([Q[..., 0] * (-1 if back else 1) / sc, -Q[..., 2] / sc], -1), flip=back)
    A = np.r_[[[-2.5, 0], [-2.5, 1.5]], c, [[2.5, 1.5], [2.5, 0]]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]; Y = np.linspace(YF, YI, 5 if not L else 2)
    P = np.array([[[x, y, z] for x, z in A] for y in Y]); m.grid(P, 'stone', np.stack([np.repeat(Y[:, None], len(A), 1) / 4, -np.repeat(d[None], len(Y), 0) / 4], -1), flip=True, tint=(.88, .86, .82))
    P = np.array([[[x, y, .02] for x in (-2.5, 0, 2.5)] for y in Y]); m.grid(P, 'rubble', P[..., :2] / 3, tint=(.6, .57, .52))
    with face(m, (0, YF, 0)):
        voussoirs(m, 5., 3., 15 if not L else 6, .62, .5, -.18); jambs(m, 5., 3., .5, .4, -.14, 6 if not L else 1)
        if not L: 
            # carved shield over the arch
            Q = [(-.55, .55), (-.5, -.2), (0, -.85), (.5, -.2), (.55, .55)]; m.push(t=(0, 0, 6.95)); m.prism(Q, (0, -.16, 0), (1, 0, 0), (0, 0, 1), .16, uv='world', tint=(1.1, 1.08, 1.0)); m.prism([(-.22, -.3), (.22, -.3), (.18, .1), (.27, .12), (.27, .34), (.1, .34), (.1, .24), (-.1, .24), (-.1, .34), (-.27, .34), (-.27, .12), (-.18, .1)], (0, -.24, 0), (1, 0, 0), (0, 0, 1), .1, uv='world', tint=(1.2, 1.0, .55)); m.pop()
    with face(m, (0, YI, 0), 90): voussoirs(m, 5., 3., 15 if not L else 6, .5, .4, -.12); jambs(m, 5., 3., .4, .3, -.1, 6 if not L else 1)
    # machicolated front between the turrets
    m.push(t=(-2.6, YF, H)); crenel(m, 5.2, L, proj=.75, n=2, drop=1.35, th=.6, corb=.65, base=1., mer=1.); m.pop()
    P = np.array([[[x, y, H] for x in np.linspace(-6, 6, 7 if not L else 2)] for y in ((-2.8, -.6, 1.5) if not L else (-2.8, 1.5))]); m.grid(P, 'stone', P[..., :2] * [1, -1] / 4, tint=(.82, .8, .76)); m.box((0, YI + .02, H - .1), (12, .22, .24), uv='world', skip='b')
    if not L:
        for i in range(9): m.chipbox((-6 + (i + .5) * 12 / 9, YI - .06, H - .05), (12 / 9 - .02, .4, .26), chips=1, amt=.2, tint=ST(g))
    for x in (-6, 6): m.polys([(x, YF, 0), (x, YI, 0), (x, YI, H), (x, YF, H)], [(0, 1, 2, 3) if x > 0 else (3, 2, 1, 0)], 'stone')
    R = 1.84; k = 8
    for sx in (-1, 1):
        cx, cy = sx * 4.22, -3.05; m.push(t=(cx, cy, 0)); nn = 16 if not L else 8; rr = R * .955
        m.lathe([(rr + .38, 0), (rr + .2, .9), (rr + .03, 1.9)], nn, 'rubble', noise=.03); m.lathe([(rr, z) for z in ((1.9, 4.2, 6.5, 8.6, 10.9, 11.6) if not L else (1.9, 6.5, 11.6))], nn, 'stone', urep=3, noise=.02)
        for z in (1.95, 7.6): m.lathe([(rr, z - .1), (rr + .11, z - .05), (rr + .11, z + .1), (rr, z + .18)], nn, 'stone', urep=3)
        ring(m, R + .1, 11.6, L, 8, proj=.24, n=1, merlon=.85, gap=.6, th=.42, base=.62, mer=.78, corb=.7, drop=.7, cz=.16); m.lathe([(R + .05, 11.6), (.01, 11.6)], nn, 'stone', tint=(.7, .68, .64)); cone(m, R + .42, 13.15, 17.2, nn, L, tint=(.95, .95, 1.))
        for a in range(4 if not L else 2): t = a * math.pi / 2 + .785; m.beam((math.cos(t) * 1.3, math.sin(t) * 1.3, 11.6), (math.cos(t) * 1.3, math.sin(t) * 1.3, 13.4), .16, caps='')
        if not L:
            for th, z in ((-90, 4.4), (-90 + sx * 60, 5.4), (-90, 9.4), (-90 - sx * 62, 3.6), (90, 9.3)):
                t = math.radians(th)
                with face(m, (math.cos(t) * rr, math.sin(t) * rr, 0), th): slit(m, z, 1.1, L, cross=z < 9)
        m.pop()
    return m


GDY = -.6
def _leaf(m, sx, L, x0=0., x1=2.5, spring=3., boards=9, broken=0., back=True):
    """Leaf hinged at x = sx*2.5, local coords of the closed gate."""
    top = lambda x: 3. + math.sqrt(max(0, 2.5 ** 2 - x * x)) - .04; xs = np.linspace(.015, 2.46, boards + 1); g = m.g
    def tp(x):
        if not broken: return top(x)
        return min(top(x), 2.2 + 1.9 * abs(math.sin(x * 5.1 * sx + broken)) + 1.1 * (x > 1.4))
    for i in range(boards):
        a, b = sorted((sx * xs[i], sx * xs[i + 1])); mid = (a + b) / 2
        if broken and i in (1,): vboards(m, a, b, lambda x: .9 + .9 * abs(math.sin(x * 9)), 0, 1, bot=.05, th=.12, back=back); continue
        f = (lambda x, z=tp(mid): z + (x - mid) * g.uniform(-2, 2)) if broken else tp; vboards(m, a, b, f, 0, 1, bot=.05, th=.12, back=back)
    zs = (.55, 2.0, 3.45) if not broken else (.55, 2.0)
    for z in zs:
        e = 2.46 if z < 3 else math.sqrt(2.5 ** 2 - (z - 3) ** 2) - .06; 
        for y in (-.085, .085) if back else (-.085,): m.beam((sx * .03, y, z), (sx * e, y, z), .035, .2, 'band', caps='ab', end='plate', sides='tbfk', jit=0)
    if not L:
        m.beam((sx * .1, .15, .6), (sx * 2.35, .15, 3.4 if not broken else 1.9), .11, .2, 'beamA', caps='ab')
        for z in zs[:2]: m.beam((sx * .02, .15, z), (sx * 2.45, .15, z), .12, .22, 'beamB', caps='ab')
        m.tube([(sx * .42 + .17 * math.cos(a), -.17, 1.5 + .17 * math.sin(a)) for a in np.linspace(0, 6.28, 11)], .03, 5, 'plate', caps='', tint=(1.2, 1.2, 1.2)); m.cell((sx * .42, -.125, 1.68), (1, 0, 0), (0, 0, 1), .26, .26, 'boss')
        for z in (1.25, 2.75):
            for x in (.45, 1.1, 1.75, 2.25): m.tube([(sx * x, -.06, z), (sx * x, -.13, z)], [.05, 0], 5, 'plate', caps='')


def gate_door(name, L):
    m = Model(name, 8, grime=(1.0, .5)); [_leaf(m, sx, L, boards=9 if not L else 3) for sx in (-1, 1)]
    if not L: m.beam((-1.6, .32, 1.35), (1.6, .32, 1.35), .2, .26, 'beamA')
    return m


def gate_broken(name, L):
    m = Model(name, 9, grime=(1.0, .5)); g = m.g
    m.push(t=(-2.5, 0, 0)).push(rotz(math.radians(-38)) @ roty(math.radians(4))); m.push(t=(2.5, 0, 0)); _leaf(m, -1, L, boards=9 if not L else 3, broken=1.); m.pop(); m.pop(); m.pop()
    m.push(rotz(.35) @ rotx(math.radians(-84)), (.6, 1.0, .32)); _leaf(m, 1, L, boards=8 if not L else 3, broken=2.2); m.pop()
    for i in range(26 if not L else 5):
        p = V3(g.normal(.3, 1.5), g.normal(.8, 1.5), .07); a = g.uniform(0, 6.3); l = g.uniform(.4, 1.7); d = V3(math.cos(a) * l, math.sin(a) * l, g.uniform(-.02, .3)); m.beam(p, p + d, g.uniform(.12, .26), .06, 'board', caps='ab', taper=g.uniform(.2, 1))
    for i in range(3 if not L else 0): p = V3(g.normal(0, 1.4), g.normal(.6, 1.2), .12); a = g.uniform(0, 6); m.beam(p, p + V3(math.cos(a), math.sin(a), .06) * 1.5, .2, .035, 'band', end='plate', segs=3, bow=.18)
    return m


def portcullis(name, L):
    m = Model(name, 10, grime=(.6, .4)); f = lambda x: 3 + math.sqrt(max(0, 6.25 - x * x))
    for x in np.linspace(-2.25, 2.25, 9): m.beam((x, 0, .25), (x, 0, f(x)), .1, .06, 'plate', caps='b', end='plate'); m.tube([(x, 0, .26), (x, 0, 0)], [.06, 0], 4, 'plate', caps='')
    for z in (.8, 1.55, 2.3, 3.05, 3.8, 4.5): e = 2.5 if z < 3 else math.sqrt(6.25 - (z - 3) ** 2); m.beam((-e, -.05, z), (e, -.05, z), .05, .1, 'plate', caps='')
    return m


def stairs(name, L):
    m = Model(name, 11, grime=(1.6, .5), ao=(1.8, .35)); g = m.g; n = 32; x0, x1 = -5.6, 4.4; y0, y1 = 1.5, 3.7; dx, dz = (x1 - x0) / n, 8 / n; st = 1 if not L else 4
    for i in range(0, n, st):
        x = x0 + i * dx; z = (i + st) * dz; w = dx * st
        if not L: m.chipbox((x + w / 2 + .06, (y0 + y1) / 2 + .03, z - .125), (w + .15, y1 - y0 + .06, .25), chips=1, amt=.25, uv='block', tint=np.array(ST(g, .85, 1.08)))
        else: m.polys([(x, y0, z), (x + w, y0, z), (x + w, y1, z), (x, y1, z), (x, y0, z - dz * st), (x, y1, z - dz * st)], [(0, 1, 2, 3), (4, 0, 3, 5)], 'stone')
    with face(m, (0, y1 - .05, 0), 90):   # flank: local x = -world x
        X = np.linspace(-6., -x0, 9 if not L else 5); hz = lambda x: np.clip((-x - x0) / (x1 - x0) * 8 - .22, 0, 7.8); P = np.array([[[x, 0, hz(x) * k / 3] for x in X] for k in range(4)]); m.grid(P, 'stone', np.stack([P[..., 0] / 4, -P[..., 2] / 4], -1))
        for x, w, sp in ((-3.6, 2.4, 3.3), (-.4, 1.9, 1.7)):
            with face(m, (x, 0, 0)):
                c = archcurve(w, sp, 8 if not L else 4); Q = np.r_[[[-w / 2, 0], [w / 2, 0]], c[::-1]][[0, 1] + list(range(3, len(c) + 1))]; U0, V0, U1, V1 = m.cellrect('void'); m.polys(np.c_[Q[:, 0], 0 * Q[:, 0] - .015, Q[:, 1]], [tuple(range(len(Q)))], 'rubble', tint=(.30, .28, .25))
                if not L: voussoirs(m, w, sp, 9, .36, .3, -.13); jambs(m, w, sp, .3, .3, -.12, 4 if sp > 2 else 2)
    # landing
    P = np.array([[[x, y, 8] for x in (x1, 5.2, 6)] for y in (y0, y1)]); m.grid(P, 'stone', P[..., :2] / 4); m.polys([(6, y0, 0), (6, y1, 0), (6, y1, 8), (6, y0, 8)], [(0, 1, 2, 3)], 'stone')
    if not L:
        for i in range(2): m.chipbox((4.8 + i * .8, y1 - .12, 7.9), (.78, .4, .26), chips=2)
        for x in (4.55, 5.85): m.chipbox((x, y1 - .14, 8.45), (.28, .28, .9), chips=2)
        m.beam((4.55, y1 - .14, 8.75), (5.85, y1 - .14, 8.75), .1, .12)
    return m


def keep(name, L):
    m = Model(name, 12, grime=(3.0, .55), ao=(3.2, .28), var=.12); g = m.g; B = 8.6; Z = 16.
    def shell(b, z0, z1, nu, nv, disp=.05, tal=None, mat='stone', tint=(1, 1, 1)):
        for th in (-90, 0, 90, 180):
            with face(m, (0, 0, 0), th): wallgrid(m, -b, b, [(-b, z0), (-b, z1)] if not tal else [(-b - tal, z0), (-b, z1)], nu, mat, nmid=nv, disp=disp, tint=tint, off=(th / 90 * .31, 0))
    shell(B, 2.4, Z, 8 if not L else 3, 6 if not L else 2); shell(B, 0, 2.4, 8 if not L else 3, 2 if not L else 1, .06, 1.0, 'rubble')
    P = np.array([[[x, y, Z] for x in np.linspace(-B, B, 5)] for y in np.linspace(-B, B, 5)]); m.grid(P, 'stone', P[..., :2] / 4, tint=(.8, .78, .75))
    for th in (-90, 0, 90, 180):
        t = math.radians(th)
        with face(m, (math.cos(t) * B, math.sin(t) * B, 0), th):
            band(m, -B, B, 2.45, .3, .18, L=L, seg=3); band(m, -B, B, 9.0, .28, .14, L=L, seg=3)
            m.push(t=(-B + 2, 0, Z)); crenel(m, 2 * B - 4, L, proj=.35, merlon=1.3, gap=.9, corb=.9 if not L else 0, n=6, ends=False, drop=.9, cap=False); m.pop()
            for x in (-3.0, 3.0): # full-height pilaster buttresses
                with face(m, (x, 0, 0)):
                    pr = [(-1.7, 0), (-1.05, 2.4), (-.8, 8.8), (-.55, 9.2), (-.45, 13.6), (0, 14.6)]
                    for a, b in zip(pr[:-1], pr[1:]): w = .62; m.polys([(-w, 0, a[1]), (w, 0, a[1]), (w, a[0], a[1]), (-w, a[0], a[1]), (-w, 0, b[1]), (w, 0, b[1]), (w, b[0], b[1]), (-w, b[0], b[1])], [(3, 2, 6, 7), (2, 1, 5, 6), (0, 3, 7, 4)], 'stone', off=(.13, 0), tint=ST(g, .98, 1.08))
                    if not L:
                        for z in (9.1, 13.7): m.chipbox((0, -.42, z), (1.45, .95, .22), chips=1, R=rotx(math.radians(-14)))
            for x in (-5.2, 0, 5.2):
                if L and x: continue
                with face(m, (x, 0, 11.0)): window(m, 1.1 if x else 1.9, 2.4 if x else 3.0, L, n=4 if x else 8, fine=not x)
                if not L or th != -90:
                    if th != -90 or x:
                        with face(m, (x, 0, 0)): slit(m, 6.2, 1.5, L)
            if not L: popstones(m, 7, -B + 2, B - 2, 2.8, 15, [(-4, -2, 0, 15), (2, 4, 0, 15), (-6.2, -4.2, 5, 14), (4.2, 6.2, 5, 14), (-1.8, 1.8, 0, 14.4)])
    # corner turrets
    R = 2.55
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        ztop = 20.5 if i != 2 else 24.; m.push(t=(sx * 8.2, sy * 8.2, 0)); nn = 16 if not L else 8; rr = R
        m.lathe([(rr + .5, 0), (rr + .25, 1.2), (rr + .03, 2.4)], nn, 'rubble', noise=.03); m.lathe([(rr, z) for z in ([*np.linspace(2.4, ztop - .8, 5), ztop] if not L else (2.4, 9., ztop))], nn, 'stone', urep=4, noise=.025)
        for z in (2.45, 9., 15.6): m.lathe([(rr, z - .12), (rr + .13, z), (rr, z + .2)], nn, 'stone', urep=4)
        ring(m, R + .12, ztop, L, 8, proj=.3, n=1, merlon=1.15, gap=.85, th=.5, base=.75, mer=.85, corb=0, drop=.75, cap=False); m.lathe([(R, ztop), (.01, ztop)], nn, 'stone', tint=(.75, .73, .7))
        if i in (0, 1, 3): cone(m, R + .2, ztop + .9, ztop + 5.0 - .2 * i, nn, L)
        else: m.tube([(0, 0, ztop), (0, 0, 26.)], [.07, .04], 6, 'log', caps=''); Q = np.array([[[.05 + .5 * a, .16 * math.sin(a * 1.3), 25.9 - 1.1 * b * (1 - a * .12) - .06 * a] for a in range(6)] for b in (1, 0)]); m.grid(Q, 'trim', _uvs(m, 'leather', Q), two=True, tint=(1., .12, .08))
        if not L:
            for th, z in ((math.degrees(math.atan2(sy, sx)), 5.5), (math.degrees(math.atan2(sy, sx)) + 40, 12.2), (math.degrees(math.atan2(sy, sx)) - 40, 12.2), (math.degrees(math.atan2(sy, sx)), 18.2)):
                t = math.radians(th)
                with face(m, (math.cos(t) * rr * .985, math.sin(t) * rr * .985, 0), th): slit(m, z, 1.3, L, cross=z < 12)
        m.pop()
    # great hall block with a steep hipped slate roof
    b = 5.3; z1 = 19.6
    for th in (-90, 0, 90, 180):
        t = math.radians(th)
        with face(m, (0, 0, 0), th): wallgrid(m, -b, b, [(-b, Z), (-b, z1)], 6 if not L else 2, nmid=2 if not L else 1)
        with face(m, (math.cos(t) * b, math.sin(t) * b, 0), th):
            band(m, -b, b, z1 - .1, .3, .2, L=L)
            for x in (-3.2, 0, 3.2) if not L else ():
                with face(m, (x, 0, 16.7)): window(m, .9, 2.0, L, n=4, fine=False)
    e = b + .55; rx = 2.4; E = [(-e, -e, z1), (e, -e, z1), (e, e, z1), (-e, e, z1)]; r0, r1 = (-rx, 0, 25.2), (rx, 0, 25.2); nu, nv = (6, 4) if not L else (2, 1)
    for A, Bb, rb, ra in ((E[0], E[1], r1, r0), (E[2], E[3], r0, r1), (E[1], E[2], r1, r1), (E[3], E[0], r0, r0)): m.roof(A, Bb, rb, ra, 'slate', .16, .0, nu, nv, .02, curve=.35, under=False)
    m.polys([(-e, -e, z1), (e, -e, z1), (e, e, z1), (-e, e, z1)], [(3, 2, 1, 0)], 'stone', tint=(.4, .4, .4)); m.beam((-rx - .1, 0, 25.33), (rx + .1, 0, 25.33), .3, .26, 'plate')
    for x in (-rx, rx): m.tube([(x, 0, 25.2), (x, 0, 25.6), (x, 0, 26.0)], [.12, .06, .02], 6, 'plate', caps='')
    for A in E:
        rr_ = r0 if A[0] < 0 else r1; pp = [np.array(A) + (np.array(rr_) - A) * q + V3(0, 0, .12 - .3 * math.sin(math.pi * q)) for q in np.linspace(0, 1, 5 if not L else 2)]; m.tube(pp, .13, 5, 'plate', caps='')
    # stepped entrance with porch
    with face(m, (0, -B, 0)):
        with face(m, (0, -2.2, 2.4)): door(m, 2.4, 3.9, L, th=.42, n=9)
        c = archcurve(2.4, 2.7 + 2.4, 8); V = [(-2.0, 0), (2.0, 0), (2.0, 7.0), (0, 8.9), (-2.0, 7.0)]; m.prism(V, (0, -2.2, 0), (1, 0, 0), (0, 0, 1), 2.4, 'stone', caps='f')
        for sx in (-1, 1):
            A, Bq = ((-2.35, -2.5, 6.75), (0, -2.5, 9.05)) if sx < 0 else ((2.35, -2.5, 6.75), (0, -2.5, 9.05)); a, r = np.array(A), np.array(Bq); k = V3(0, 2.7, 0); (m.roof(a + k, a, r, r + k, 'slate', .13, 0, 3, 2 if not L else 1) if sx < 0 else m.roof(a, a + k, r + k, r, 'slate', .13, 0, 3, 2 if not L else 1))
        ns = 10 if not L else 5
        for i in range(ns): h = 2.4 * (ns - i) / ns; m.chipbox((0, -2.2 - (i + .5) * .32 * 10 / ns, h / 2), (3.9 + .06 * (i % 2), .32 * 10 / ns + .04, h), chips=0 if L else 2, amt=.12 / max(h, .3) * .3, uv='world', tint=ST(g))
        for sx in (-1, 1):
            m.prism([(0, 0), (3.5, 0), (3.5, .7), (0, 3.2)] if sx > 0 else [(0, 0), (3.5, 0), (3.5, .7), (0, 3.2)], (sx * 2.2 + .22, -2.2, 0), (0, -1, 0), (0, 0, 1), .44, 'stone', caps='fk'); 
            if not L: m.chipbox((sx * 2.2, -5.65, .75), (.62, .62, 1.5), chips=2); m.chipbox((sx * 2.2, -5.65, 1.58), (.74, .74, .2), chips=2)
    return m


def banner_wall(name, L):
    """Pivot = top centre of the bracket, hangs down 4.6 m in front of the wall (+Z)."""
    m = Model(name, 13, grime=None, ground=False); y = -.32
    m.tube([(-.95, y, 0), (.95, y, 0)], .045, 6, 'log', end='boss')
    for x in (-.7, .7): m.beam((x, .02, .0), (x, y - .06, .0), .05, .07, 'plate', end='plate'); m.beam((x, .02, -.35), (x, y, -.02), .04, .04, 'plate', caps='')
    for x in (-1., 1.): m.tube([(x * .97, y, 0), (x * 1.04, y, 0), (x * 1.12, y, 0)], [.045, .075, 0], 6, 'plate', caps='', tint=(1.3, 1.0, .45))
    nu, nv = (6, 12) if not L else (2, 4); P = np.zeros((nv + 1, nu + 1, 3)); UV = np.zeros((nv + 1, nu + 1, 2)); T = np.zeros((nv + 1, nu + 1, 3))
    for j in range(nv + 1):
        for i in range(nu + 1):
            u, v = i / nu, j / nv; f = .025 + .07 * v; P[j, i] = (-.8 + 1.6 * u, y - .05 * (v < .02) - f * math.sin(u * 9.4 + v * 1.2) - .06 * v, .05 - 4.6 * v); UV[j, i] = (u, v); T[j, i] = .82 + .18 * math.sin(u * 9.4 + v * 1.2 + .5)
    m.grid(P[::-1], 'banner_ashkeep', UV[::-1], tint=T[::-1].reshape(-1, 3)); return m


GRID = 'Kit grid 4 m. Wall-line axis = X, outer (attacker) side = +Z. Wall/breach/gatehouse/stairs: slot 12 m (x -6..6). Tower: slot 8 m between wall ends (tower centre 4 m beyond a wall end, 10 m from the wall pivot).'
B3 = lambda x0, x1, y0, y1, z0, z1: dict(min=[x0, y0, z0], max=[x1, y1, z1])
ITEMS = dict(
    wall=(wall, dict(group='castle', pivot='ground centre of the 12 m slot', slot=12, walkway=dict(y=8.0, z=[-1.5, 1.5], x=[-6, 6]), collision=dict(type='box', boxes=[B3(-6, 6, 0, 8, -1.5, 2.3), B3(-6, 6, 8, 9.2, 1.5, 2.2)]), notes='solid; outer face z=+2.0, talus to z=+2.62, parapet 1.0 m + merlons to y=10, inner face z=-1.5')),
    wall_breach=(breach, dict(group='castle', pivot='same as wall', slot=12, collision=dict(type='heightfield+boxes', boxes=[B3(-6, -4.1, 0, 6.5, -1.5, 2.3), B3(4.1, 6, 0, 6.5, -1.5, 2.3), B3(-4.1, -2.4, 0, 3, -1.5, 2.3), B3(2.4, 4.1, 0, 3, -1.5, 2.3)]),
                              ramp=dict(lane_x=[-1.8, 1.8], profile_z_y=[[6.2, 0], [5.4, .12], [1.4, 1.5], [.2, 1.6], [-1.0, 1.5], [-5.8, .12], [-6.6, 0]]), notes='climb lane through the middle, saddle 1.6 m, about 18 degrees')),
    tower=(tower, dict(group='castle', pivot='ground centre of the round tower', slot=8, door_dirs=['-x', '-z'], walkway=dict(y=8.0), platform=dict(y=12.0, radius=4.2), collision=dict(type='cylinder', radius=4.8, height=12), notes='corner tower: doors at walkway level face -X and -Z, ground door between them; platform y=12, merlons to y=14')),
    tower_mid=(tower_mid, dict(group='castle', pivot='ground centre of the round tower', slot=8, door_dirs=['-x', '+x'], walkway=dict(y=8.0), platform=dict(y=12.0, radius=4.2), collision=dict(type='cylinder', radius=4.8, height=12), notes='in-line tower: doors face -X and +X, ground door faces -Z')),
    tower_roof=(tower_roof, dict(group='castle', pivot='same as tower (place with the identical transform)', collision=dict(type='none'), notes='optional conical roof for tower / tower_mid, eaves y=14.15, tip y=21.7')),
    gatehouse=(gatehouse, dict(group='castle', pivot='same as wall', slot=12, archway=dict(width=5.0, height=5.5, spring=3.0, z=[-1.5, 2.6]), walkway=dict(y=8.0, z=[-1.2, 1.5], x=[-6, 6]), door_offset=[0, 0, .6], portcullis_offset=[0, 0, 2.1], banner_points=[[-4.22, 10.6, 4.95], [4.22, 10.6, 4.95]],
                               collision=dict(type='boxes', boxes=[B3(-6, -2.5, 0, 8, -1.5, 2.6), B3(2.5, 6, 0, 8, -1.5, 2.6), B3(-6, 6, 5.5, 8, -1.5, 2.6), B3(-6.1, -2.5, 0, 12, 1.3, 5), B3(2.5, 6.1, 0, 12, 1.3, 5)]), notes='archway 5 x 5.5 m (semicircle from y=3); turrets project to z=+5.2')),
    gate_door=(gate_door, dict(group='castle', pivot='ground centre of the closed gate; place at gatehouse + (0,0,0.6)', collision=dict(type='box', boxes=[B3(-2.5, 2.5, 0, 5.5, -.35, .2)]))),
    gate_door_broken=(gate_broken, dict(group='castle', pivot='same as gate_door', collision=dict(type='none'))),
    gate_portcullis=(portcullis, dict(group='castle', pivot='ground centre; place at gatehouse + (0,0,2.1), raise by +y to open', collision=dict(type='box', boxes=[B3(-2.5, 2.5, 0, 5.5, -.1, .1)]))),
    wall_stairs=(stairs, dict(group='castle', pivot='same as wall (place with the identical transform)', slot=12, ramp=dict(z=[-3.7, -1.5], x_y=[[-5.6, 0], [4.4, 8], [6, 8]]), collision=dict(type='ramp'), notes='rises towards +X along the inner face, 32 steps of 0.25 m, landing x 4.4..6 level with the walkway')),
    keep=(keep, dict(group='castle', pivot='ground centre', collision=dict(type='boxes', boxes=[B3(-9.6, 9.6, 0, 16, -9.6, 9.6), B3(-10.9, 10.9, 0, 20, -10.9, 10.9)]), notes='door and steps on +Z')),
    banner_wall=(banner_wall, dict(group='castle', pivot='top centre of the bracket against the wall', collision=dict(type='none'), cloth_material='banner_ashkeep', notes='cloth uses a 0-1 UV, swap the map for any banner_<faction>.webp')),
)
TEXSET = dict(rubble=dict(base=1024, normal=512), stone=dict(q=77, nq=70), trim=dict(normal=512), banner_ashkeep=dict(basefile=f'{TEX}/banner_ashkeep.png', alpha=True, normal=0, orm=0, q=72, double=True, clamp=True))
if __name__ == '__main__': build('castle', ITEMS, TEXSET, sys.argv[1:] or None)
