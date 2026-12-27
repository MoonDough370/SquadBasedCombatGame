"""Village buildings: timber frame, plaster, thatch and slate."""
import sys
from siege import *


def shutters(m, w, h, L, tint=(1, 1, 1)):
    for sx in (-1, 1):
        a = math.radians(24 + m.g.uniform(-12, 14)); r = V3(sx * math.cos(a), -math.sin(a), 0); c = V3(sx * (w / 2 + .03), -.05, h / 2) + r * w * .25; 
        if sx > 0: m.cell(c, r, (0, 0, 1), w * .5, h, 'shutter', crop=(0, 0, .5, 1), tint=tint); m.cell(c + [0, .015, 0], -r, (0, 0, 1), w * .5, h, 'shutter', crop=(0, 0, .5, 1), tint=np.array(tint) * .7)
        else: m.cell(c, -r, (0, 0, 1), w * .5, h, 'shutter', crop=(0, 0, .5, 1), tint=tint); m.cell(c + [0, .015, 0], r, (0, 0, 1), w * .5, h, 'shutter', crop=(0, 0, .5, 1), tint=np.array(tint) * .7)


def cwindow(m, x, z, w=.75, h=.95, L=0, sh=True, col=(1, 1, 1)):
    """Cottage window at wall-local (x, z)."""
    with face(m, (x, 0, z)):
        m.cell((0, -.02, h / 2), (1, 0, 0), (0, 0, 1), w, h, 'window'); 
        for sx in (-1, 1) if not L else (): m.beam((sx * w / 2, -.04, 0), (sx * w / 2, -.04, h), .09, .1, 'board', up=(0, -1, 0), caps='')
        m.beam((-w / 2 - .1, -.05, h + .04), (w / 2 + .1, -.05, h + .04), .12, .11, 'beamB', caps='ab'); m.beam((-w / 2 - .12, -.08, -.04), (w / 2 + .12, -.08, -.04), .18, .08, 'beamB', caps='ab')
        if sh: shutters(m, w, h, L, col)


def cdoor(m, x, w=1.0, h=2.0, L=0, z=0.):
    with face(m, (x, 0, z)):
        vboards(m, -w / 2, w / 2, lambda q: h, -.02, 5 if not L else 1, tint=.8)
        for sx in (-1, 1): m.beam((sx * (w / 2 + .05), -.05, 0), (sx * (w / 2 + .05), -.05, h), .13, .14, 'beamA', up=(0, -1, 0), caps='')
        m.beam((-w / 2 - .2, -.06, h + .07), (w / 2 + .2, -.06, h + .07), .15, .16, 'beamA')
        if not L:
            for q in (.35, 1.55): m.beam((-w / 2, -.04, q), (w * .35, -.04, q), .02, .08, 'band', caps='', jit=0)
            m.chipbox((0, -.28, .04 - z * .5), (w + .4, .5, .1 + z), chips=2, uv='block')


def timberwall(m, length, h, L=0, bays=4, avoid=(), brace=True, mid=True, tw=.17, mat='plaster', tint=(1, 1, 1), open_=()):
    """Plaster infill with a projecting oak frame. Local x 0..length, z 0..h. avoid = [(x0, x1, z0, z1)] openings."""
    nu, nz = (max(2, round(length / 1.1)), 3) if not L else (max(1, round(length / 3)), 1); P = np.array([[[x, 0, z] for x in np.linspace(0, length, nu + 1)] for z in np.linspace(0, h, nz + 1)]); P[1:-1, 1:-1, 1] += m.g.uniform(-.03, .03, P[1:-1, 1:-1, 1].shape); off = m.g.random(2)
    m.grid(P, mat, np.stack([P[..., 0] / SCALE[mat] + off[0], -P[..., 2] / SCALE[mat] + off[1]], -1), tint=tint); d = .1; st = dict(sides='tfk', caps='')
    X = np.linspace(0, length, bays + 1); B = lambda a, b, w=tw, s='beamA': m.beam((a[0], -.02, a[1]), (b[0], -.02, b[1]), w, d, s, up=(0, -1, 0), jit=.012, segs=1, **st)
    B((0, h - .08), (length, h - .08), tw + .03); B((0, .08), (length, .08), tw + .03)
    free = lambda x0, x1, z0, z1: all(x1 < a or x0 > b or z1 < c or z0 > e for a, b, c, e in avoid)
    for i, x in enumerate(X):
        if L and 0 < i < bays and i % 2: continue
        if free(x - .05, x + .05, .3, h - .3): B((min(max(x, tw / 2), length - tw / 2), .1), (min(max(x, tw / 2), length - tw / 2) + m.g.uniform(-.03, .03), h - .1))
    if L: return
    for i in range(bays):
        a, b = X[i], X[i + 1]
        if mid and free(a + .1, b - .1, h * .5 - .1, h * .5 + .1): B((a, h * .5), (b, h * .5 + m.g.uniform(-.03, .03)), tw * .8, 'beamB')
        if brace and i in (0, bays - 1) and free(a, b, .2, h * .9): 
            if i == 0: B((a + .08, h * .95), (b - .05, .15), tw * .85, 'beamB')
            else: B((a + .05, .15), (b - .08, h * .95), tw * .85, 'beamB')


def gable(m, w, rh, L=0, mat='plaster', timber=True, boards_=False):
    """Triangle on top of a wall, local x 0..w."""
    n = 6 if not L else 2; X = np.linspace(0, w, n + 1); hz = lambda x: rh * (1 - abs(x / w * 2 - 1)); P = np.array([[[x, 0, hz(x) * k / 2] for x in X] for k in range(3)] if not L else [[[x, 0, hz(x) * k] for x in X] for k in range(2)])
    if boards_:
        for i in range(n * 2 if not L else 2): a, b = w * i / (n * 2 if not L else 2), w * (i + 1) / (n * 2 if not L else 2); vboards(m, a, b, hz, 0, 2 if not L else 1, tint=.95)
    else: m.grid(P, mat, np.stack([P[..., 0] / SCALE[mat], -P[..., 2] / SCALE[mat]], -1))
    if timber and not L:
        st = dict(sides='tfk', caps='', up=(0, -1, 0)); m.beam((w / 2, -.02, 0), (w / 2, -.02, rh - .1), .17, .1, 'beamA', **st); m.beam((w * .24, -.02, rh * .48), (w * .76, -.02, rh * .48), .15, .1, 'beamB', **st); m.beam((w * .5, -.02, .1), (w * .25, -.02, rh * .46), .13, .1, 'beamB', **st); m.beam((w * .5, -.02, .1), (w * .75, -.02, rh * .46), .13, .1, 'beamB', **st)


def groof(m, c, lx, dy, z, rh, L, mat='thatch', over=.45, gover=.4, th=None, sag=.12, nu=6, nv=4, tint=(1, 1, 1), bump=True):
    """Gabled roof, ridge along x, centred on c (x, y)."""
    th = th or (.32 if mat == 'thatch' else .13); cx, cy = c; sl = rh / (dy / 2); y1 = dy / 2 + over; ze = z - over * sl; X = lx / 2 + gover; zr = z + rh; cv = -.10 if mat == 'thatch' else .06
    if L: nu, nv = 2, 2 if mat == 'thatch' else 1
    p = lambda x, y, q: (cx + x, cy + y, q); m.roof(p(-X, -y1, ze), p(X, -y1, ze), p(X, 0, zr), p(-X, 0, zr), mat, th, sag, nu, nv, .05 if bump else .02, cv, tint=tint); m.roof(p(X, y1, ze), p(-X, y1, ze), p(-X, 0, zr), p(X, 0, zr), mat, th, sag, nu, nv, .05 if bump else .02, cv, tint=np.array(tint) * .96)
    xs = np.linspace(-X - .02, X + .02, nu + 1); zz = lambda x: zr - sag * math.sin(math.pi * np.clip((x + X) / (2 * X), 0, 1))
    if mat == 'thatch':   # rounded, stitched ridge roll
        q = th * 1.55; pr = [(-1.25, -.55), (-.7, .55), (0, .92), (.7, .55), (1.25, -.55)]; P = np.array([[p(x, -a * q * 1.05, zz(x) + th * .62 + b * q * .62) for x in xs] for a, b in pr][::-1]) if False else np.array([[p(x, a * q * 1.05, zz(x) + th * .62 + b * q * .62) for x in xs] for a, b in pr]); UV = np.array([[[xs[i] / 3, -.10 - .07 * abs(j - 2)] for i in range(nu + 1)] for j in range(5)]); m.grid(P, 'thatch', UV, tint=np.array(tint) * 1.0, angle=70)
        for e, sg in ((0, -1), (-1, 1)): Q = P[:, e]; m.polys(Q, [tuple(range(5))[::-1] if sg > 0 else tuple(range(5))] if False else [tuple(range(5)) if sg < 0 else tuple(range(5))[::-1]], 'thatch', tint=(.7, .66, .6))
        if not L:
            for x in np.linspace(-X * .85, X * .85, max(3, int(X * 1.7))): m.beam(p(x - .16, -q * 1.0, zz(x) + th * .75), p(x + .16, 0, zz(x) + th * 1.35 + .10), .035, .035, 'board', caps=''); m.beam(p(x + .16, -q * 1.0, zz(x) + th * .75), p(x - .16, 0, zz(x) + th * 1.35 + .10), .035, .035, 'board', caps='')
    else: m.tube([p(x, 0, zz(x) + th) for x in xs], .12, 6 if not L else 4, 'plate' if mat == 'slate' else 'log', caps='ab', end='plate', tint=(.72, .72, .74))
    # barge boards
    if not L:
        for sx in (-1, 1):
            for sy in (-1, 1): m.beam(p(sx * (X - .06), sy * (y1 - .02), ze + .02), p(sx * (X - .06), 0, zr - .03), .09, .2, 'beamA', caps='a', up=(0, 0, 1))
            if mat != 'thatch': m.tube([p(sx * X, 0, zr), p(sx * X, 0, zr + .55)], [.06, 0], 5, 'log', caps='')


def chimney(m, c, z0, z1, s=.85, L=0, mat='rubble'):
    x, y = c; m.chipbox((x, y, (z0 + z1) / 2), (s, s * .85, z1 - z0), mat, chips=0, uv='world', taper=.86, jit=.0); m.chipbox((x, y, z1 + .06), (s * 1.02, s * .9, .2), 'stone', chips=2, uv='block') ; m.box((x, y, z1 + .17), (s * .55, s * .45, .02), 'trim', uv='world', tint=(.03, .03, .03))
    if not L:
        for sx in (-1, 1): m.chipbox((x + sx * s * .33, y, z1 + .24), (.18, s * .7, .18), 'stone', chips=1)
        m.chipbox((x, y, z1 + .36), (s * 1.0, s * .85, .08), 'stone', chips=1)


def plinth(m, x0, x1, y0, y1, h, L, out=.10):
    """Field-stone footing."""
    m.push(t=((x0 + x1) / 2, (y0 + y1) / 2, 0)); hx, hy = (x1 - x0) / 2 + out, (y1 - y0) / 2 + out
    for th, half, dist in ((-90, hx, hy), (90, hx, hy), (0, hy, hx), (180, hy, hx)):
        with face(m, (0, 0, 0), th): wallgrid(m, -half, half, [(-dist - .06, 0), (-dist, h)], max(3, round(half * 1.4)) if not L else 1, 'rubble', nmid=1, disp=.05)
    m.polys([(-hx, -hy, h), (hx, -hy, h), (hx, hy, h), (-hx, hy, h)], [(0, 1, 2, 3)], 'rubble', tint=(.8, .8, .75)); m.pop()


def four(m, x0, x1, y0, y1, z):
    """Yields (theta, length) with local x running 0..length along each wall face."""
    for th, o, ln in ((-90, (x0, y0, z), x1 - x0), (0, (x1, y0, z), y1 - y0), (90, (x1, y1, z), x1 - x0), (180, (x0, y1, z), y1 - y0)):
        with face(m, o, th): yield th, ln


SHC = [(1, 1, 1), (.55, .75, .62), (.85, .45, .38)]


def house_a(name, L):
    """Thatched long-house cottage."""
    m = Model(name, 61, grime=(1.1, .5), ao=(2.0, .32)); X, Y, h, rh = 4.0, 2.7, 2.55, 2.75; z = .5; plinth(m, -X, X, -Y, Y, z, L)
    for th, ln in four(m, -X, X, -Y, Y, z):
        if th == -90: timberwall(m, ln, h, L, 5, [(1.5, 2.8, .7, 2.0), (3.5, 4.8, 0, 2.2), (5.5, 6.7, .7, 2.0)], brace=True); cwindow(m, 2.15, .85, L=L); cwindow(m, 6.1, .85, L=L); cdoor(m, 4.15, 1.05, 2.05, L, z=0)
        elif th == 90: timberwall(m, ln, h, L, 5, [(5.4, 6.8, .7, 2.0)]); cwindow(m, 6.1, .85, L=L)
        else: timberwall(m, ln, h, L, 3, [(2.0, 3.4, .7, 2.0)]); cwindow(m, 2.7, .85, L=L); m.push(t=(0, 0, h)); gable(m, ln, rh, L); m.pop()
    groof(m, (0, 0), 2 * X, 2 * Y, z + h, rh, L, 'thatch', .6, .5, nu=7, nv=4); chimney(m, (2.2, .9), 3.6, 7.1, .95, L)
    if not L:
        with face(m, (0, -Y, 0)):
            for i in range(2): m.chipbox((.15, -.55 - .3 * i, .33 - .22 * i), (1.5 - .1 * i, .5, .36), chips=2, uv='block')
        m.push(t=(-3.2, -3.15, 0)); 
        for i, (x, zz) in enumerate(((-.3, .13), (0, .13), (.3, .13), (-.15, .37), (.15, .37))): m.tube([(x, -.3, zz), (x, .3, zz)], .13, 6, 'bark')
        m.pop()
    return m


def house_b(name, L):
    """Two-storey jettied merchant's house, slate roof."""
    m = Model(name, 62, grime=(1.2, .5), ao=(2.2, .3)); X, Y = 3.1, 3.0; h0, h1, rh = 2.9, 2.6, 3.6; j = .42
    for th, ln in four(m, -X, X, -Y, Y, 0):   # stone ground floor
        m.push(t=(ln / 2, 0, 0)); wallgrid(m, -ln / 2, ln / 2, [(-.05, 0), (0, .8), (0, h0)], 5 if not L else 2, 'rubble', nmid=2 if not L else 1, disp=.04)
        if th == -90:
            with face(m, (-1.2, 0, 0)): door(m, 1.15, 2.25, L)
            with face(m, (1.25, 0, 1.0)): window(m, 1.0, 1.25, L, pointed=0., n=4, fine=False)
        elif th == 0:
            with face(m, (0, 0, 1.0)): window(m, .8, 1.2, L, pointed=0., n=4, fine=False)
        m.pop()
    x, y = X + j * .6, Y + j
    for th, ln in four(m, -x, x, -y, y, h0 + .16):
        fr = th in (-90, 90)
        if fr: timberwall(m, ln, h1, L, 4, [(1.0, 2.3, .6, 2.0), (4.3, 5.7, .6, 2.0)] if th == -90 else [(2.6, 4.0, .6, 2.0)]); [cwindow(m, q, .8, .85, 1.1, L=L, col=SHC[1]) for q in ((1.68, ln - 1.68) if th == -90 else (ln / 2,))]
        else: timberwall(m, ln, h1, L, 4, [(2.6, 4.2, .6, 2.0)] if th == 0 else ()); (cwindow(m, ln / 2, .8, .85, 1.1, L=L, col=SHC[1]) if th == 0 else None)
        if fr: m.push(t=(0, 0, h1)); gable(m, ln, rh, L); (cwindow(m, ln / 2, .55, .7, .9, L=L, sh=False) if th == -90 else None); m.pop()
    m.polys([(-x, -y, h0 + .16), (x, -y, h0 + .16), (x, y, h0 + .16), (-x, y, h0 + .16)], [(3, 2, 1, 0)], 'trim', tint=(.25, .2, .16))
    for i in range(7 if not L else 3): q = -X + .1 + (2 * X - .2) * i / (6 if not L else 2); m.beam((q, -y - .12, h0 + .06), (q, -Y + .5, h0 + .06), .18, .2, 'beamB', caps='a'); 
    if not L:
        for q in (-X + .1, X - .1): m.beam((q, -Y - .02, h0 - .75), (q, -y + .02, h0 - .05), .15, .15, 'beamA', caps='')
        m.beam((.55, -y - .05, 4.3), (.55, -y - 1.1, 4.35), .08, .1, 'beamA') if False else None
    # roof with ridge along y: build rotated
    m.push(rotz(math.pi / 2)); groof(m, (0, 0), 2 * y, 2 * x, h0 + h1 + .16, rh, L, 'slate', .45, .4, nu=6, nv=4, sag=.10, bump=False); m.pop(); chimney(m, (1.9, 1.3), 6.0, 10.2, .85, L)
    if not L:   # hanging trade sign
        m.beam((-2.7, -y, 3.55), (-2.7, -y - 1.0, 3.6), .07, .09, 'plate', end='plate'); m.prism([(-.32, -.28), (.32, -.28), (.32, .28), (-.32, .28)], (-2.66, -y - .55, 3.12), (0, 1, 0), (0, 0, 1), .07, 'trim', uv='world', off=(0, .1)); m.cell((-2.655, -y - .55, 3.12), (0, 1, 0), (0, 0, 1), .4, .4, 'boss', tint=(1, .8, .4)); m.cell((-2.735, -y - .55, 3.12), (0, -1, 0), (0, 0, 1), .4, .4, 'boss', tint=(1, .8, .4))
        for q in (-.25, .25): rope(m, [(-2.7, -y - .55 + q, 3.4), (-2.7, -y - .55 + q, 3.56)], .012)
    return m


def house_c(name, L):
    """L-shaped farmhouse: stone wing + thatched timber wing + lean-to."""
    m = Model(name, 63, grime=(1.1, .5), ao=(2.0, .32)); X, Y, h, rh = 4.4, 2.4, 2.5, 2.5
    for th, ln in four(m, -X, X, 0, 2 * Y, 0):
        m.push(t=(ln / 2, 0, 0)); wallgrid(m, -ln / 2, ln / 2, [(-.06, 0), (0, h)], round(ln * .8) if not L else 2, 'rubble', nmid=3 if not L else 1, disp=.05)
        if th in (0, 180):
            m.push(t=(-ln / 2, 0, h)); gable(m, ln, rh, L, mat='plaster'); m.pop(); 
            with face(m, (0, 0, .95)): window(m, .7, 1.05, L, pointed=0., n=4, fine=False)
        elif th == 90:
            for q in (-2.4, 1.6):
                with face(m, (q, 0, .95)): window(m, .75, 1.1, L, pointed=0., n=4, fine=False)
        else:
            with face(m, (-.9, 0, 0)): door(m, 1.1, 2.15, L)
            with face(m, (-3.0, 0, .95)): window(m, .75, 1.1, L, pointed=0., n=4, fine=False)
        m.pop()
    groof(m, (0, Y), 2 * X, 2 * Y, h, rh, L, 'thatch', .55, .5, nu=7, nv=4)
    # front timber wing (x 0.6..4.2), ridge along y
    x0, x1, y0 = .7, 4.3, -3.4; w = x1 - x0; plinth(m, x0, x1, y0, 0.2, .4, L, .08)
    for th, ln in four(m, x0, x1, y0, 0.2, .4):
        if th == 90: continue
        timberwall(m, ln, 2.2, L, 3 if th == -90 else 3, [(1.1, 2.5, .5, 1.9)] if th == -90 else ([(.9, 2.2, 0, 2.2)] if th == 180 else ())); 
        if th == -90: cwindow(m, ln / 2, .7, .9, .95, L=L, col=SHC[2]); m.push(t=(0, 0, 2.2)); gable(m, ln, 1.95, L); m.pop()
        elif th == 0 : cwindow(m, ln / 2, .7, .75, .9, L=L, col=SHC[2])
        else: cdoor(m, 1.55, .95, 1.85, L)
    m.push(rotz(math.pi / 2), ((x0 + x1) / 2, -.75, 0)); groof(m, (0, 0), 5.3, w, 2.6, 1.95, L, 'thatch', .5, .45, th=.28, nu=5, nv=3); m.pop(); chimney(m, (-3.1, Y + .4), 3.0, 6.6, .95, L)
    # lean-to woodshed on the left gable
    a = (-X - 1.7, .5, 1.55); m.roof((-X - 1.75, 3.6, 1.6), (-X - 1.75, .4, 1.6), (-X + .02, .4, 2.35), (-X + .02, 3.6, 2.35), 'slate', .1, .04, 3 if not L else 1, 2 if not L else 1, .02)
    for q in (.55, 2.0, 3.45): m.beam((-X - 1.55, q, 0), (-X - 1.55, q, 1.65), .13, .13, 'beamA', caps='')
    if not L:
        for r_ in range(3):
            for i in range(6 - r_): m.tube([(-X - .95, .85 + (i + r_ * .5) * .27, .14 + r_ * .235), (-X - .15, .85 + (i + r_ * .5) * .27, .14 + r_ * .235)], .125, 5, 'bark', caps='a')
    return m


def barn(name, L):
    m = Model(name, 64, grime=(1.4, .5), ao=(2.4, .3)); X, Y, h, rh = 5.4, 3.6, 3.3, 3.6; z = .55; plinth(m, -X, X, -Y, Y, z, L, .12)
    for th, ln in four(m, -X, X, -Y, Y, z):
        nb = round(ln / .42) if not L else 3; fr = th in (-90, 90)
        if fr:
            a, b = ln / 2 - 1.5, ln / 2 + 1.5
            for x0, x1 in ((0, a), (b, ln)) if th == -90 else ((0, ln),): vboards(m, x0, x1, lambda q: h, 0, max(1, round((x1 - x0) / .42)) if not L else 1, tint=.95) if not L else m.panel((x0, 0, 0), (0, 0, h), (x0 - x1, 0, 0), flip=False) if False else m.panel((x1, 0, 0), (0, 0, h), (x0 - x1, 0, 0))
            if not L: m.panel((ln - .05, .10, -.5), (0, 0, h + .5), (.1 - ln, 0, 0), tint=(.10, .09, .08))   # dark interior behind the gaps
            if th == -90:   # double doors
                vboards(m, a, b, lambda q: h - .35, -.02, 8 if not L else 2, bot=-.45, tint=.78); m.beam((a - .1, -.08, h - .25), (b + .1, -.08, h - .25), .2, .26, 'beamA')
                for q in (a - .08, b + .08): m.beam((q, -.07, -z), (q, -.07, h), .2, .2, 'beamA', up=(0, -1, 0), caps='')
                for s0, s1 in ((a, ln / 2 - .03), (ln / 2 + .03, b)) if not L else ():
                    for q in (-.25, 1.2, 2.7): m.beam((s0, -.06, q), (s1, -.06, q), .06, .16, 'board')
                    m.beam((s0, -.055, -.2), (s1, -.055, 1.15), .05, .14, 'board', up=(0, 0, 1)); m.beam((s0, -.055, 2.65), (s1, -.055, 1.25), .05, .14, 'board')
        elif not L: vboards(m, 0, ln, lambda q: h, 0, nb, tint=.95); m.panel((ln - .05, .10, 0), (0, 0, h), (.1 - ln, 0, 0), tint=(.10, .09, .08))
        else: m.panel((ln, 0, 0), (0, 0, h), (-ln, 0, 0))
        for i in range(5 if fr else 4): 
            q = ln * i / (4 if fr else 3)
            if not (th == -90 and 1.6 < i < 2.4) and not (L and 0 < i < (4 if fr else 3)): m.beam((min(max(q, .1), ln - .1), -.05, 0), (min(max(q, .1), ln - .1), -.05, h), .2, .12, 'beamA', up=(0, -1, 0), caps='')
        m.beam((0, -.06, h - .1), (ln, -.06, h - .1), .14, .22, 'beamA'); m.beam((0, -.06, .1), (ln if th != -90 else ln / 2 - 1.5, -.06, .1), .14, .22, 'beamA') if not L else None
        if not fr:
            m.push(t=(0, 0, h)); gable(m, ln, rh, L, timber=False, boards_=True); m.beam((ln * .27, -.05, rh * .5), (ln * .73, -.05, rh * .5), .1, .18, 'beamB')
            if th == 0: vboards(m, ln / 2 - .6, ln / 2 + .6, lambda q: 1.55, -.05, 4 if not L else 1, bot=.15, tint=.7); m.beam((ln / 2, 0, rh - .45), (ln / 2, -1.2, rh - .40), .14, .16, 'beamA'); rope(m, [(ln / 2, -1.05, rh - .45), (ln / 2, -1.05, .4)], .02, L)
            m.pop()
    groof(m, (0, 0), 2 * X, 2 * Y, z + h, rh, L, 'thatch', .7, .6, th=.36, nu=8, nv=4, sag=.22, tint=(.92, .92, .9))
    if not L:
        for i in range(4): m.rock((-1.6 + m.g.uniform(-.3, 3.2), -Y - .7 + m.g.uniform(-.3, .3), .05), (.9, .6, .3), 'thatch', n=9, tint=(1, .95, .8))
    return m


def windmill(name, L):
    m = Model(name, 65, grime=(1.6, .5), ao=(2.4, .32)); n = 12 if not L else 8; H = 9.0; R0, R1 = 3.1, 2.05; rz = lambda z: R0 + (R1 - R0) * z / H
    m.lathe([(rz(0) + .22, 0), (rz(1.2) + .12, 1.2), (rz(2.4) + .02, 2.4)], n, 'rubble', noise=.04, angle=20); m.lathe([(rz(z), z) for z in ((2.4, 4.0, 5.6, 7.2, H) if not L else (2.4, 5.6, H))], n, 'plaster', noise=.02, angle=20); m.lathe([(rz(2.4) + .1, 2.3), (rz(2.4) + .12, 2.5), (rz(2.5), 2.56)], n, 'trim', strip='beamB'); m.lathe([(rz(H) + .02, H - .3), (rz(H) + .12, H - .22), (rz(H) + .12, H)], n, 'trim', strip='beamB')
    for i in range(n):   # corner posts
        a = 2 * math.pi * (i + .5) / n; c, s = math.cos(a), math.sin(a)
        if not L and i % 2 == 0: m.beam((c * rz(2.5), s * rz(2.5), 2.5), (c * rz(H), s * rz(H), H), .17, .15, 'beamA', up=(c, s, 0), caps='', sides='tfk')
    r = math.cos(math.pi / n); 
    with face(m, (0, -(rz(1) + .13) * r, 0), -90): door(m, 1.15, 2.2, L)
    for th, z in ((-90, 4.3), (0, 3.4), (180, 5.6), (90, 4.3), (-90, 6.6)):
        t = math.radians(th); q = rz(z + .5) * r
        with face(m, (math.cos(t) * q, math.sin(t) * q, 0), th): m.push(rotx(math.atan((R0 - R1) / H)), (0, -.09, z)); cwindow(m, 0, 0, .7, .9, L, sh=z < 6); m.pop()
    # cap: boat-shaped, slate, turned to the front
    m.lathe([(2.5, H + .05), (2.42, H + .75), (1.85, H + 1.75), (.95, H + 2.4), (.03, H + 2.65)] if not L else [(2.5, H + .05), (1.9, H + 1.7), (.03, H + 2.65)], n, 'slate', angle=40); m.lathe([(.05, H + .06), (2.5, H + .05)], n, 'trim', strip='planks', tint=(.5, .45, .4)); m.lathe([(2.5, H - .08), (2.54, H + .08)], n, 'trim', strip='board1'); m.tube([(0, 0, H + 2.6), (0, 0, H + 3.3)], [.07, .02], 5, 'plate', caps='')
    hub = V3(0, -3.05, H + .95); m.beam((0, -1.5, H + .85), (0, -2.9, H + .95), .34, .34, 'beamA'); m.box((0, -2.05, H + .85), (1.0, 1.0, 1.0), 'trim', uv='world', tint=(.8, .7, .6)) if L else m.boards((-.55, -2.6, H + .3), (0, 0, 1.15), (1.1, 0, 0), .06, .22, sides='bfk', jit=.02)
    s = m.child('sails', hub); s.tube([hub + [0, .35, 0], hub - [0, .22, 0]], .24, 8 if not L else 5, 'plate', end='boss')
    for k in range(4):
        a = k * math.pi / 2 + .35; d = V3(math.cos(a), 0, math.sin(a)); e = V3(-math.sin(a), -.10, math.cos(a)); o = hub - V3(0, .10, 0); s.beam(o, o + d * 5.9, .17, .15, 'beamA', up=(0, -1, 0), taper=.6, caps='b'); w = 1.35
        if not L:
            for i in range(9): t = 1.3 + i * .55; s.beam(o + d * t - e * .25, o + d * t + e * w, .045, .05, 'board', up=(0, -1, 0), caps='')
            for q in (.68, w): s.beam(o + d * 1.25 + e * q, o + d * 5.75 + e * q, .05, .05, 'board', up=(0, -1, 0), caps='')
        P = np.array([[o + d * (1.3 + 4.4 * i / (4 if not L else 2)) + e * (w * j / (2 if not L else 1)) + V3(0, -.03 + .14 * math.sin(math.pi * j / (2 if not L else 1)) * (.4 + .6 * math.sin(i * 1.9)) * -1, 0) for i in range(5 if not L else 3)] for j in range(3 if not L else 2)]); hides(s, P, strip='canvas', tint=(.86, .80, .68))
    if not L:   # tail pole + steps + sacks
        m.beam((0, 2.2, H + .2), (0, 4.6, 1.2), .16, .18, 'beamB'); m.beam((-.5, 2.35, H + .1), (-.1, 4.3, 1.8), .09, .1, 'beamB'); m.beam((.5, 2.35, H + .1), (.1, 4.3, 1.8), .09, .1, 'beamB')
        for i, (x, y, a) in enumerate(((1.5, -3.35, .3), (2.0, -3.0, 1.2), (1.75, -3.6, 2.0))):
            from props import sack; sack(m, V3(x, y, 0), a, 0)
        m.push(rotx(math.radians(78)), (-1.9, -3.25, .72)); m.lathe([(.18, -.09), (.72, -.09), (.72, .09), (.18, .09)][::1], 12, 'rubble', urep=1); m.pop()
    return m


def chapel(name, L):
    m = Model(name, 66, grime=(1.4, .55), ao=(2.4, .3)); g = m.g; X, Y0, Y1, h, rh = 2.9, -3.2, 5.6, 4.0, 3.4; hw = X
    for th, ln in four(m, -X, X, Y0, Y1, 0):
        m.push(t=(ln / 2, 0, 0)); wallgrid(m, -ln / 2, ln / 2, [(-.14, 0), (0, .9)], round(ln * .7) if not L else 2, 'rubble', disp=.04); wallgrid(m, -ln / 2, ln / 2, [(0, .9), (0, h)], round(ln * .7) if not L else 2, 'stone', nmid=2 if not L else 1, disp=.03)
        band(m, -ln / 2, ln / 2, .95, .18, .1, L=L, seg=2.5)
        if th in (0, 180):
            for q in (-2.9, 0, 2.9):
                with face(m, (q, 0, 1.35)): window(m, .85, 2.1, L, pointed=.7, n=6, fine=False)
            for q in (-ln / 2 + .2, -1.45, 1.45, ln / 2 - .2):
                with face(m, (q, 0, 0)):
                    for (d0, z0), (d1, z1) in zip(((-.95, 0), (-.8, 1.0), (-.6, 2.4)), ((-.8, 1.0), (-.6, 2.4), (0, 3.5))): m.polys([(-.28, 0, z0), (.28, 0, z0), (.28, d0, z0), (-.28, d0, z0), (-.28, 0, z1), (.28, 0, z1), (.28, d1, z1), (-.28, d1, z1)], [(3, 2, 6, 7), (2, 1, 5, 6), (0, 3, 7, 4)], 'stone', tint=ST(g, .98, 1.08))
        else: m.push(t=(-ln / 2, 0, h)); gable(m, ln, rh, L, mat='stone', timber=False); m.pop()
        if th == 90:
            with face(m, (0, 0, 1.6)): window(m, 1.5, 3.2, L, pointed=.7, n=8 if not L else 4)
        m.pop()
    m.push(rotz(math.pi / 2), (0, (Y0 + Y1) / 2, 0)); groof(m, (0, 0), Y1 - Y0, 2 * X, h, rh, L, 'slate', .45, .3, nu=5, nv=3, sag=.05, bump=False); m.pop()
    # west tower with porch door and spire
    tw, ty, tz = 1.75, Y0 - 1.2, 9.2
    for th in (-90, 0, 90, 180):
        t = math.radians(th)
        with face(m, (math.cos(t) * tw, ty + math.sin(t) * tw, 0), th):
            wallgrid(m, -tw, tw, [(-.16, 0), (0, .9)], 3 if not L else 1, 'rubble', disp=.03); wallgrid(m, -tw, tw, [(0, .9), (0, tz)], 3 if not L else 1, 'stone', nmid=4 if not L else 1, disp=.03)
            for z in (.95, 4.6, 6.6): band(m, -tw, tw, z, .18, .1, L=L, seg=3)
            band(m, -tw - .1, tw + .1, tz - .05, .3, .2, L=L, seg=2)
            with face(m, (0, 0, 7.0)): window(m, 1.0, 1.75, L, pointed=.7, cell='void', n=6, fine=False); 
            for i in range(4) if not L else (): m.beam((-.5, -.05, 7.2 + .3 * i), (.5, -.05, 7.2 + .3 * i), .05, .16, 'board', caps='', roll=.5)
            if th == -90:
                with face(m, (0, 0, 0)): door(m, 1.4, 2.7, L, pointed=.7, th=.32, n=8)
                with face(m, (0, 0, 3.55)): window(m, .75, .75 , L, pointed=0., n=8, sill=False, fine=False)
            if not L:
                for sx in (-1, 1):
                    for z in np.arange(1.2, 8.8, 1.6): m.chipbox((sx * (tw - .26), -.01, z + .2), (.6, .12, .37), chips=1, tint=ST(g))
    e = tw + .28; A = [(-e, ty - e, tz), (e, ty - e, tz), (e, ty + e, tz), (-e, ty + e, tz)]; ap = (0, ty, 15.2)
    for i in range(4): m.roof(A[i], A[(i + 1) % 4], ap, ap, 'slate', .08, 0, 2 if not L else 1, 4 if not L else 1, .0, curve=.22, under=False)
    m.polys(A, [(3, 2, 1, 0)], 'trim', tint=(.4, .4, .4)); m.tube([(0, ty, 15.0), (0, ty, 16.5)], [.06, .035], 5, 'plate', caps='')
    m.beam((-.36, ty, 16.0), (.36, ty, 16.0), .06, .06, 'plate', end='plate', tint=(1, .8, .4)); m.beam((0, ty, 15.5), (0, ty, 16.6), .06, .06, 'plate', end='plate', tint=(1, .8, .4))
    if not L:
        for i in range(3): m.chipbox((0, ty - tw - .3 - .32 * i, .24 - .09 * i), (2.3 + .3 * i, .5, .2), chips=2, uv='block') if False else m.chipbox((0, ty - tw - .35 - .1 * i, .20 - .07 * i), (2.2 + .4 * i, .7 + .35 * i, .12), chips=1, uv='block')
    return m


V_ = lambda fn, x, y, z, **k: (fn, C(group='village', collision=C(type='box', size=[x, y, z]), **k))
ITEMS = dict(house_a=V_(house_a, 8.4, 5.8, 5.8, notes='door on +Z'), house_b=V_(house_b, 7.4, 9.2, 7.0, notes='door on +Z'), house_c=(house_c, C(group='village', collision=C(type='boxes', boxes=[C(min=[-4.5, 0, -4.9], max=[4.5, 5, 0]), C(min=[.6, 0, -.1], max=[4.4, 4.5, 3.5])]))), barn=V_(barn, 11.2, 7.6, 7.6, notes='doors on +Z'),
             windmill=(windmill, C(group='village', collision=C(type='cylinder', radius=3.3, height=11), notes='sails spin about local Z, faces +Z; sail tips clear the ground by 4 m')), chapel=(chapel, C(group='village', collision=C(type='boxes', boxes=[C(min=[-3.1, 0, -5.7], max=[3.1, 7, 3.3]), C(min=[-1.9, 0, 2.6], max=[1.9, 15, 6.3])]), notes='door on +Z')))
TEXSET = dict(rubble=dict(base=512, normal=512), stone=dict(base=512, normal=512, orm=256), slate=dict(base=512, normal=512, orm=256), thatch=dict(base=1024, normal=512), plaster=dict(base=1024, normal=512, orm=256), fabric=dict(base=512, normal=256, orm=128), trim=dict(normal=512))
if __name__ == '__main__': build('village', ITEMS, TEXSET, sys.argv[1:] or None)
