"""Battlefield props."""
import sys
from siege import *
RED, IVORY = (.46, .030, .028), (.95, .90, .80)


def skull(m, t, R=None, s=1., L=0, tint=(1, 1, 1), tris=150, horns=0):
    if L: q = np.eye(3) if R is None else R; m.rock(np.asarray(t) + q @ (V3(0, 0, .09) * s), np.array([.19, .22, .28]) * s, 'trim', n=12, uv='strip', R=R, tint=tint); return
    def f(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; ax = np.abs(x); e = lambda c, r: np.sqrt(((ax - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2) - 1
        d = np.minimum(e((0, .03, .13), (.095, .12, .10)) * .1, e((0, -.055, .03), (.062, .06, .075)) * .06); d = np.minimum(d, e((.055, -.07, .075), (.03, .035, .02)) * .02); d = np.maximum(d, -e((.038, -.115, .098), (.026, .06, .024)) * .024); return np.maximum(d, -e((0, -.13, .055), (.014, .05, .022)) * .014)
    m.sdf(f, (-.13, -.17, -.07), (.13, .18, .26), .012, tris if not L else max(30, tris // 3), strip='bone', scale=s, R=R, t=t, tint=tint, angle=60, usc=1)
    if horns and not L:
        Rr = np.eye(3) if R is None else R
        for sx in (-1, 1): p = np.array([[sx * .08, .02, .17], [sx * .2, .02, .2], [sx * .29, 0, .29], [sx * .30, -.03, .42]]) * s * horns; m.tube(p @ Rr.T + np.asarray(t), np.array([.034, .03, .02, 0]) * s * horns, 6, 'bone', caps='', usc=2, tint=(.6, .52, .45))


def pennon(m, p, L, col=RED, ln=1.1, h=.5, seed=0):
    n = 6 if not L else 2; P = np.array([[np.asarray(p) + V3(ln * i / n, .10 * math.sin(i * 1.5 + seed) * i / n * 1.4, -h * j * (1 - .85 * i / n) - h * .4 * i / n - .05 * i / n) for i in range(n + 1)] for j in (1, 0)]); hides(m, P, strip='canvas', tint=col)


def tent_human(name, L):
    m = Model(name, 31, grime=(.6, .5), ao=(1.8, .34)); G = 12; R = 2.6; pr = [(R, 2.0), (1.75, 2.72), (.9, 3.55), (.07, 4.75)] if not L else [(R, 2.0), (1.3, 3.1), (.05, 4.75)]
    v0, v1 = m.strip('canvas', 8)
    def gore(a0, a1, prof, col, k, sc=1.):
        ns = 2 if not L else 1; A = np.linspace(a0, a1, ns + 1); mid = (a0 + a1) / 2; P = np.array([[[math.cos(a) * r * (1 - .035 * (1 - abs(a - mid) / (a1 - a0) * 2)), math.sin(a) * r * (1 - .035 * (1 - abs(a - mid) / (a1 - a0) * 2)), z] for a in A] for r, z in prof])
        d = np.r_[0, np.cumsum([np.hypot(prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1]) for i in range(len(prof) - 1)])]; d = d / max(d[-1], 1.3); UV = np.array([[[k * .37 + (i / ns - .5) * .3 * max(prof[j][0] / R, .12), v1 + (v0 - v1) * d[j]] for i in range(ns + 1)] for j in range(len(prof))]); m.grid(P, 'fabric', UV, two=True, tint=col, angle=30)
    for k in range(G):
        a0, a1 = 2 * math.pi * (k - .5) / G - math.pi / 2, 2 * math.pi * (k + .5) / G - math.pi / 2; col = RED if k % 2 else IVORY; gore(a0, a1, pr, col, k)
        # valance: dagged edge
        am = (a0 + a1) / 2; c2 = IVORY if k % 2 else RED; q = lambda a, r, z: (math.cos(a) * r, math.sin(a) * r, z); V = [q(a0, R + .05, 2.02), q(a1, R + .05, 2.02), q(a1, R + .08, 1.72), q(am, R + .05, 1.52), q(a0, R + .08, 1.72)]; U = np.array([[0, v0], [.4, v0], [.4, v0 + .13], [.2, v0 + .2], [0, v0 + .13]]); m.add(V, [(4, 3, 2, 1, 0)[::-1], (4, 3, 2, 1, 0)], [U, U[::-1]], 'fabric', tint=c2)
        if k in (0,): continue
        gore(a0, a1, [(R + .12, 0), (R - .02, 1.98)], col, k + 7)
        if not L: b = q(a0, R + 1.35, .0); m.tube([b, q(a0, R, 2.05)], .014, 3, 'rope', caps=''); m.beam(V3(*b) + V3(0, 0, .22), V3(*b) - V3(0, 0, .02), .05, .05, 'board', caps='a')
    # open door flaps
    for sx in (-1, 1): a = -math.pi / 2 + sx * math.pi / G; e = V3(math.cos(a) * R, math.sin(a) * R, 0); P = np.array([[e * (1 + .04 * (1 - j)) + V3(sx * u * .5, -u * .55 + .08 * math.sin(u * 9), 1.95 * j * (1 - .1 * u)) for u in ((0, .5, 1.) if not L else (0, 1.))] for j in (0, 1)]); hides(m, P if sx > 0 else P[:, ::-1], strip='canvas', tint=RED)
    m.tube([(0, 0, 0), (0, 0, 5.5)], .055, 6 if not L else 4, 'log'); m.rock((0, 0, 5.52), (.2, .2, .22), 'trim', n=10, uv='world', tint=(.9, .62, .2)) if not L else None; pennon(m, (.04, 0, 5.4), L)
    for sx in (-1, 1): m.tube([(sx * .72, -R + .06, 0), (sx * .70, -R + .02, 2.05)], .045, 5, 'log', caps='')
    P = np.array([[[math.cos(a) * r, math.sin(a) * r, .02] for a in np.linspace(0, 2 * math.pi, 13)] for r in (R, .01)]); hides(m, P, tint=(.5, .42, .35)); return m


def tent_small(name, L):
    m = Model(name, 32, grime=(.5, .5), ao=(1.4, .34)); W, D, H = 1.25, 1.6, 1.85; n = 5 if not L else 2; col = (.80, .72, .56)
    for sx in (-1, 1): a, b = (V3(sx * W, -D, 0), V3(sx * W, D, 0)); t0, t1 = V3(0, -D, H), V3(0, D, H); hides(m, drape(a, b, t1, t0, n, 3 if not L else 1, .09, 3, .035) if sx > 0 else drape(b, a, t0, t1, n, 3 if not L else 1, .09, 4, .035), strip='canvas', tint=col)
    P = [(-W, D, 0), (W, D, 0), (0, D, H)]; v0, v1 = m.strip('canvas', 6); U = np.array([[0, v1], [.8, v1], [.4, v0]]); m.add([V3(*p) for p in P], [(0, 1, 2), (2, 1, 0)], [U, U[::-1]], 'fabric', tint=np.array(col) * .85)
    for sx in (-1, 1): V = [V3(sx * W, -D, 0), V3(sx * .62, -D - .16, 0), V3(sx * .1, -D - .05, H * .86), V3(0, -D, H)]; U = np.array([[0, v1], [.2, v1], [.3, v0 + .05], [.35, v0]]); m.add(V, [(0, 1, 2, 3), (3, 2, 1, 0)], [U, U[::-1]], 'fabric', tint=np.array(col) * .92)
    for y in (-D, D): m.tube([(0, y, 0), (0, y, H + .22)], .035, 5 if not L else 3, 'log')
    m.tube([(0, -D, H), (0, D, H)], .03, 4, 'log', caps='')
    if not L:
        for y in (-D, 0, D):
            for sx in (-1, 1): m.beam((sx * (W + .02), y, .16), (sx * (W + .1), y, -.02), .05, .05, 'board', caps='a')
        for y, s_ in ((-D, -1), (D, 1)): rope(m, [(0, y, H + .1), (0, y + s_ * 1.1, 0)], .014)
        m.tube([(-.35, -D - .5, .13), (-.35, D * .1, .13)], .17, 7, 'leather', end='leather', wrap=2, tint=(.8, .75, .7)); m.panel((-.7, -1.4, .03), (0, 2.6, 0), (1.3, 0, 0), 'fur', 'fabric', flip=True) if False else None
    return m


def tent_hide(name, L):
    m = Model(name, 33, grime=(.8, .55), ao=(1.8, .3)); g = m.g; G = 9; R = 2.5; H = 3.5; k = 0; rr = [g.uniform(.94, 1.1) for _ in range(G + 1)]; rr[-1] = rr[0]
    pt = lambda i, t: V3(math.cos(2 * math.pi * i / G - math.pi / 2 - math.pi / G) * (R * rr[i % G] * (1 - t) + .22 * t), math.sin(2 * math.pi * i / G - math.pi / 2 - math.pi / G) * (R * rr[i % G] * (1 - t) + .22 * t), H * t)
    for i in range(G):
        a, b = pt(i, .0), pt(i + 1, .0); c, d = pt(i + 1, .96), pt(i, .96)
        if i == 0: a, b = pt(0, .55), pt(1, .55)
        P = drape(a, b, c, d, 2 if not L else 1, 5 if not L and i else 2, .13, i, .05); hides(m, P, tint=np.array(ST(g, .66, 1.05)) * [1, .93, .86], scale=1.2)
        tp = pt(i, 1.0); e = pt(i, 0); dr = unit(tp - e); m.tube([e - dr * .1 + unit(e * [1, 1, 0]) * .04, e + dr * 2.2, tp + dr * g.uniform(.7, 1.5)], [.065, .055, .035], 5 if not L else 3, 'log', caps='b')
    f = drape(pt(1, .02) * .99, pt(1, .02) + V3(.95, -.55, 0), pt(1, .5) + V3(.6, -.35, 0), pt(1, .55), 3 if not L else 1, 3 if not L else 1, .08, 2, .06); hides(m, f, tint=(.8, .72, .66))
    m.tube([(0, 0, H * .93), (0, 0, H * .97), (0, 0, H * 1.02)], [.28, .29, .26], 8 if not L else 5, 'rope', caps='', wrap=4)
    skull(m, (0, -1.32, 2.05), rotx(math.radians(-8)), 1.7, L, horns=1.25)
    if not L:
        for i in (2, 7):
            p = pt(i, .0) * 1.02; m.tube([p, p + V3(0, 0, .8) + unit(p) * .3, p + V3(0, 0, 1.5) + unit(p) * .1], [.08, .06, 0], 6, 'bone', caps='')
        for i in range(9): a = g.uniform(0, 6.3); m.rock((math.cos(a) * 2.75, math.sin(a) * 2.75, .06), (.4, .35, .3), 'rock', n=9)
    return m


def campfire(name, L):
    m = Model(name, 34, grime=(.3, .3), ao=(.6, .3)); g = m.g; n = 11 if not L else 7
    for i in range(n): a = 2 * math.pi * i / n + g.uniform(-.1, .1); m.rock((math.cos(a) * .66, math.sin(a) * .66, .09), (.33, .27, .26), 'rock', n=10 if not L else 7, R=rotz(a + 1.57), tint=np.array(ST(g, .6, .95)))
    a = np.linspace(0, 2 * math.pi, 11); u0, v0, u1, v1 = m.cellrect('glow'); m.add(np.r_[np.c_[np.cos(a[:-1]) * .55, np.sin(a[:-1]) * .55, 0 * a[:-1] + .03], [[0, 0, .12]]], [(i, (i + 1) % 10, 10) for i in range(10)], [np.array([[(u0 + u1) / 2 + math.cos(a[j]) * .055, (v0 + v1) / 2 + math.sin(a[j]) * .055] for j in (i, i + 1)] + [[(u0 + u1) / 2, (v0 + v1) / 2]]) for i in range(10)], 'trim')
    for i in range(5 if not L else 3): t = 2 * math.pi * i / (5 if not L else 3) + .3; m.tube([(math.cos(t) * .6, math.sin(t) * .6, .1), (-math.cos(t) * .1, -math.sin(t) * .1, .34)], [.075, .055], 6 if not L else 4, 'bark', tint=(.5, .42, .38))
    if not L:
        for sx in (-1, 1): m.stake((sx * .95, .1, -.05), (sx * .92, 0, 1.15), .035, 5, .12); m.beam((sx * .94, 0, 1.0), (sx * .94, -.12, 1.2), .03, .03, 'board')
        m.tube([(-1.15, 0, 1.08), (1.15, 0, 1.08)], .025, 5, 'log'); pr = [(.02, .42), (.16, .44), (.235, .56), (.22, .70), (.245, .74)]; m.lathe(pr, 10, 'trim', strip='plate', tint=(.62, .62, .62)); m.lathe([(.225, .73), (.01, .68)], 10, 'trim', strip='leather', tint=(.8, .6, .4)); m.tube([(-.22, 0, .74), (-.12, 0, .98), (0, 0, 1.06), (.12, 0, .98), (.22, 0, .74)], .012, 4, 'plate', caps='')
        m.tube([(-.5, 1.35, .14), (.75, 1.5, .14)], .15, 8, 'bark')
    return m


def _wagonbox(m, L, w=.72, l=1.55, z=.72, h=.55, skip=()):
    g = m.g; m.boards((-w, -l, z), (0, 2 * l, 0), (2 * w, 0, 0), .05, .24, sides='tbfk', jit=.03) if not L else (m.panel((w, -l, z), (0, 2 * l, 0), (-2 * w, 0, 0), flip=True), m.panel((-w, -l, z - .04), (0, 2 * l, 0), (2 * w, 0, 0), flip=True))
    for sx in (-1, 1):
        if ('l' if sx < 0 else 'r') in skip: continue
        o, al, ac = V3(sx * w, -l * sx, z + .04), V3(0, 2 * l * sx, 0), V3(sx * .12, 0, h); m.boards(o, al, ac, .045, .19, jit=.03) if not L else (m.panel(o, al, ac), m.panel(o + al, -al, ac))
        for y in (-l * .8, 0, l * .8) if not L else (): m.beam((sx * (w + .04), y, z - .1), (sx * (w + .16), y, z + h + .08), .06, .08, 'beamB', up=(0, 1, 0))
    for sy in (-1, 1):
        if ('f' if sy < 0 else 'b') in skip: continue
        o, al, ac = V3(w * sy * 1, sy * l, z + .04), V3(-2 * w * sy, 0, 0), V3(0, sy * .05, h * .9); m.boards(o, al, ac, .045, .24, jit=.02) if not L else (m.panel(o, al, ac), m.panel(o + al, -al, ac))
    for x in (-.45, .45): m.beam((x, -l - .1, z - .1), (x, l + .1, z - .1), .1, .14, 'beamA')


def wagon(name, L):
    m = Model(name, 35, grime=(.6, .5), ao=(1.2, .3)); _wagonbox(m, L)
    for y in (-1.05, 1.05):
        m.tube([(-1.02, y, .55), (1.02, y, .55)], .06, 5, 'log', end='boss'); m.beam((-.62, y, .60), (.62, y, .60), .14, .12, 'beamB')
        for sx in (-1, 1): wheel(m, (sx * .92, y, .55), .55, .09, L, solid=False, spokes=7)
    m.beam((0, -1.6, .55), (0, -3.5, .45), .09, .1, 'beamB', taper=.8); m.beam((-.5, -3.3, .50), (.5, -3.3, .50), .07, .08, 'board')
    n = 6 if not L else 4; cols = [(.86, .80, .66)] * 3; Y = np.linspace(-1.3, 1.5, 4 if not L else 2); A = np.linspace(0, math.pi, n + 2); P = np.array([[[math.cos(a) * .92, y, 1.22 + math.sin(a) * (1.02 - .05 * (i % 2)) + .04 * math.sin(i * 2 + a * 3)] for a in A] for i, y in enumerate(Y)]).transpose(1, 0, 2); hides(m, P, strip='canvas', tint=(.86, .80, .66), scale=.8)
    if not L:
        for y in Y[[0, -1]]: m.tube([(math.cos(a) * .84, y, 1.2 + math.sin(a) * .85) for a in np.linspace(0, math.pi, 7)], .022, 4, 'board', caps='')
        sack(m, (-.3, -1.05, .77), 0, L); sack(m, (.32, -.95, .77), 1.3, L)
    return m


def wagon_broken(name, L):
    m = Model(name, 36, grime=(.6, .55), ao=(1.2, .3)); g = m.g; m.push(roty(math.radians(17)) @ rotx(math.radians(-7)), (0, 0, -.12)); _wagonbox(m, L, skip=('f',))
    m.tube([(-1.02, 1.05, .55), (1.0, 1.05, .55)], .06, 5, 'log'); m.tube([(-1.02, -1.05, .55), (.7, -1.05, .55)], .06, 5, 'log'); wheel(m, (-.92, 1.05, .55), .55, .09, L, solid=False, spokes=7); wheel(m, (-.92, -1.05, .55), .55, .09, L, solid=False, spokes=7); m.beam((0, -1.6, .6), (.1, -2.3, .55), .09, .1, 'beamB'); m.pop()
    m.push(roty(math.radians(82)) @ rotz(0), (1.75, -1.2, .10)); wheel(m, (0, 0, 0), .55, .09, L, solid=False, spokes=7); m.pop()
    for i in range(8 if not L else 2): a = g.uniform(0, 6); p = V3(g.uniform(.4, 2.0), g.uniform(-2.6, 1.2), .04); d = V3(math.cos(a), math.sin(a), g.uniform(0, .12)) * g.uniform(.6, 1.3); m.beam(p, p + d, .18, .04, 'board', taper=g.uniform(.5, 1))
    if not L: sack(m, (1.3, .2, 0), .5, L); sack(m, (1.0, -2.0, 0), 2., L); m.tube([(.6, -1.9, .22), (1.25, -2.4, .22)], .2, 9, 'planks', end='barreltop') if False else None
    for sx, a in ((-1, .95), (-.6, .8)) if not L else (): m.tube([(.2, -1.4, 1.2), (.35, -.9, 1.75), (.5, -.75, 2.05)], .02, 4, 'board')
    m.tube([(-.1, .6, 1.05), (-.75, 1.0, 2.0)], .016, 4, 'log'); m.tube([(-.75, 1.0, 2.0), (-.86, 1.07, 2.16)], [.03, 0], 4, 'plate', caps='')   # spent arrow-like spear
    return m


def cart_dead(name, L):
    """Two-wheeled dead-cart with shrouded bodies."""
    m = Model(name, 37, grime=(.6, .55), ao=(1.1, .3)); g = m.g; m.push(rotx(math.radians(6))); _wagonbox(m, L, .66, 1.1, .74, .3, skip=('f',)); m.pop()
    m.tube([(-1.0, .1, .68), (1.0, .1, .68)], .06, 5, 'log', end='boss')
    for sx in (-1, 1): wheel(m, (sx * .86, .1, .68), .68, .09, L, solid=False, spokes=8); m.beam((sx * .5, -.8, .72), (sx * .42, -2.6, .42), .08, .09, 'board'); 
    m.beam((-.5, -2.45, .46), (.5, -2.45, .46), .07, .07, 'board')
    for i, (x, z, a) in enumerate(((-.36, .98, .05), (.30, .98, -.08), (.0, 1.24, .16))):
        y = np.array([-1.35, -1.1, -.75, -.2, .35, .75, .95]); r = np.array([.05, .13, .19, .21, .14, .13, .04]) if i % 2 else np.array([.04, .12, .13, .2, .2, .12, .03]); t = V3(math.sin(a), math.cos(a), 0); p = np.array([V3(x, 0, z) + t * (q + .05) for q in y])
        if L: p, r = p[[0, 2, 4, 6]], r[[0, 2, 4, 6]]
        q0 = len(m.parts); m.tube(p, r, 8 if not L else 5, 'rope', caps='ab', squash=(1, .78)); pt = m.parts[q0]; v0, v1 = m.strip('canvas', 40); a0, a1 = m.strip('rope', 1.); pt['mat'] = 'fabric'; pt['tint'] = np.broadcast_to((.62, .56, .46), pt['V'].shape); pt['UV'] = [np.c_[u[:, 0] * 1.3, v0 + (v1 - v0) * np.clip((u[:, 1] - a0) / (a1 - a0), 0, 1) * .5] for u in pt['UV']]
        if not L:
            for k in (2, 4): m.tube([p[k] - t * .03, p[k] + t * .03], r[k] * 1.03, 8, 'rope', caps='', squash=(1, .8))
    return m


def barrel(name, L):
    m = Model(name, 38, grime=(.4, .45), ao=(.6, .3)); n = 14 if not L else 8; pr = [(.235, 0), (.285, .2), (.30, .43), (.285, .66), (.235, .86)] if not L else [(.24, 0), (.3, .43), (.24, .86)]
    a = np.linspace(0, 2 * math.pi, n + 1); P = np.array([[[math.cos(t) * r, math.sin(t) * r, z] for t in a] for r, z in pr]); y0 = 1.5 / 1024; y1 = 238.5 / 1024; UV = np.array([[[z / 2.2, y0 + (y1 - y0) * ((i * 2 / n) % 1.0001)] for i in range(n + 1)] for r, z in pr]); 
    for i in range(n): UV2 = np.array([[[z / 2.2 + .1, y0 + (y1 - y0) * (i % (n // 2)) / (n // 2)], [z / 2.2 + .1, y0 + (y1 - y0) * (i % (n // 2) + 1) / (n // 2)]] for r, z in pr]); m.grid(P[:, i:i + 2], 'trim', UV2, tint=np.array([1.25, 1.1, .95]) * m.g.uniform(.75, .95))
    for z, w in ((.075, .07), (.27, .055), (.60, .055), (.795, .07)): f = lambda q: np.interp(q, [p[1] for p in pr], [p[0] for p in pr]) + .008; Q = np.array([[[math.cos(t) * f(q), math.sin(t) * f(q), q] for t in a] for q in (z - w / 2, z + w / 2)]); m.grid(Q, 'trim', uvs(m, 'plate', Q), angle=60)
    u0, v0, u1, v1 = m.cellrect('barreltop'); m.add([(math.cos(t) * .235, math.sin(t) * .235, .835) for t in a[:-1]], [tuple(range(n))], [np.c_[(u0 + u1) / 2 + np.cos(a[:-1]) * .052, (v0 + v1) / 2 + np.sin(a[:-1]) * .052]], 'trim'); P = np.array([[[math.cos(t) * r, math.sin(t) * r, z] for t in a] for r, z in ((.235, .86), (.21, .86), (.21, .83))]); m.grid(P, 'trim', uvs(m, 'board1', P)); return m


def crate(name, L):
    m = Model(name, 39, grime=(.35, .45), ao=(.5, .3)); s = .42; m.box((0, 0, s), (s * 2 - .05, s * 2 - .05, s * 2 - .04), 'trim', uv='world', tint=(.3, .3, .3)) if not L else None
    for th in (-90, 0, 90, 180):
        t = math.radians(th)
        with face(m, (math.cos(t) * s, math.sin(t) * s, 0), th):
            if not L: m.boards((-s, .012, .03), (2 * s, 0, 0), (0, 0, 2 * s - .06), .03, .2, jit=0, sides='tbf', caps='')
            else: m.panel((-s, 0, 0), (2 * s, 0, 0), (0, 0, 2 * s))
            for x in (-s + .05, s - .05): m.beam((x, -.02, 0), (x, -.02, 2 * s), .1, .04, 'board', up=(0, -1, 0), caps='b' if not L else '')
            if not L: m.beam((-s + .1, -.015, .1), (s - .1, -.015, 2 * s - .1), .1, .035, 'board', up=(0, -1, 0), caps='')
    m.boards((-s, -s, 2 * s), (2 * s, 0, 0), (0, 2 * s, 0), .03, .17, jit=.01, sides='tfk') if not L else m.panel((-s, -s, 2 * s), (2 * s, 0, 0), (0, 2 * s, 0)); return m


def sack(m, c, a=0., L=0, s=1., tint=(.70, .58, .40)):
    g = m.g; pr = np.array([(.10, 0), (.25, .03), (.31, .16), (.28, .34), (.17, .47), (.065, .53), (.075, .56), (.125, .62), (.05, .60), (.001, .57)]) * s
    if L: pr = pr[[0, 2, 3, 5, 9]]
    n = 9 if not L else 5; A = np.linspace(0, 2 * math.pi, n + 1); w = 1 + .09 * np.sin(A * 2 + g.uniform(0, 6)) + .05 * np.sin(A * 5); w[-1] = w[0]; v0, v1 = m.strip('canvas', 60); R = rotz(a) @ rotx(g.uniform(-.12, .12)); P = np.array([[np.array([math.cos(t) * r * q * 1.12, math.sin(t) * r * q * .85, z]) @ R.T + np.asarray(c) for t, q in zip(A, w)] for r, z in pr]); u0 = g.random(); UV = np.array([[[u0 + t / 6.28 * .6, v1 + (v0 - v1) * z / .9] for t in A] for r, z in pr]); m.grid(P, 'fabric', UV, tint=np.array(tint) * g.uniform(.85, 1.1), angle=60)
    if not L: m.tube([(np.array([0, 0, .515 * s])) @ R.T + c, (np.array([0, 0, .55 * s])) @ R.T + c], .078 * s, 6, 'rope', caps='')


def sacks(name, L):
    m = Model(name, 40, grime=(.3, .4), ao=(.7, .28)); [sack(m, V3(*p), a, L, s) for p, a, s in (((-.35, .1, 0), .3, 1.05), ((.3, .2, 0), 1.2, 1.), ((0, -.35, 0), 2.2, .95), ((.62, -.35, 0), .7, .9))]
    m.push(rotx(math.radians(78)), (-.1, .42, .52)); sack(m, V3(0, 0, 0), .2, L); m.pop(); return m


def hay(name, L):
    m = Model(name, 41, grime=(.3, .4), ao=(1.4, .35)); n = 16 if not L else 8; g = m.g; pr = [(1.35, 0), (1.62, .35), (1.55, .95), (1.2, 1.6), (.72, 2.15), (.2, 2.5), (.02, 2.55)] if not L else [(1.4, 0), (1.55, .9), (.8, 2.05), (.02, 2.5)]
    a = np.linspace(0, 2 * math.pi, n + 1); P = np.array([[[math.cos(t) * r, math.sin(t) * r, z] for t in a] for r, z in pr]); q = 1 + .09 * vnoise(P, .7, 5) + g.uniform(-.03, .03, P.shape[:2]); q[:, -1] = q[:, 0]; P[..., :2] *= q[..., None]; d = np.r_[0, np.cumsum([math.hypot(pr[i + 1][0] - pr[i][0], pr[i + 1][1] - pr[i][1]) for i in range(len(pr) - 1)])]; UV = np.array([[[i / n * 3, -d[j] / 3] for i in range(n + 1)] for j in range(len(pr))]); m.grid(P, 'thatch', UV, angle=45, tint=(1.0, .97, .80)); m.tube([(0, 0, 2.4), (.03, 0, 3.05)], .05, 6, 'log')
    if not L:
        for i in range(13): t = g.uniform(0, 6.3); r = g.uniform(1.4, 2.1); d_ = rotz(g.uniform(0, 6)); w = g.uniform(.5, .9); Q = np.array([[np.array([x, y, .03 + .22 * (1 - abs(x) / w * 1.0) * (1 - abs(y) / .45)]) @ d_.T + V3(math.cos(t) * r, math.sin(t) * r, 0) for x in (-w, 0, w)] for y in (-.4, 0, .4)]); m.grid(Q, 'thatch', Q[..., :2] / 3, tint=(1, .95, .78))
        m.tube([(1.4, -.9, 0), (1.05, -.55, 1.75)], .025, 5, 'log')
        for k in (-1, 0, 1): m.tube([(1.05, -.55, 1.72), (1.05 + .07 * k, -.55 + .07 * k, 1.85), (.97 + .07 * k, -.46 + .07 * k, 2.15)], [.014, .014, 0], 4, 'plate', caps='')
    return m


def fence(name, L):
    m = Model(name, 42, grime=(.5, .5), ao=(.8, .35)); g = m.g
    for x in (-1.5, 0, 1.5): m.tube([(x, 0, -.2), (x + g.uniform(-.04, .04), g.uniform(-.04, .04), 1.2 + g.uniform(-.08, .1))], [.085, .07], 6 if not L else 4, 'bark')
    for i, z in enumerate((.35, .68, 1.0)):
        for x0 in (-1.6, 0): m.beam((x0 - .1 * (x0 == 0), .10 * (-1) ** i, z + g.uniform(-.06, .06)), (x0 + 1.68, .10 * (-1) ** (i + (x0 == 0)), z + g.uniform(-.06, .06)), .055, .12, 'board', segs=1 if L else 2, bow=g.uniform(-.03, .03))
    return m


def stakes(name, L):
    m = Model(name, 43, grime=(.4, .5), ao=(.8, .35)); g = m.g; m.tube([(-1.6, .12, .52), (1.6, .10, .55)], .085, 7 if not L else 4, 'bark')
    for i in range(9): x = -1.42 + i * .355 + g.uniform(-.04, .04); t = g.uniform(-.07, .07); m.stake((x, .75, -.12), (x + t, -.98 + g.uniform(-.12, .1), 1.42 + g.uniform(-.12, .12)), .062, 6 if not L else 3, .36, tint=ST(g, .8, 1.05)); 
    for i in range(4): x = -1.3 + i * .86; m.stake((x, -.45, -.12), (x + .05, .42, .92), .05, 5 if not L else 3, .2, 'bark'); lash(m, (x + .03, .1, .53), (1, 0, 0), .11, L, .12)
    return m


def palisade(name, L):
    m = Model(name, 44, grime=(.9, .55), ao=(1.1, .3)); g = m.g; n = 15
    for i in range(n): x = -2 + (i + .5) * 4 / n; r = g.uniform(.125, .15); m.stake((x, g.uniform(-.03, .03), -.25), (x + g.uniform(-.03, .03), g.uniform(-.04, .04), 3.25 + g.uniform(-.22, .22)), r, 7 if not L else 4, .5, 'bark' if g.random() < .7 else 'log', tint=ST(g, .72, 1.12))
    for z in (.95, 2.35):
        m.beam((-2, .2, z), (2, .2, z + .02), .14, .16, 'beamB')
        if not L:
            for x in (-1.6, -.27, 1.07): m.tube([(x - .09, .1, z), (x + .09, .1, z)], .21, 6, 'rope', caps='', wrap=3, squash=(.7, 1))
    for x in (-1.2, 1.2): m.beam((x, 1.25, 0), (x, .24, 2.2), .13, .13, 'beamB')
    return m


def weapon_rack(name, L):
    m = Model(name, 45, grime=(.35, .4), ao=(.8, .32)); g = m.g
    for sx in (-1, 1): m.beam((sx * 1.05, -.32, 0), (sx * 1.05, .08, 1.35), .09, .1, 'beamA', up=(1, 0, 0)); m.beam((sx * 1.05, .38, 0), (sx * 1.05, -.02, 1.35), .09, .1, 'beamA', up=(1, 0, 0))
    for z, y in ((1.22, .02), (.32, .0)): m.beam((-1.2, y, z), (1.2, y, z), .09, .1, 'beamB')
    for i, x in enumerate((-.92, -.72, -.52)): m.tube([(x, -.30, 0), (x + .04, .02, 2.25)], .017, 5 if not L else 3, 'log', caps=''); d = unit(V3(.04, .32, 2.25)); p = V3(x + .04, .02, 2.25); m.tube([p - d * .04, p + d * .08, p + d * .34], [.022, .05, 0], 4, 'plate', caps='', squash=(1, .35), tint=(1.2, 1.2, 1.2))
    for x in (-.25, .02):  # swords
        a, b = V3(x, -.26, .06), V3(x, -.02, 1.02); d = unit(b - a); m.tube([a, a + d * .12, b - d * .02], [0, .034, .042], 4, 'plate', caps='', squash=(1, .28), tint=(1.35, 1.35, 1.35)); m.beam(b - V3(.13, 0, 0), b + V3(.13, 0, 0), .03, .035, 'plate', end='plate', caps='ab' if not L else ''); m.tube([b, b + d * .2], .016, 5 if not L else 3, 'leather', caps='', usc=.5); m.rock(b + d * .23, (.06, .06, .06), 'trim', n=8, uv='world', tint=(.8, .6, .25)) if not L else None
    x = .32; m.tube([(x, -.28, 0), (x, -.02, 1.45)], .02, 5 if not L else 3, 'log', caps=''); d = unit(V3(0, .26, 1.45)); p = V3(x, -.05, 1.28); 
    for sx in (-1, 1): m.prism([(0, -.05), (.17, -.17), (.21, 0), (.17, .16), (0, .05)] if sx > 0 else [(0, .05), (-.17, .16), (-.21, 0), (-.17, -.17), (0, -.05)], p + V3(0, -.012, 0), (1, 0, 0), d, .024, 'trim', uv='world', off=(.2, .82 + .30), tint=(1.1, 1.1, 1.1))
    for x, zc, c, r in ((.72, .42, RED, .36), (.98, .36, (.12, .16, .28), .30)) if not L else ((.75, .42, RED, .36),):   # round shields leaning on the front
        with face(m, (x, -.42, zc), -90):
            m.push(rotx(math.radians(-14))); n = 14 if not L else 7; A = np.linspace(0, 2 * math.pi, n + 1); u0, v0, u1, v1 = m.cellrect('barreltop'); cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
            for r0, r1, y0, y1, tt in ((.02, r * .55, -.07, -.05, c), (r * .55, r, -.05, 0, IVORY if x < .8 else c)): P = np.array([[[math.cos(t) * q, y, math.sin(t) * q] for t in A] for q, y in ((r1, y1), (r0, y0))]); m.grid(P, 'trim', np.array([[[cu + math.cos(t) * q / r * .050, cv - math.sin(t) * q / r * .050] for t in A] for q in (r1, r0)]), tint=np.minimum(np.array(tt) * 2.2, 1), angle=60)
            P = np.array([[[math.cos(t) * q, y, math.sin(t) * q] for t in A] for q, y in ((r + .012, .02), (r + .012, -.02), (r - .035, -.022))]); m.grid(P, 'trim', uvs(m, 'plate', P)); m.sphere_boss((0, -.05, 0), .085, L) if hasattr(m, 'sphere_boss') else m.tube([(0, -.05, 0), (0, -.11, 0), (0, -.14, 0)], [.09, .065, 0], 8 if not L else 5, 'plate', caps='', tint=(1.3, 1.3, 1.3)); m.pop()
    return m


def gravestones(name, L):
    m = Model(name, 46, grime=(.6, .65), ao=(.9, .3)); g = m.g
    for x, y, h, w, k, tl in ((-1.1, 0, 1.05, .62, 0, 5), (0, .25, .85, .55, 1, -8), (1.05, -.05, 1.15, .5, 2, 4), (-.35, 1.35, .7, .55, 0, 11), (.95, 1.3, .55, .5, 3, -6)):
        m.push(rotz(g.uniform(-.15, .15)) @ rotx(math.radians(tl)) @ roty(math.radians(g.uniform(-6, 6))), (x, y, -.06)); w2 = w / 2
        if k == 0: a = np.linspace(0, math.pi, 7 if not L else 4); Q = [(-w2, 0), (w2, 0)] + [(math.cos(t) * w2, h - w2 + math.sin(t) * w2) for t in a]
        elif k == 1: Q = [(-w2, 0), (w2, 0), (w2, h * .72), (w2 * .55, h * .78), (0, h), (-w2 * .55, h * .78), (-w2, h * .72)]
        elif k == 2: b = .11; Q = [(-b, 0), (b, 0), (b * .9, h * .55), (w2, h * .53), (w2, h * .76), (b * .9, h * .74), (b, h), (-b, h), (-b * .9, h * .74), (-w2, h * .76), (-w2, h * .53), (-b * .9, h * .55)]
        else: Q = [(-w2, 0), (w2, 0), (w2, h * .5), (w2 * .3, h * .82), (-w2 * .1, h * .7), (-w2 * .6, h), (-w2, h * .85)]
        d = .15; m.prism(Q, (0, -d / 2, 0), (1, 0, 0), (0, 0, 1), d, 'rock', off=g.random(2), tint=ST(g, .85, 1.05)); q = np.array(Q); c = q.mean(0)
        if k != 2 and not L:
            for j in range(3): m.box((0, -d / 2 - .001, h * (.62 - .13 * j)), (w * (.5 - .07 * j), .012, .025), 'rock', uv='world', skip='kb', tint=(.35, .34, .32))
            m.box((0, -d / 2, h * .74), (.03, .012, .15), 'rock', uv='world', skip='k', tint=(.35, .34, .32))
        m.pop()
        if y < .5 or not L:   # earth mound
            P = np.array([[[x + u, y - .95 + v, max(0, .20 * (1 - (u / .42) ** 2)) * max(0, 1 - ((v) / .88) ** 2) - .01] for u in ((-.42, -.2, 0, .2, .42) if not L else (-.42, 0, .42))] for v in ((-.85, -.4, 0, .4, .85) if not L else (-.85, 0, .85))]); m.grid(P, 'rock', P[..., :2] / 2, tint=(.52, .44, .30))
    return m


def standing_stone(name, L):
    m = Model(name, 47, grime=(1.1, .65), ao=(1.2, .32), var=.18); g = m.g; n = 6 if not L else 3; k = 9 if not L else 6; A = np.linspace(0, 2 * math.pi, k + 1); prof = np.linspace(-.1, 1, n + 1); P = []
    jr = g.uniform(.84, 1.12, k + 1); jr[-1] = jr[0]
    for t in prof: s = np.interp(t, [-.1, .15, .5, .85, 1], [1.05, 1.0, .9, .72, .30]); r = jr * (1 + g.uniform(-.06, .06, k + 1)); r[-1] = r[0]; P.append(np.c_[np.sign(np.cos(A)) * np.abs(np.cos(A)) ** .7 * .72 * s * r + .12 * t, np.sign(np.sin(A)) * np.abs(np.sin(A)) ** .7 * .42 * s * r + .10 * t, np.full(k + 1, 3.3 * t) + (np.cos(A) * .28 * (t > .9))])
    P = np.array(P); P = np.r_[P, [np.repeat(P[-1].mean(0)[None] + [0, 0, .08], k + 1, 0)]]; d = 2 * 3.3 * np.r_[prof, 1.08]; UV = np.array([[[i / k * 1.75, -z / 4] for i in range(k + 1)] for z in d]); m.grid(P, 'rock', UV, angle=32, tint=(.95, .93, .9))
    if not L:   # cut runes, filled with pale lichen
        for j, gl in enumerate((((0, 0, 0, .3), (0, .3, .13, .18), (0, .16, .13, .05)), ((-.1, 0, 0, .3), (.1, 0, 0, .3), (-.05, .12, .05, .12)), ((0, 0, 0, .3), (-.11, .22, 0, .12), (.11, .22, 0, .12)), ((-.08, 0, .08, .3), (.08, 0, -.08, .3)))):
            for x0, z0, x1, z1 in gl: z = .95 + j * .42; y = lambda zz: -.43 * np.interp(zz / 3.3, [0, .15, .5, .85], [1, 1.0, .9, .72]) + .10 * zz / 3.3 - .03; m.beam((x0 + .02 + .04 * j, y(z + z0), z + z0), (x1 + .02 + .04 * j, y(z + z1), z + z1), .04, .07, 'bone', up=(0, -1, 0), caps='', sides='t', tint=(.55, .72, .62), jit=0)
    for i in range(6 if not L else 3): a = g.uniform(0, 6.3); m.rock((math.cos(a) * .95, math.sin(a) * .7, .04), (g.uniform(.25, .5), .3, .26), 'rock', n=9)
    return m


def skull_totem(name, L):
    m = Model(name, 48, grime=(.6, .5), ao=(1., .3)); g = m.g; m.tube([(0, 0, -.2), (.03, .02, 1.6), (0, 0, 3.4)], [.13, .11, .085], 7 if not L else 5, 'bark'); m.beam((-.95, 0, 2.5), (.95, 0, 2.62), .1, .1, 'log'); m.beam((-.55, 0, 1.55), (.55, 0, 1.5), .08, .08, 'log'); lash(m, (0, 0, 2.55), (0, 0, 1), .15, L, .3); lash(m, (0, 0, 1.52), (0, 0, 1), .15, L, .25)
    skull(m, (0, -.06, 3.25), rotx(math.radians(-6)), 1.9, L, horns=1.4, tris=170)
    for x, z, s, a in ((-.85, 2.12, 1.05, .2), (.85, 2.2, 1.0, -.3), (-.42, 1.18, .95, .1), (.45, 1.12, 1.05, -.2)): skull(m, (x, -.08, z), rotz(a) @ rotx(math.radians(8)), s, L, tris=70); rope(m, [(x, -.04, z + .2), (x, 0, z + .42)], .012, L)
    hides(m, drape((-.42, -.13, 1.72), (.38, -.13, 1.62), (.30, -.10, 2.45), (-.30, -.10, 2.45), 4 if not L else 1, 3 if not L else 1, .03, 2, .05), tint=(.85, .35, .25), scale=2.)
    if not L:
        for i in range(5): a = 2 * math.pi * i / 5 + .3; m.stake((math.cos(a) * .55, math.sin(a) * .55, -.1), (math.cos(a) * .8, math.sin(a) * .8, .85), .04, 4, .2)
        for i in range(7): a = g.uniform(0, 6.3); m.rock((math.cos(a) * .42, math.sin(a) * .42, .06), (.34, .3, .28), 'rock', n=8)
        for sx in (-1, 1): m.tube([(sx * .95, 0, 2.6), (sx * 1.15, -.05, 2.8), (sx * 1.13, -.08, 3.1)], [.05, .035, 0], 5, 'bone', caps='')
    return m


def _ruin_blocks(m, n, box, L, s=.6):
    g = m.g
    for i in range(n if not L else n // 4): x, y = g.uniform(box[0], box[1]), g.uniform(box[2], box[3]); q = s * g.uniform(.6, 1.2); m.chipbox((x, y, q * .24), (q * 1.4, q * .9, q * .62), R=rotz(g.uniform(0, 3)) @ rotx(g.uniform(-.3, .3)) @ roty(g.uniform(-.25, .25)), chips=2 if not L else 0, amt=.2, tint=ST(g, .8, 1.08))


def ruinwall(m, L, tops, th=.8, windows=(), seed=0):
    """Broken wall: tops [(x, z)] step profile."""
    g = m.g; X = np.array([t[0] for t in tops], float); Z = np.array([t[1] for t in tops], float); nz = 4 if not L else 1; j = g.uniform(-.12, .12, len(X)); j[[0, -1]] = 0
    for y, back in ((-th / 2, False), (th / 2, True)):
        P = np.array([[[x, y, z * k / nz] for x, z in zip(X, Z)] for k in range(nz + 1)]); P[..., 1] += vnoise(P, 1.1, seed) * .035; m.grid(P, 'stone', np.stack([P[..., 0] * (-1 if back else 1) / 4 + .1, -P[..., 2] / 4], -1), flip=back, angle=40)
    P = np.array([[[x + jj * s, s * th / 2, z] for x, z, jj in zip(X, Z, j)] for s in (-1, 0, 1)]); P[1, :, 2] += .1; P[[0, 2], :, 0] = X; m.grid(P, 'rubble', np.stack([(P[..., 0] + P[..., 2]) / 3, P[..., 1] / 3], -1), tint=(.85, .8, .7), angle=30)
    for x, z, sg in ((X[0], Z[0], -1), (X[-1], Z[-1], 1)): m.polys([(x, -th / 2, 0), (x, th / 2, 0), (x, th / 2, z), (x, -th / 2, z)], [(0, 1, 2, 3) if sg > 0 else (3, 2, 1, 0)], 'rubble', tint=(.85, .8, .7))
    for i in range(0, len(X) - 1) if not L else (): xm, zm = (X[i] + X[i + 1]) / 2, max(Z[i], Z[i + 1]) if abs(Z[i] - Z[i + 1]) < .5 else (Z[i] + Z[i + 1]) / 2; w = min(1.2, max(.45, X[i + 1] - X[i])); m.chipbox((xm, g.uniform(-.05, .05), zm + .08), (w * .95, th * g.uniform(.85, 1.08), .38), chips=2, amt=.22, R=roty(g.uniform(-.06, .06)), tint=ST(g, .85, 1.12))


def ruin_wall_a(name, L):
    m = Model(name, 50, grime=(1.4, .65)); ruinwall(m, L, [(-3, 3.6), (-2.4, 3.9), (-1.8, 3.2), (-1.2, 3.3), (-.6, 2.4), (0, 1.9), (.7, 2.1), (1.3, 1.2), (2.0, 1.0), (2.6, .5), (3, .35)])
    with face(m, (0, -.4, 0)):
        band(m, -3, 1.2, .55, .22, .1, L=L)
        with face(m, (-1.95, 0, 1.25)): window(m, .7, 1.6, L, cell='void', n=6)
    with face(m, (0, .4, 0), 90):
        with face(m, (1.95, 0, 1.25)): window(m, .7, 1.6, L, cell='void', n=4, fine=False)
    _ruin_blocks(m, 9, (-.5, 3.4, -1.6, 1.5), L); return m


def ruin_wall_b(name, L):
    m = Model(name, 51, grime=(1.4, .65)); ruinwall(m, L, [(-2, .5), (-1.4, 1.1), (-.9, 1.0), (-.4, 2.0), (.2, 2.7), (.8, 2.6), (1.4, 3.1), (2.0, 3.0)], seed=4); m.push(rotz(math.pi / 2), (1.6, 2.4, 0)); ruinwall(m, L, [(-2.0, 2.9), (-1.3, 2.7), (-.8, 1.8), (-.2, 1.6), (.4, .8), (1.0, .4)], seed=5); m.pop(); _ruin_blocks(m, 10, (-2, 1.0, .7, 3.2), L)
    if not L: m.beam((-1.6, 2.4, .1), (1.2, 1.2, 1.5), .22, .24, 'beamB')
    return m


def ruin_arch(name, L):
    m = Model(name, 52, grime=(1.4, .65)); w, sp = 2.4, 2.3
    for sx, h in ((-1, 5.0), (1, 4.3)):
        x = sx * (w / 2 + .5); m.box((x, 0, sp / 2), (1.0, .95, sp), uv='world', skip='b'); 
        with face(m, (0, 0, 0)):
            band(m, x - .56, x + .56, .3, .3, .1, y=-.475, L=L); m.box((x, 0, sp + .02), (1.16, 1.1, .2), uv='block')
        Q = [(sx * (w / 2 + 1.0), sp), (sx * (w / 2 + .98), h * .72), (sx * (w / 2 + .6), h * .84), (sx * (w / 2 + .45), h), (sx * (w / 2 - .1), h * .97)]; c = archcurve(w, sp, 8, .5); c = c[:5] if sx < 0 else c[4:][::-1]; ot = np.r_[Q, [[sx * .25, 4.75 if sx < 0 else 4.5]], c[::-1]] ; ot = ot if sx < 0 else ot; ot = ot[::1] if sx < 0 else ot[::-1]
        a = 0.5 * np.sum(ot[:, 0] * np.roll(ot[:, 1], -1) - np.roll(ot[:, 0], -1) * ot[:, 1]); ot = ot if a > 0 else ot[::-1]; m.prism(ot, (0, -.4, 0), (1, 0, 0), (0, 0, 1), .8, 'stone', angle=20)
    voussoirs(m, w, sp, 8 if not L else 4, .42, 1.0, -.5, .5, key=False)
    if not L:
        voussoirs(m, w, sp, 8, .42, .2, .3, .5, key=False) if False else None
        for x, z in ((-1.7, 5.05), (-1.95, 4.3), (1.6, 4.4), (.6, 4.65), (-.7, 4.95)): m.chipbox((x, 0, z), (.62, .82, .36), chips=2, amt=.2, tint=ST(m.g))
    _ruin_blocks(m, 6, (1.2, 3.0, -1.4, 1.2), L, .55); return m


def ruin_column(name, L):
    m = Model(name, 53, grime=(1.0, .6)); g = m.g; n = 12 if not L else 7; m.chipbox((0, 0, .15), (1.3, 1.3, .3), chips=3); m.chipbox((.02, 0, .4), (1.05, 1.05, .2), chips=2); z = .5
    m.lathe([(.50, .5), (.50, .58), (.42, .66)], n, 'rock', urep=1)
    for i, h in enumerate((.85, .8, .7)):
        m.push(t=(g.uniform(-.02, .02), g.uniform(-.02, .02), 0)); r = .39 - .012 * i; m.lathe([(r - .025, z), (r, z + .035), (r, z + h - .035), (r - .025, z + h)] if not L else [(r, z), (r, z + h)], n, 'rock', urep=1.5, angle=30); m.pop(); z += h
    m.push(rotx(.12), (0, 0, 0)); m.lathe([(.36, z - .02), (.33, z + .25), (.12, z + .42), (.01, z + .3)], n, 'rock', urep=1, angle=20); m.pop()
    m.push(rotz(.5), (1.25, -.35, .37)); m.tube([(0, -.8, 0), (0, .75, .0)], .36, n, 'bone', caps='', phase=.2); pt = m.parts[-1]; pt['mat'] = 'rock'; pt['UV'] = [np.c_[u[:, 0] * 2, (u[:, 1] - 896 / 1024) * 16] for u in pt['UV']]; m.pop()
    m.push(rotz(.5), (1.25, -.35, .37))
    a = np.linspace(0, 2 * math.pi, n + 1)[:-1]; m.polys([(math.cos(t) * .36, -.8, math.sin(t) * .36) for t in a], [tuple(range(n))], 'rock'); m.polys([(math.cos(t) * .36, .75, math.sin(t) * .36) for t in a], [tuple(range(n))[::-1]], 'rock'); m.pop()
    m.push(rotz(.9) @ rotx(.35), (-1.05, -.55, .3)); m.chipbox((0, 0, 0), (1.0, 1.0, .28), chips=3, amt=.25); m.lathe([(.36, -.42), (.48, -.14)], n, 'rock', urep=1); m.pop(); _ruin_blocks(m, 4, (-1.4, 1.4, .8, 1.6), L, .4); return m


def deck(y): return .15 + 1.45 * math.cos(min(1, abs(y) / 8) * math.pi / 2) ** 1.4


def bridge(name, L):
    m = Model(name, 54, grime=None, ground=False, ao=(2.4, .3)); g = m.g; W = 2.95; n = 16 if not L else 8; Y = np.linspace(-8, 8, n + 1); sp = 4.7; zs = -1.6; crown = .85
    arch = lambda y: zs + (crown - zs) * math.sqrt(max(0, 1 - (y / sp) ** 2)) if abs(y) < sp else -3.
    Yf = np.sort(np.r_[-8, -6.3, -sp - .001, np.linspace(-sp, sp, (10 if not L else 6) + 1), sp + .001, 6.3, 8])
    for sx in (-1, 1):
        P = np.array([[[sx * W, y * sx, arch(y * sx) + (deck(y) - arch(y * sx)) * k / 2] for y in Yf] for k in range(3)]); m.grid(P, 'stone', np.stack([P[..., 1] * sx / 4, -P[..., 2] / 4], -1), angle=30)
        with face(m, (sx * W, 0, 0), 0 if sx > 0 else 180):
            k = 13 if not L else 6; t = np.linspace(math.pi, 0, k + 1); c = np.c_[np.cos(t) * sp, zs + np.sin(t) * (crown - zs)]; o = np.c_[np.cos(t) * (sp + .5), zs + np.sin(t) * (crown - zs + .5)]
            for i in range(k): q = np.array([c[i], o[i], o[i + 1], c[i + 1]]); ct = q.mean(0); q = ct + (q - ct) * .97; m.prism(q[::-1], (0, -.1 - g.uniform(0, .03), 0), (1, 0, 0), (0, 0, 1), .15, caps='f', uv='block', tint=ST(g))
        for i in range(n):   # parapet stones follow the hump
            a, b = Y[i], Y[i + 1]; z0, z1 = deck(a), deck(b); an = math.atan2(z1 - z0, b - a); ln = math.hypot(b - a, z1 - z0); 
            m.chipbox((sx * (W - .2), (a + b) / 2, (z0 + z1) / 2 + .32), (.42, ln * .99, .72), R=rotx(an), chips=1 if not L else 0, amt=.12, uv='world', tint=ST(g))
            if not L and i % 2 == 0: m.chipbox((sx * (W - .2), b, deck(b) + .75), (.56, ln * 1.98, .16), R=rotx(math.atan2(deck(b + .5) - deck(b - .5), 1)), chips=1, amt=.2, tint=ST(g))
        for sy in (-1, 1): m.chipbox((sx * (W - .2), sy * 8.0, .55), (.72, .72, 1.5), chips=2, uv='world'); m.chipbox((sx * (W - .2), sy * 8.0, 1.36), (.86, .86, .18), chips=1)
    P = np.array([[[x, y, deck(y) + .02 * math.sin(x * 9 + y * 7)] for x in np.linspace(-W + .3, W - .3, 5 if not L else 3)] for y in Y]); m.grid(P, 'rubble', P[..., :2] / 3, tint=(.86, .8, .7))
    t = np.linspace(math.pi, 0, 11 if not L else 7); P = np.array([[[x, math.cos(q) * sp, zs + math.sin(q) * (crown - zs)] for q in t] for x in (-W, 0, W)]); d = np.arange(len(t)) * 1.15; m.grid(P, 'stone', np.stack(np.broadcast_arrays(np.array([-W, 0, W])[:, None] / 4, d[None] / 4), -1), flip=False, tint=(.8, .78, .74))
    for sy in (-1, 1): m.polys([(-W, sy * sp, -3), (W, sy * sp, -3), (W, sy * sp, zs), (-W, sy * sp, zs)], [(0, 1, 2, 3) if sy < 0 else (3, 2, 1, 0)][::1] if False else [(3, 2, 1, 0) if sy < 0 else (0, 1, 2, 3)], 'stone'); m.polys([(-W, sy * 8, -3), (W, sy * 8, -3), (W, sy * 8, .15), (-W, sy * 8, .15)], [(0, 1, 2, 3) if sy < 0 else (3, 2, 1, 0)], 'stone')
    return m


def well(name, L):
    m = Model(name, 55, grime=(.5, .55), ao=(1.0, .3)); g = m.g; n = 14 if not L else 8; m.lathe([(1.0, 0), (.95, .75)], n, 'rubble', urep=2, noise=.03); m.lathe([(.68, .8), (.68, .1)], n, 'rubble', urep=1.5, tint=(.6, .58, .55)); m.lathe([(.68, .12), (.01, .12)], n, 'trim', strip='plate', tint=(.03, .04, .05))
    for i in range(n if not L else 0): a = 2 * math.pi * (i + .5) / n; m.chipbox((math.cos(a) * .83, math.sin(a) * .83, .82), (.40, .43, .16), R=rotz(a), chips=2, amt=.18, tint=ST(g))
    if L: m.lathe([(1.02, .74), (1.02, .9), (.66, .9)], n, 'stone', urep=2)
    for sx in (-1, 1): m.beam((sx * .85, 0, .7), (sx * .85, 0, 2.35), .14, .14, 'beamA', up=(0, 1, 0)); m.beam((sx * .85, -.75, 1.98), (sx * .85, 0, 2.55), .09, .1, 'beamB'); m.beam((sx * .85, .75, 1.98), (sx * .85, 0, 2.55), .09, .1, 'beamB')
    m.beam((-1.15, 0, 2.55), (1.15, 0, 2.55), .1, .12, 'beamB')
    for sy in (-1, 1): a, b = (-1.2, sy * -.95, 1.92), (1.2, sy * -.95, 1.92); a, b = (a, b) if sy > 0 else (b, a); r0, r1 = (a[0], 0, 2.66), (b[0], 0, 2.66); o = np.array(a); m.boards(o, V3(*r0) - o, V3(*b) - o, .05, .24, jit=.05, sides='tbfk', wj=.3) if False else (m.boards(V3(*b), V3(*r1) - V3(*b), V3(*a) - V3(*b), .05, .26, jit=.05) if not L else (m.panel(V3(*b), V3(*r1) - V3(*b), V3(*a) - V3(*b), flip=True), m.panel(V3(*b), V3(*r1) - V3(*b), V3(*a) - V3(*b))))
    m.tube([(-1.05, 0, 1.45), (1.05, 0, 1.45)], .075, 7 if not L else 4, 'log'); m.tube([(-.2, 0, 1.45), (.2, 0, 1.45)], .1, 7, 'rope', caps='', wrap=4) if not L else None; rope(m, [(.05, -.09, 1.45), (.05, -.09, 1.12)], .015, L)
    m.lathe([(.12, .86), (.155, 1.1)], 9 if not L else 5, 'trim', strip='board2', c=(.05, -.09, 0)); m.lathe([(.15, 1.08), (.115, .9), (.01, .9)], 9 if not L else 5, 'trim', strip='board1', c=(.05, -.09, 0), tint=(.4, .4, .4))
    if not L: m.tube([(1.0, 0, 1.45), (1.22, 0, 1.45), (1.22, 0, 1.15), (1.42, 0, 1.15)], .02, 4, 'plate'); m.lathe([(.157, 1.0), (.162, 1.05)], 9, 'trim', strip='plate', c=(.05, -.09, 0))
    return m


def mantlet(name, L):
    m = Model(name, 56, grime=(.5, .5), ao=(1.0, .3)); m.push(rotx(math.radians(-14)), (0, 0, .12)); 
    if not L: m.boards((1.0, -.02, .05), (0, 0, 2.0), (-2.0, 0, 0), .07, .22, jit=.09)
    else: m.panel((1., 0, 0), (0, 0, 2.05), (-2., 0, 0)); m.panel((-1., 0, 0), (0, 0, 2.05), (2., 0, 0))
    for z in (.45, 1.55): m.beam((-1.0, .07, z), (1.0, .07, z), .08, .14, 'beamB'); m.beam((-1.02, -.07, z), (1.02, -.07, z), .025, .1, 'band', end='plate')
    if not L: hides(m, drape((-.75, -.10, .7), (.65, -.10, .62), (.7, -.10, 1.75), (-.8, -.10, 1.85), 4, 3, -.03, 3, .03), tint=(.9, .85, .8), scale=1.6)
    m.pop()
    for sx in (-1, 1): m.beam((sx * .7, .45, 1.5), (sx * .7, 1.35, .1), .09, .1, 'beamA'); m.beam((sx * .7, .0, .25), (sx * .7, 1.4, .12), .08, .09, 'beamB'); wheel(m, (sx * 1.1, .1, .28), .28, .1, L)
    return m


def log_pile(name, L):
    m = Model(name, 57, grime=(.4, .5), ao=(.8, .28)); g = m.g; r = .17
    for row, k in enumerate((5, 4, 3, 1)):
        for i in range(k): x = (i - (k - 1) / 2) * r * 2.05; z = r + row * r * 1.75; a = g.uniform(-.12, .12); m.tube([(x, -1.1 + a, z), (x + g.uniform(-.03, .03), 1.1 + a, z)], [r * g.uniform(.88, 1.0), r * g.uniform(.85, .98)], 8 if not L else 5, 'bark', tint=ST(g, .75, 1.05))
    for sx in (-1, 1):
        for y in (-.7, .7): m.stake((sx * .95, y, -.1), (sx * 1.0, y, .85), .05, 5 if not L else 3, .15)
    return m


def signpost(name, L):
    m = Model(name, 58, grime=(.5, .5), ao=(.7, .35)); m.tube([(0, 0, -.2), (.03, .01, 2.6)], [.075, .06], 6 if not L else 4, 'log')
    for z, a, s in ((2.25, .3, 1), (1.92, -2.6, 1), (1.6, -.5, 1)): 
        d = V3(math.cos(a), math.sin(a), 0); u = V3(0, 0, 1); n = V3(math.sin(a), -math.cos(a), 0); Q = [(-.12, -.11), (.78, -.11), (.95, 0), (.78, .11), (-.12, .11)]; off = (0, 0); q0 = len(m.parts); m.prism(Q, V3(0, 0, z) + n * .09, d, u, .04, 'trim', uv='world', off=(.1, z / 4 + BOARDS[int(m.g.integers(4))][0] / 1024 + .029)); 
    if not L: [m.rock((g_ * .2, -.1 + .2 * abs(g_), .05), (.3, .26, .24), 'rock', n=9) for g_ in (-1, 0, 1)]
    return m


def brazier(name, L):
    m = Model(name, 59, grime=None, ao=(.5, .3)); n = 10 if not L else 6; m.lathe([(.12, .82), (.30, .92), (.36, 1.12), (.38, 1.14)], n, 'trim', strip='plate'); m.lathe([(.38, 1.14), (.33, 1.10), (.25, 1.0)], n, 'trim', strip='plate', tint=(.6, .6, .6)); a = np.linspace(0, 2 * math.pi, n + 1)[:-1]; u0, v0, u1, v1 = m.cellrect('glow'); m.add([(math.cos(t) * .33, math.sin(t) * .33, 1.08) for t in a], [tuple(range(n))], [np.c_[(u0 + u1) / 2 + np.cos(a) * .055, (v0 + v1) / 2 + np.sin(a) * .055]], 'trim')
    for i in range(3): t = 2 * math.pi * i / 3; c, s = math.cos(t), math.sin(t); m.tube([(c * .42, s * .42, 0), (c * .12, s * .12, .62), (c * .34, s * .34, 1.2), (c * .42, s * .42, 1.32)], [.022, .022, .022, 0], 5 if not L else 3, 'plate', caps='')
    m.lathe([(.14, .58), (.14, .64)], n, 'trim', strip='plate')
    if not L:
        for i in range(6): t = m.g.uniform(0, 6.3); m.beam((math.cos(t) * .2, math.sin(t) * .2, 1.08), (-math.cos(t) * .12, -math.sin(t) * .1, 1.2), .07, .07, 'bark', tint=(.4, .35, .33))
    return m


def hsph(r): return C(type='cylinder', radius=r)
P_ = lambda fn, col, **k: (fn, C(group='prop', collision=col, **k))
bx = lambda x, y, z: C(type='box', size=[x, y, z])
ITEMS = dict(tent_human=P_(tent_human, hsph(2.7), notes='door faces +Z'), tent_small=P_(tent_small, bx(2.5, 1.9, 3.2)), tent_hide=P_(tent_hide, hsph(2.5), faction='halftusk'), campfire=P_(campfire, hsph(.8), notes='no flames; fire origin y=0.25', fire=[0, .25, 0]),
             wagon=P_(wagon, bx(2, 2.2, 3.4), notes='pole points +Z'), wagon_broken=P_(wagon_broken, bx(2.6, 1.6, 3.6)), cart_dead=P_(cart_dead, bx(2, 1.5, 3.6)), barrel=P_(barrel, hsph(.3)), crate=P_(crate, bx(.86, .86, .86)), sacks=P_(sacks, hsph(.8)), hay=P_(hay, hsph(1.6)),
             fence=P_(fence, bx(3, 1.2, .25), length=3.0), stakes=P_(stakes, bx(3, 1.4, 1.6), length=3.0, notes='points face +Z; damages cavalry'), palisade=P_(palisade, bx(4, 3.3, .4), length=4.0), weapon_rack=P_(weapon_rack, bx(2.4, 1.6, .7)), gravestones=P_(gravestones, C(type='none')),
             standing_stone=P_(standing_stone, hsph(.8)), skull_totem=P_(skull_totem, hsph(.3), faction='halftusk'), ruin_arch=P_(ruin_arch, C(type='boxes', boxes=[C(min=[-2.2, 0, -.5], max=[-1.2, 5, .5]), C(min=[1.2, 0, -.5], max=[2.2, 4.3, .5])]), opening=[2.4, 3.9]), ruin_wall_a=P_(ruin_wall_a, bx(6, 3.4, .9)), ruin_wall_b=P_(ruin_wall_b, C(type='boxes', boxes=[C(min=[-2, 0, -.5], max=[2, 3, .5]), C(min=[1.2, 0, -3.4], max=[2.0, 2.4, 0])])), ruin_column=P_(ruin_column, hsph(.6)),
             bridge=P_(bridge, C(type='heightfield'), lods=2, deck=C(half_width=2.53, z_y=[[round(y, 2), round(deck(y), 3)] for y in np.linspace(-8, 8, 17)]), arch=C(half_span=4.7, spring_y=-1.6, crown_y=.85), notes='runs along Z, 16 m; piers go down to y=-3 so the river bed can be 1.5-3 m below the banks'),
             well=P_(well, hsph(1.0)), mantlet=P_(mantlet, bx(2.2, 2, 1.2), notes='shield side faces +Z'), log_pile=P_(log_pile, bx(2, 1.2, 2.3)), signpost=P_(signpost, hsph(.1)), brazier=P_(brazier, hsph(.4), fire=[0, 1.1, 0]))
TEXSET = dict(rubble=dict(base=512, normal=512, orm=256), stone=dict(base=1024, normal=512), rock=dict(base=512, normal=512, orm=128), thatch=dict(base=512, normal=512, orm=128), fabric=dict(normal=512), trim=dict(normal=512))
if __name__ == '__main__': build('props', ITEMS, TEXSET, sys.argv[1:] or None)
