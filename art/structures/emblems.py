"""Heraldry: emblem masks, woven banner cloths (512x1024 WebP with alpha outline) and UI emblems.  python emblems.py [faction ...]"""
import sys, json
from texlib import *
from PIL import Image
SS = 2048; GAME = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../game/assets/structures'))
P = lambda a: np.round((np.asarray(a, float) * [1, -1] * .5 + .5) * SS * 16).astype(np.int32)


class M:
    def __init__(s): s.a = np.zeros((SS, SS), np.uint8)
    def poly(s, p, v=255, mirror=False):
        for q in ([p, np.asarray(p, float) * [-1, 1]] if mirror else [p]): cv2.fillPoly(s.a, [P(q)], v, cv2.LINE_8, 4)
        return s
    def ell(s, c, r, v=255, rot=0, mirror=False):
        t = np.linspace(0, 2 * np.pi, 80); r = np.broadcast_to(r, 2); q = np.c_[np.cos(t) * r[0], np.sin(t) * r[1]]; a = np.radians(rot); q = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + c; return s.poly(q, v, mirror)
    def stroke(s, pts, w, v=255, mirror=False, n=48):
        """Tapered smooth stroke through pts, w = widths at pts."""
        pts = np.asarray(pts, float); k = np.linspace(0, 1, len(pts)); t = np.linspace(0, 1, n)
        from scipy.interpolate import CubicSpline, PchipInterpolator
        q = CubicSpline(k, pts, axis=0)(t) if len(pts) > 2 else pts[0] + (pts[1] - pts[0]) * t[:, None]; ww = PchipInterpolator(k, np.broadcast_to(w, len(pts)))(t) / 2; d = np.gradient(q, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9; nn = np.c_[-d[:, 1], d[:, 0]]
        s.poly(np.r_[q + nn * ww[:, None], (q - nn * ww[:, None])[::-1]], v, mirror); [s.ell(q[i], max(ww[i], 1e-3), v, mirror=mirror) for i in (0, -1)]; return s
    def arr(s): return s.a.astype(np.float32) / 255


def flame(x, y0, h, w, lean=0): t = np.linspace(0, 1, 30); L = np.c_[x - w * (1 - t) ** .7 * np.sin(np.pi * np.clip(t * .75 + .25, 0, 1)) + lean * t ** 2 + .05 * np.sin(t * 7) * t, y0 + h * t]; Rr = np.c_[x + w * (1 - t) ** .7 * np.sin(np.pi * np.clip(t * .75 + .25, 0, 1)) + lean * t ** 2 + .05 * np.sin(t * 7) * t, y0 + h * t]; return np.r_[L, Rr[::-1]]


def ashkeep():
    f = M(); [f.poly(flame(x, -.92, h, w, l)) for x, h, w, l in ((-.70, .75, .16, -.10), (-.47, 1.12, .18, .08), (-.2, .62, .17, -.05), (.06, .74, .17, .06), (.3, .6, .17, -.04), (.50, 1.05, .18, -.06), (.72, .82, .15, .10))]; f.poly([(-.82, -.92), (.86, -.92), (.70, -.99), (-.66, -.99)])
    g = M(); [g.poly(flame(x, -.92, h, w, l)) for x, h, w, l in ((-.47, .58, .07, .05), (.50, .55, .07, -.03), (.06, .36, .07, .02), (-.70, .35, .05, 0), (.72, .38, .05, 0))]
    t = M(); t.poly([(-.36, -.62), (.36, -.62), (.27, .42), (-.27, .42)]); t.poly([(-.40, .40), (.40, .40), (.44, .62), (-.44, .62)])
    for x in (-.44, -.11, .22): t.poly([(x, .60), (x + .22, .60), (x + .22, .92), (x, .92)])
    t.poly([(-.12, -.63), (.12, -.63), (.12, -.30), (-.12, -.30)], 0).ell((0, -.30), .12, 0)
    for y in (.04,): t.poly([(-.035, y), (.035, y), (.035, y + .24), (-.035, y + .24)], 0)
    t.poly([(-.5, .385), (.5, .385), (.5, .405), (-.5, .405)], 0)
    for y, xs in ((-.2, (-.22, .22)), (-.44, (-.24, .24)), (.18, (-.18, .18)), (-.02, (-.13, .15))): [t.poly([(x - .055, y), (x + .055, y), (x + .055, y + .016), (x - .055, y + .016)], 0) for x in xs]
    return [(f, 'b'), (g, 'c'), (t, 'a')], dict(outline=.045)


def halftusk():
    t = M(); a = np.linspace(0, 1, 60); an = np.radians(-128 + 178 * a); C = np.c_[-.16 + .62 * np.cos(an) * 1.0, .02 + .72 * np.sin(an)]; w = np.interp(a, [0, .1, .55, 1], [.40, .47, .36, .03]); d = np.gradient(C, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; A, B = C + n * w[:, None] / 2, C - n * w[:, None] / 2; k = 34
    jag = lambda q: [B[q] + (A[q] - B[q]) * u + d[q] * v for u, v in ((.0, .0), (.14, .10), (.27, -.03), (.42, .12), (.56, .0), (.70, .15), (.85, .02), (1., .06))]
    t.poly(np.r_[A[:k + 1], jag(k)[::-1], B[:k + 1][::-1]]); t.ell(C[0], (.05, .20), rot=float(np.degrees(np.arctan2(d[0][1], d[0][0]))))
    # snapped-off point, knocked loose
    m = M(); q = np.r_[jag(k), A[k + 1:], B[k + 1:][::-1]]; ct = q.mean(0); r = np.radians(-24); q = (q - ct) @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]]) + ct + [-.01, .25]; m.poly(q)
    b = M(); [b.poly([A[q] + n[q] * .03, A[q + 5] + n[q + 5] * .03, B[q + 5] - n[q + 5] * .03, B[q] - n[q] * .03]) for q in (4, 12)]
    c = M(); [c.stroke([p0, p1, p2], [.0, .022, .0]) for p0, p1, p2 in ((C[19] + n[19] * .2, C[23] + n[23] * .05, C[28] + n[28] * .09), (C[25] - n[25] * .16, C[29] - n[29] * .02, C[33] - n[33] * .06))]
    t.a = np.where(c.a > 0, 0, t.a); t.a = np.where(b.a > 0, 0, t.a); bb = M(); [bb.poly([A[q] + n[q] * .012, A[q + 4] + n[q + 4] * .012, B[q + 4] - n[q + 4] * .012, B[q] - n[q] * .012]) for q in (5, 13)]
    # claw slashes
    s = M(); [s.stroke([(x, .28 - i * .05), (x + .10, -.22), (x + .04, -.86 + i * .08)], [.02, .12, .01]) for i, x in enumerate((-.92, -.70))]; [s.stroke([(x, .55 - i * .1), (x + .06, .05), (x - .04, -.55 - .1 * i)], [.015, .11, .01]) for i, x in enumerate((.72, .92))]
    return [(s, 'b'), (t, 'a'), (m, 'a'), (bb, 'c')], dict(outline=.05)


def sylvan():
    a = M(); a.stroke([(.07, -.62), (.30, -.50), (.62, -.18), (.74, .28), (.60, .78)], [.13, .12, .10, .085, .02], mirror=True)
    for p, w in (([(.40, -.42), (.60, -.52), (.80, -.44)], [.085, .06, .015]), ([(.66, -.08), (.86, -.08), (.97, .10)], [.085, .06, .012]), ([(.745, .22), (.90, .36), (.94, .60)], [.075, .055, .012]), ([(.71, .46), (.62, .60), (.42, .70)], [.06, .045, .012]), ([(.55, -.26), (.52, -.05), (.42, .06)], [.07, .05, .01])): a.stroke(p, w, mirror=True)
    a.ell((0, -.62), (.12, .15)); a.poly([(-.05, -.70), (.05, -.70), (0, -.98)]); a.ell((0, -.60), (.045, .06), 0)
    s = M()
    for i in range(8):
        r = .50 if i % 2 == 0 else .30; an = i * np.pi / 4; t = np.linspace(0, 1, 24); w = (.115 if i % 2 == 0 else .075) * np.sin(np.pi * t ** .8); L = np.c_[w, .05 + r * t]; q = np.r_[L, (L * [-1, 1])[::-1]]; R = np.array([[np.cos(an), np.sin(an)], [-np.sin(an), np.cos(an)]]); s.poly(q @ R + [0, .14]); 
        s.stroke(np.array([[0, .10], [0, .05 + r * .86]]) @ R + [0, .14], [.020, .004], 0)
    s.ell((0, .14), .085); s.ell((0, .14), .045, 0); return [(a, 'a'), (s, 'b')], dict(outline=.035)


def khazdur():
    m = M(); m.poly([(-1.0, -.78), (-.62, -.10), (-.50, -.24), (-.12, .42), (0, .22), (.10, .40), (.46, -.20), (.60, -.06), (1.0, -.78)])
    for p in ([(-.62, -.10), (-.50, -.24), (-.47, -.30), (-.56, -.38), (-.60, -.30), (-.70, -.36), (-.76, -.34)], [(-.12, .42), (0, .22), (.10, .40), (.24, .18), (.15, .02), (.07, .12), (-.03, -.06), (-.13, .08), (-.24, .22)], [(.60, -.06), (.71, -.26), (.60, -.30), (.54, -.22), (.49, -.27), (.46, -.20)]): 
        q = np.asarray(p); c = q.mean(0); m.poly(c + (q - c) * 1.0, 0)
    sn = M(); [sn.poly(np.mean(p, 0) + (np.asarray(p) - np.mean(p, 0)) * .84) for p in ([(-.62, -.10), (-.50, -.24), (-.47, -.30), (-.56, -.38), (-.60, -.30), (-.70, -.36), (-.76, -.34)], [(-.12, .42), (0, .22), (.10, .40), (.24, .18), (.15, .02), (.07, .12), (-.03, -.06), (-.13, .08), (-.24, .22)], [(.60, -.06), (.71, -.26), (.60, -.30), (.54, -.22), (.49, -.27), (.46, -.20)])]
    for x0 in (-.98,): m.poly([(-1, -.80), (1, -.80), (1, -.84), (-1, -.84)], 0)
    [m.poly([(x, -.98), (x + .22, -.98), (x + .22, -.87), (x, -.87)]) for x in np.linspace(-.98, .76, 8)]
    h = M(); h.poly([(-.062, -.70), (.062, -.70), (.062, .62), (-.062, .62)]); h.poly([(-.46, .50), (-.38, .44), (.38, .44), (.46, .50), (.46, .90), (.38, .96), (-.38, .96), (-.46, .90)]); h.poly([(-.09, -.70), (.09, -.70), (.05, -.82), (-.05, -.82)])
    for x in (-.27, .27): h.poly([(x - .018, .42), (x + .018, .42), (x + .018, .98), (x - .018, .98)], 0)
    h.poly([(0, .60), (.09, .70), (0, .80), (-.09, .70)], 0); [h.stroke([(-.07, y), (.07, y + .06)], [.018, .018], 0) for y in (-.62, -.50, -.38)]; return [(m, 'b'), (sn, 'c'), (h, 'a')], dict(outline=.05)


def hollow():
    s = M(); s.ell((0, .02), (.52, .50)); s.poly([(-.47, -.06), (.47, -.06), (.36, -.42), (.27, -.46), (.25, -.80), (.12, -.90), (-.12, -.90), (-.25, -.80), (-.27, -.46), (-.36, -.42)])
    s.ell((.215, -.02), (.155, .17), 0, 12, True); s.poly([(0, -.17), (.075, -.38), (.02, -.35), (0, -.40), (-.02, -.35), (-.075, -.38)], 0)
    s.poly([(-.23, -.555), (.23, -.555), (.22, -.585), (-.22, -.585)], 0); [s.poly([(x - .010, -.50), (x + .010, -.50), (x + .010, -.70), (x - .010, -.70)], 0) for x in np.linspace(-.17, .17, 5)]; s.stroke([(.10, .46), (.16, .34), (.09, .24), (.15, .14)], [.02, .022, .016, 0], 0); s.poly([(.30, -.36), (.38, -.30), (.27, -.52)], 0, True)
    e = M(); e.ell((.205, -.03), (.045, .05), mirror=True)
    c = M(); B = [(-.56, .34), (-.70, .84), (-.42, .60), (-.30, .98), (-.14, .62), (0, 1.0), (.14, .62), (.30, .98), (.42, .60), (.70, .84), (.56, .34)]; low = np.c_[np.linspace(.56, -.56, 20), .34 - .13 * np.cos(np.linspace(.56, -.56, 20) / .56 * np.pi / 2) + .10]; c.poly(np.r_[B, low]); [c.poly([(x, y + .055), (x + .035, y), (x, y - .055), (x - .035, y)], 0) for x, y in ((0, .52), (.27, .50), (-.27, .50), (.47, .47), (-.47, .47))]
    q = M(); q.stroke([(-.58, .34), (0, .27), (.58, .34)], [.035] * 3); c.a = np.where(q.a > 0, 0, c.a); return [(s, 'a'), (e, 'b'), (c, 'c')], dict(outline=.045)


def horned():
    h = M(); an = np.linspace(-.55 * np.pi, 1.02 * np.pi, 9); q = np.c_[.56 + .33 * np.cos(an), .50 + .36 * np.sin(an)]; h.stroke(np.r_[[(.20, .16)], q], np.r_[.17, np.linspace(.20, .02, 9)], mirror=True, n=120)
    for t in np.linspace(-.42, .55, 8): a = t * np.pi; c = np.array([.56 + .33 * np.cos(a), .50 + .36 * np.sin(a)]); d = np.array([np.cos(a), np.sin(a)]) * .13; h.stroke([c - d, c + d], [.016, .016], 0, True)
    s = M(); s.poly([(-.27, .30), (0, .36), (.27, .30), (.36, .10), (.25, -.08), (.17, -.45), (.20, -.72), (.10, -.86), (-.10, -.86), (-.20, -.72), (-.17, -.45), (-.25, -.08), (-.36, .10)]); s.ell((.21, .05), (.085, .065), 0, -28, True); s.poly([(.035, -.52), (.10, -.62), (.085, -.76), (.03, -.70)], 0, True); s.stroke([(0, .24), (.03, .10), (-.02, -.02), (.0, -.20)], [0, .02, .016, 0], 0); s.stroke([(.08, -.16), (.10, -.34)], [.02, .0], 0, True)
    r = M(); r.ell((0, -.86), (.12, .12)); r.ell((0, -.86), (.075, .075), 0); m = M(); m.ell((0, .19), (.05, .05)); s.ell((0, .19), (.075, .075), 0) if False else None; return [(h, 'b'), (s, 'a'), (r, 'c')], dict(outline=.045)


def free():
    b = M(); b.stroke([(.02, .52), (-.03, .28), (0, -.08), (.0, -.42)], [.20, .34, .36, .14]); b.ell((.05, .60), (.150, .130), rot=-8); b.poly([(.10, .70), (.24, .655), (.42, .56), (.44, .515), (.36, .535), (.15, .50)]); b.stroke([(-.06, .5), (.0, .36)], [.2, .22])
    for a, l in ((0, .54), (.24, .52), (-.24, .52), (.47, .45), (-.47, .45)): Rm = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); b.poly(np.array([(-.04, 0), (.04, 0), (.082, -l * .84), (0, -l), (-.082, -l * .84)]) @ Rm.T + [0, -.40])
    for sx in (-1, 1):   # wings displayed: fanned primaries + coverts
        root = np.array([sx * .10, .20]); wr = np.array([sx * .56, .46]); b.stroke([root, (sx * .30, .40), wr], [.30, .25, .10])
        for k in range(10):
            t = k / 9; st = root + (wr - root) * (.15 + .85 * (1 - t) ** .75); a = np.radians(56 - 122 * t ** .92); L = .50 - .06 * t - .10 * t ** 3; dd = np.array([sx * np.cos(a), np.sin(a)]); e = st + dd * L; b.stroke([st, (st + e) / 2 + np.array([0, .02]), e], [.10, .118, .024])
        for i in range(5): p = root + (wr - root) * (.2 + .17 * i) + [0, -.03]; b.stroke([p, p + [sx * .10, -.10]], [.018, .0], 0)
        b.stroke([(sx * .06, -.36), (sx * .15, -.50), (sx * .20, -.60)], [.06, .04, .03]); [b.stroke([(sx * .20, -.60), (sx * .20 + u, -.70)], [.03, .008]) for u in (-.06, .0, .07)]
    b.ell((.085, .625), .026, 0); b.stroke([(.17, .585), (.36, .545)], [.012, .006], 0); [b.stroke([(x, y), (x + .02, y - .10)], [.016, .0], 0) for x, y in ((-.06, .30), (.05, .24), (-.03, .10), (.06, .04), (0, -.10))]
    b.a = cv2.warpAffine(b.a, np.float32([[.93, 0, SS * .035], [0, .93, SS * .035]]), (SS, SS)); return [(b, 'a')], dict(outline=0.)


EMB = dict(ashkeep=ashkeep, halftusk=halftusk, sylvan=sylvan, khazdur=khazdur, hollow=hollow, horned=horned, free=free)
# field, second field, trim, stitch + emblem colours a b c (sRGB 0-1)
COL = dict(ashkeep=dict(f=(.56, .075, .085), g=(.40, .045, .06), t=(.80, .60, .22), s=(.95, .82, .5), a=(.90, .70, .28), b=(.86, .40, .10), c=(.97, .78, .34)),
           halftusk=dict(f=(.085, .36, .36), g=(.075, .075, .08), t=(.09, .085, .085), s=(.70, .62, .48), a=(.88, .81, .65), b=(.055, .06, .065), c=(.38, .35, .33)),
           sylvan=dict(f=(.075, .245, .14), g=(.05, .17, .10), t=(.74, .78, .77), s=(.35, .5, .4), a=(.82, .86, .86), b=(.70, .80, .56), c=(.9, .9, .8)),
           khazdur=dict(f=(.215, .275, .365), g=(.145, .185, .25), t=(.72, .42, .23), s=(.92, .70, .48), a=(.84, .52, .29), b=(.56, .315, .175), c=(.80, .81, .82)),
           hollow=dict(f=(.125, .085, .165), g=(.075, .05, .10), t=(.66, .62, .50), s=(.35, .28, .42), a=(.83, .79, .66), b=(.60, .24, .86), c=(.70, .60, .36)),
           horned=dict(f=(.68, .44, .145), g=(.36, .075, .06), t=(.36, .075, .06), s=(.86, .74, .5), a=(.89, .83, .69), b=(.30, .06, .05), c=(.72, .55, .28)),
           free=dict(f=(.88, .85, .77), g=(.80, .765, .68), t=(.62, .57, .48), s=(.40, .36, .30), a=(.055, .055, .065), b=(.1, .1, .1), c=(.8, .6, .2)))
W, HH = 512, 1024


def outline(name):
    """Alpha outline at 2x, unit coords x 0..1, y 0 (bar) .. 2 (bottom)."""
    k = 2; a = np.zeros((HH * k, W * k), np.uint8); g = rng(sum(map(ord, name))); pp = lambda q: cv2.fillPoly(a, [np.round(np.asarray(q) * W * k * 16).astype(np.int32)], 255, cv2.LINE_8, 4); e = .015
    cut = lambda q: cv2.fillPoly(a, [np.round(np.asarray(q) * W * k * 16).astype(np.int32)], 0, cv2.LINE_8, 4)
    if name == 'ashkeep': pp([(e, 0), (1 - e, 0), (1 - e, 1.97), (.5, 1.66), (e, 1.97)])
    elif name == 'halftusk':
        x = np.linspace(e, 1 - e, 12); y = 1.62 + .30 * (np.arange(12) % 2) + g.uniform(-.09, .09, 12); pp(np.r_[[(e, 0), (1 - e, 0)], np.c_[x, y][::-1]]); [cut([(c + dx * .02, d) for dx, d in ((0, y0), (1, y0 + .06), (.3, y0 + .16), (-1, y0 + .05))]) for c, y0 in ((.12, 1.46), (.86, 1.38))]
    elif name == 'sylvan': t = np.linspace(0, 1, 40); L = np.c_[.5 - .485 * np.cos(t * np.pi / 2) ** .8, 1.42 + .56 * t ** 1.0]; L[:, 1] -= .10 * np.sin(t * np.pi * 2); pp(np.r_[[(1 - e, 0), (e, 0)], L, (L * [-1, 1] + [1, 0])[::-1]])
    elif name == 'khazdur': pp([(e, 0), (1 - e, 0), (1 - e, 1.60), (.82, 1.60), (.82, 1.76), (.64, 1.76), (.5, 1.96), (.36, 1.76), (.18, 1.76), (.18, 1.60), (e, 1.60)])
    elif name == 'hollow':
        x = np.linspace(e, 1 - e, 90); y = 1.62 + .20 * np.sin(x * 17 + 1) + .09 * np.sin(x * 41) + g.uniform(-.03, .03, 90); pp(np.r_[[(e, 0), (1 - e, 0)], np.c_[x, np.minimum(y, 1.97)][::-1]]); [cut(np.c_[c + g.uniform(.007, .016) * np.array([0, 1, .4, -.6]), [y0, y0 + .2, 2, 2]]) for c, y0 in ((.23, 1.40), (.49, 1.5), (.71, 1.30), (.88, 1.45))]; [cut([(cx + r * np.cos(t) * (1 + .3 * np.sin(3 * t)), cy + r * 1.5 * np.sin(t)) for t in np.linspace(0, 6.28, 20)]) for cx, cy, r in ((.13, 1.24, .022), (.83, .30, .016), (.62, 1.44, .02))]
    elif name == 'horned': 
        q = [(e, 0), (1 - e, 0), (1 - e, 1.6)]; 
        for i in (2, 1, 0): c = e + (1 - 2 * e) * (i + .5) / 3; w = (1 - 2 * e) / 6; q += [(c + w, 1.58), (c + w * .75, 1.78), (c, 1.95 - .10 * (i != 1)), (c - w * .75, 1.78), (c - w + .004, 1.58)]
        pp(q)
    else: pp([(e, 0), (1 - e, 0), (1 - e, 1.86), (.5, 1.96), (e, 1.86)])
    # frayed threads at the bottom
    fr = fnoise(HH * k, W * k, 3, 60, beta=.7, seed=77)[0] * (5 if name not in ('hollow', 'halftusk') else 10); m = remap(np.pad(a, ((0, 64), (0, 0))).astype(np.float32), np.zeros((HH * k + 64, W * k), np.float32), np.maximum(fr, 0)[None] * (np.arange(HH * k + 64)[:, None] > 600))[:HH * k]; m[-3:] = 0; return m / 255


def banner(name):
    C = {k: np.array(v) for k, v in COL[name].items()}; layers, opt = EMB[name](); k = 2; al = outline(name); al = cv2.resize(al.astype(np.float32), (W, HH), interpolation=cv2.INTER_AREA); al[0] = al[0] * 0 + al[2]
    g = rng(5 + len(name)); y, x = np.mgrid[0:HH, 0:W].astype(float); sd = ndi.distance_transform_edt(np.pad(al > .5, ((6, 0), (0, 0)), 'edge'))[6:]
    # ---- field designs
    col = np.broadcast_to(C['f'], (HH, W, 3)).copy()
    if name == 'ashkeep': col = mix(col, C['g'], ((x // 1 > W / 2)).astype(float)); 
    elif name == 'halftusk': 
        jx = fnoise(HH, W, 60, beta=1.8, seed=3) * 14; tri = np.abs(((y + jx * .6) / 74) % 2 - 1); ed = np.minimum(x, W - 1 - x); col = mix(col, C['g'], smooth(0, 3, 26 + tri * 58 - ed)); col = mix(col, C['g'], smooth(0, 6, y + jx - 1.44 * 512)); col = mix(col, C['f'] * 1.1, smooth(0, 3, 9 - np.abs(((y - 780 + jx) % 60) - 30)) * (y > 1.44 * 512 + 20))
    elif name == 'sylvan': d = np.abs(((x - W / 2) / 44 + y / 88) % 1 - .5) + np.abs(((x - W / 2) / 44 - y / 88) % 1 - .5); col = mix(col, C['g'], smooth(.46, .52, d) * .8); lf = np.hypot(((x - W / 2 + 22) % 44 - 22) / 3.2, ((y + 0) % 88 - 44) / 8); col = mix(col, C['t'] * .72, smooth(1.1, .8, lf) * .55)
    elif name == 'khazdur': 
        ky = (y + np.abs(x - W / 2) * .8); col = mix(col, C['g'], ((ky // 58) % 2 == 0) * .85); bx = np.maximum(np.abs((x - W / 2)), 0); kn = (np.abs(((x) % 32) - 16) + np.abs(((y - 1290 / 2 * 2) % 32) - 16)); band_ = (y > 700) & (y < 764); col[band_] = mix(col, C['b'], smooth(12, 10, np.abs(kn - 13) * 1.) * .0 + 1.)[band_] * .8; col = np.where((band_ & (np.abs(kn - 14) < 4))[..., None], C['a'], col)
    elif name == 'hollow': col = mix(col, C['g'], n01(fnoise(HH, W, 200, 500, beta=2, seed=9), 1.3)); st = np.abs(((x + 6 * np.sin(y / 90)) / 64) % 1 - .5) < .035; col = np.where(st[..., None] & (y > 740)[..., None], C['t'] * .5, col)
    elif name == 'horned': b1 = (y > 690) & (y < 790); z = np.abs((x / 64) % 1 - .5) * 2 * 50; col[b1] = C['g']; col = np.where((b1 & (np.abs((y - 700) - z - 14) < 12))[..., None], C['f'] * 1.15, col); b2 = (y < 84); col[b2] = C['g']; col = np.where((b2 & (np.abs((x / 42) % 1 - .5) * 42 < (y - 34) * .5) & (y < 72))[..., None], C['f'], col)
    elif name == 'free': col = mix(col, C['g'], (np.abs(x - W / 2) > W * .36).astype(float) * .55)
    hgt = np.zeros((HH, W))
    # ---- trim band following the outline
    tw = dict(ashkeep=20, halftusk=0, sylvan=13, khazdur=22, hollow=9, horned=14, free=16)[name]
    if tw:
        inb = smooth(tw + 1, tw - 1, sd); tc = C['t'] * (1 + .14 * np.sin((x + y) * np.pi / 5))[..., None]
        if name == 'khazdur': tc = np.where(((np.maximum(x % 22, y % 22) < 11) | (np.minimum(x % 22, y % 22) > 14))[..., None], C['t'], C['t'] * .55)
        if name == 'ashkeep': tc = np.where((np.hypot(x % 20 - 10, y % 20 - 10) < 4)[..., None], C['f'] * .8, tc)
        col = mix(col, tc, inb); hgt += inb * 3; col = mix(col, col * .55, np.exp(-((sd - tw - 1.5) / 1.6) ** 2) * .8)
        stc = np.exp(-((sd - tw - 5) / 1.1) ** 2) * (np.sin((x + y * 1.01) * .75) > -.1); col = mix(col, C['s'], stc * .85); hgt += stc * 1.2
    else: stc = np.exp(-((sd - 9) / 1.6) ** 2) * (np.sin((x * .8 + y) * .33) > .1); col = mix(col, C['s'], stc * .8); hgt += stc * 2
    # ---- emblem applique
    es = dict(ashkeep=390, halftusk=400, sylvan=420, khazdur=390, hollow=390, horned=410, free=430)[name]; cy = dict(ashkeep=430, halftusk=400, sylvan=420, khazdur=400, hollow=400, horned=400, free=440)[name]
    def place(a): r = cv2.resize(a.astype(np.float32), (es, es), interpolation=cv2.INTER_AREA); o = np.zeros((HH, W), np.float32); o[cy - es // 2:cy - es // 2 + es, (W - es) // 2:(W - es) // 2 + es] = r; return o
    un = np.zeros((SS, SS), np.uint8)
    for m, c in layers: un = np.maximum(un, m.a)
    if opt['outline']:
        kk = int(opt['outline'] * SS / 2) | 1; d = cv2.dilate(un, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))); o = place(d / 255.); dk = C['g'] * .38 if name != 'horned' else np.array([.20, .035, .03]); dk = C['t'] * .9 if name == 'halftusk' else dk; col = mix(col, dk, o); hgt += o * 1.5; de = ndi.distance_transform_edt(o > .5); 
    for m, c in layers:
        a = place(m.arr()); di = ndi.distance_transform_edt(a > .5); sat = np.sin((x * .55 + y * 1.0) * 1.35 + fnoise(HH, W, 20, beta=1.5, seed=31) * .7); cc = C[c] * (1 + .10 * sat + .10 * fnoise(HH, W, 60, beta=1.6, seed=32))[..., None]; cc = mix(cc, cc * .66, np.exp(-(di / 2.2) ** 2) * .8); cc = mix(cc, np.minimum(cc * 1.22 + .03, 1), np.exp(-((di - 5) / 2.0) ** 2) * .45); col = mix(col, cc, a); hgt += a * (2.4 + .5 * sat)
    # ---- weave, folds, wear
    wv = np.sin(x * np.pi / 1.5) * .5 + np.sin(y * np.pi / 1.5 + (x // 2) * np.pi) * .5; sl = fnoise(HH, W, 2, 60, beta=.7, seed=41) + fnoise(HH, W, 60, 2, beta=.7, seed=42); col = col * (1 + .05 * wv + .035 * sl)[..., None]
    fold = fnoise(HH, W, 110, 900, beta=2.4, seed=43); col = col * (1 + .07 * fold)[..., None]
    fade = n01(fnoise(HH, W, 260, beta=1.9, seed=44), 1); col = mix(col, col.mean(-1, keepdims=True) * .4 + col * .68 + .02, fade * .38)
    dirt = smooth(1.0, 2.05, y / 512 + .16 * fnoise(HH, W, 120, beta=1.7, seed=45)); col = mix(col, col * [.60, .54, .45] + [.03, .025, .015], dirt * (.62 if name != 'free' else .4)); st = smooth(1.3, 2.4, fnoise(HH, W, 90, beta=1.8, seed=46)); col = mix(col, col * [.70, .64, .55], st * .55)
    sh = np.clip(1 - np.maximum(0, blur(hgt, 2.5, False) - hgt) * .16, .5, 1); li = (hgt - np.roll(np.roll(hgt, 2, 0), 2, 1)); col = col * sh[..., None] * (1 + np.clip(li, -2, 2) * .045)[..., None]; col = col * (.72 + .28 * smooth(0, 5, sd))[..., None]
    top = smooth(26, 20, y); col = mix(col, col * .72, top * (np.abs(y - 22) < 3)); col = np.clip(col, 0, 1); rgba = np.dstack([col, al]); im = Image.fromarray((rgba * 255 + .5).astype(np.uint8), 'RGBA')
    im.save(f'{GAME}/banner_{name}.webp', quality=76, method=6, alpha_quality=80, exact=True); im.save(f'{OUT}/banner_{name}.png')
    # ---- UI emblem: white, inner layers separated by a gap
    A = np.zeros((SS, SS), np.float32)
    for m, c in layers:
        gap = cv2.dilate(m.a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))).astype(np.float32) / 255 * (cv2.morphologyEx(m.a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))) >= 0); A = A * (1 - gap) + 0; v = dict(a=1., b=.86, c=1.)[c]; A = np.maximum(A, m.arr() * v)
    A = cv2.resize(np.pad(A, 60), (256, 256), interpolation=cv2.INTER_AREA); e = np.dstack([np.ones((256, 256, 3)), np.clip(A, 0, 1)]); im = Image.fromarray((e * 255 + .5).astype(np.uint8), 'RGBA'); im.save(f'{GAME}/emblem_{name}.webp', lossless=True, method=6, exact=True)
    return rgba, e


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); ns = sys.argv[1:] or list(EMB); B, E = [], []
    for n in ns:
        r, e = banner(n); bg = np.full((HH, W, 3), [.42, .47, .50]); B.append(np.hstack([bg * (1 - r[..., 3:]) + r[..., :3] * r[..., 3:], np.full((HH, 24, 3), .42)])); b2 = np.full((256, 256, 3), .16); E.append(b2 * (1 - e[..., 3:]) + e[..., 3:])
        print(n, os.path.getsize(f'{GAME}/banner_{n}.webp'), os.path.getsize(f'{GAME}/emblem_{n}.webp'))
    im = np.hstack(B); e = np.hstack([np.pad(q, ((12, 12), (140, 140), (0, 0)), constant_values=.42) for q in E])[:, :im.shape[1]]; Image.fromarray((np.vstack([im, e]) * 255).astype(np.uint8)).save(f'{OUT}/banners_sheet.png')
