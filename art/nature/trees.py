"""Builds trees/<species>.glb: LOD0, LOD1 (bark + leaf cards) and LOD2 (impostor cards rendered in Blender from LOD0).
usage: python trees.py [species...] [--fast]"""
import os, sys, json, time, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.tex import *
from lib import glb, bl, leafcards, bark
from lib.grow import *
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")); OUT = ROOT + "/game/assets/nature/trees/"
FAST = "--fast" in sys.argv; CACHE = os.path.join(bl.TMP, "nature_cards"); os.makedirs(CACHE, exist_ok=True)

def poly(*p, n=8, r=None, wob=.0):
    """smooth polyline through control points"""
    from scipy.interpolate import CubicSpline
    p = np.array(p, float); t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); q = np.linspace(0, t[-1], n * (len(p) - 1) + 1); o = CubicSpline(t, p)(q) if len(p) > 2 else np.stack([np.interp(q, t, p[:, k]) for k in range(3)], 1)
    if r is not None and wob: o[2:] += np.cumsum(r.normal(0, wob, (len(o) - 2, 3)) * [1, .2, 1], 0)
    return o

def flare(amp, k, hgt, ph=0.): return lambda th, y: 1 + np.exp(-max(y, -.2) / hgt) * amp * (.35 + .65 * np.clip(np.cos(k * th + ph + .6 * np.sin(th * 2 + ph)), -.15, 1) ** 1.0) + .05 * np.sin(3 * th + y * .9) + .03 * np.sin(5 * th - y * .5)

def oak(r):
    H = 13.; B = [(0, 9.6, 0, 3.4, 3.3, 3.3), (4.1, 7.6, 1.0, 2.7, 2.2, 2.6), (-3.9, 7.1, 1.6, 2.8, 2.1, 2.6), (.8, 7.2, -4.1, 2.8, 2.1, 2.5), (-1.6, 6.5, 4.0, 2.5, 1.8, 2.3), (-2.7, 9.6, -2.3, 2.2, 2.0, 2.1), (2.7, 10.2, 2.4, 2.0, 1.8, 2.1), (4.6, 5.6, -1.6, 1.6, 1.1, 1.5), (-4.6, 5.3, -1.4, 1.6, 1.1, 1.6), (2.5, 5.4, 3.9, 1.5, 1.0, 1.5)]
    f = (-.12, 2.7, .10); W = dict(n=6, r=r, wob=.045)
    s = Skel([poly((0, 0, 0), (.16, 1.3, .05), f, n=5), poly(f, (1.0, 3.5, .1), (2.2, 5.2, .9), (4.0, 6.6, .7), **W), poly(f, (-1.1, 3.6, .7), (-2.1, 5.3, .8), (-3.7, 6.2, 1.7), **W), poly((.0, 3.2, .0), (.5, 4.3, -1.1), (.2, 5.6, -2.3), (.9, 6.6, -3.8), **W), poly((-.1, 3.3, .1), (-.5, 4.9, .3), (.1, 6.6, .2), (-.2, 9.6, .1), **W), poly((-.2, 3.7, .2), (-.5, 4.7, 1.5), (-1.3, 5.7, 2.9), **W), poly((1.4, 4.0, .3), (2.9, 4.7, -.7), (4.3, 5.2, -1.4), **W), poly((-1.2, 3.9, .6), (-2.8, 4.5, -.4), (-4.3, 4.9, -1.2), **W)])
    s.colonize(blobs(r, 3000, B), .40, 2.6, .60, r, (0, .06, 0), .24, .45, ymin=2.9); s.finish(.62, .013)
    return dict(s=s, H=H, B=B, sides=lambda q, t: 14 if t else 8 if q > .22 else 6 if q > .12 else 4 if q > .05 else 3, tol=.085, flare=flare(.62, 5, .6), size=1.22, n=(1480, 380), k1=1.75, crad=.055, collide=.65)
def birch(r):
    H = 14.5; B = [(.1, 9.4, 0, 2.3, 4.6, 2.3), (.9, 7.0, .6, 1.7, 2.6, 1.6), (-.9, 6.6, -.5, 1.8, 2.5, 1.7), (.2, 12.4, .1, 1.2, 2.0, 1.2), (.2, 5.6, -1.1, 1.3, 1.7, 1.2)]
    s = Skel([poly((0, 0, 0), (.18, 3.6, .1), (-.10, 7.5, .0), (.22, 13.6, .08), n=10), poly((.12, 1.9, .06), (-.7, 5.2, -.5), (-1.2, 9.6, -.7), n=8)])
    s.colonize(blobs(r, 1500, B), .38, 2.2, .60, r, (0, .28, 0), .14, .5, ymin=3.0); s.finish(.19, .008)
    return dict(s=s, H=H, B=B, sides=lambda q, t: 9 if t else 7 if q > .09 else 4 if q > .035 else 3, tol=.07, flare=flare(.35, 4, .25), size=1.10, n=(1400, 370), k1=1.75, crad=.05, collide=.25, card=dict(droop=.75, out=.45, up=.1, rnd=.35, face_up=.2, grow=.35))
def pine(r):
    H = 17.; s = Skel([poly((0, 0, 0), (.08, 6, .05), (-.05, 12, .03), (.05, 16.6, 0), n=14)]); T = s.n0 = len(s.p); y = 2.6; k = 0; A = []; n = 0
    while y < 16.2:
        f = (y - 2.2) / 14.4; L = 4.1 * (1 - f) ** .82 * (.62 + .38 * min(1, f / .13)) + .22; m = 5 if f < .8 else 4; base = r.random() * 6.28
        for q in range(m):
            a = base + q * 6.283 / m + r.normal(0, .22); l = L * r.uniform(.74, 1.14); yy = y + r.normal(0, .14); i = int(np.argmin(np.abs(np.array([p[1] for p in s.p[:T]]) - yy))); par = i; d0 = np.array([np.cos(a), 0, np.sin(a)]); side = np.array([-d0[2], 0, d0[0]]); st = max(3, int(l / .42)); bend = r.normal(0, .10); sag = .26 * (1 - f) + .04; prev = s.p[i]
            for j in range(1, st + 1):
                t = j / st; p = s.p[i] + d0 * l * t + side * bend * l * t * t + np.array([0, l * (.30 * f * t - sag * np.sin(t * 2.3) * 1.0 + .17 * t ** 3), 0]); s.p.append(p); s.par.append(par); par = len(s.p) - 1
                if j >= 1 and l > .9 and j < st:       # laterals
                    for sd in (-1, 1): l2 = l * .42 * (1 - t * .75) * r.uniform(.7, 1.2); e = norm(norm(p - prev) + side * sd * 1.05) * l2; s.p.append(p + e * .5 + [0, -.03 * l2, 0]); s.par.append(par); s.p.append(p + e + [0, -.10 * l2, 0]); s.par.append(len(s.p) - 2)
                prev = p
        y += .86 * (1 - .52 * f) * r.uniform(.85, 1.12); k += 1
    s.finish(.27, .008, 0); return dict(s=s, H=H, B=[(0, 1.5, 0, 4.4, 15.5, 4.4)], sides=lambda q, t: 9 if t else 4 if q > .045 else 3, tol=.09, flare=flare(.4, 5, .3), size=1.35, n=(1450, 380), k1=1.65, crad=.06, collide=.3, frond=True)
def dead(r):
    H = 9.5; B = [(.4, 6.6, 0, 3.0, 2.6, 2.6), (-1.9, 5.8, .9, 1.7, 1.9, 1.6), (1.4, 5.0, -1.6, 1.8, 1.4, 1.5), (.2, 8.6, .3, 1.0, 1.0, 1.0)]
    s = Skel([poly((0, 0, 0), (-.22, 1.4, .1), (.15, 3.0, .0), (.55, 5.2, -.25), (.4, 7.6, .1), n=6), poly((.0, 2.3, .03), (-1.0, 3.7, .5), (-1.9, 5.4, .8), n=6)])
    s.colonize(blobs(r, 1300, B, .4), .30, 2.6, .46, r, (0, .10, 0), .36, .5, ymin=2.2); s.finish(.36, .012)
    return dict(s=s, H=H, B=B, sides=lambda q, t: 11 if t else 7 if q > .12 else 5 if q > .06 else 3, tol=.06, flare=flare(.8, 5, .4), size=.85, n=(150, 110), k1=1.35, crad=.030, collide=.4, bud=(4500, 900), card=dict(out=.2, up=.05, rnd=.25, face_up=.1, grow=1.1))
def twisted(r):
    H = 10.; th = np.linspace(0, 1, 26); tr = np.stack([.75 * np.sin(th * 7.0) * th ** .6 + .5 * th, 5.4 * th, .75 * np.cos(th * 7.0) * th ** .6 - .75 * th ** .6 * .9], 1); tr[0] = 0; top = tr[-1]
    B = [(top[0] + 2.6, 6.6, .6, 2.0, 1.3, 1.6), (top[0] - 2.8, 6.2, 1.1, 2.0, 1.4, 1.7), (.4, 7.9, -2.0, 1.9, 1.3, 1.9), (.2, 8.6, .8, 1.5, 1.1, 1.4), (-1.2, 4.6, -2.5, 1.3, .8, 1.2)]
    arm = lambda a, l, h: poly(top - [0, .5, 0], top + [np.cos(a) * l * .5, h * .15, np.sin(a) * l * .5], top + [np.cos(a + .5) * l * .95, h * .75, np.sin(a + .5) * l * .95], top + [np.cos(a + .25) * l * 1.25, h * .7, np.sin(a + .25) * l * 1.25], n=5)
    s = Skel([tr, arm(.1, 2.7, 1.7), arm(2.5, 2.8, 1.3), arm(4.3, 2.4, 2.6)]); s.colonize(blobs(r, 640, B), .30, 2.6, .55, r, (0, -.04, 0), .55, .55, ymin=3.6); s.finish(.46, .014)
    return dict(s=s, H=H, B=B, sides=lambda q, t: 13 if t else 8 if q > .16 else 6 if q > .09 else 4 if q > .045 else 3, tol=.05, flare=flare(1.15, 5, .55), twist=.55, size=.95, n=(300, 170), k1=1.45, crad=.04, collide=.55, bud=(4200, 800), card=dict(out=.5, up=.0, rnd=.5, face_up=.3, grow=.7))
def elder(r):
    H = 25.; B = [(0, 20.6, 0, 5.4, 4.0, 5.2), (6.3, 16.6, 1.5, 4.4, 2.7, 4.0), (-6.0, 16.0, 2.6, 4.4, 2.6, 4.0), (1.4, 15.8, -6.4, 4.2, 2.6, 3.9), (-3.0, 14.4, 6.3, 3.9, 2.2, 3.4), (4.6, 13.0, 5.2, 3.0, 1.7, 2.6), (-5.4, 13.0, -4.4, 3.4, 1.9, 3.0), (-3.6, 19.4, -3.0, 3.4, 2.6, 3.2)]
    f = (.15, 7.2, .1); s = Skel([poly((0, 0, 0), (.25, 3.4, .1), f, (.3, 12.5, -.2), (0, 18.5, 0), n=7), poly(f, (2.7, 10.4, .8), (5.2, 14.6, 1.4)), poly((.2, 6.2, .1), (-2.4, 9.4, 1.2), (-5.0, 14.0, 2.4)), poly((.2, 8.3, 0), (.9, 10.8, -2.5), (1.4, 14.0, -5.2)), poly((.2, 9.2, 0), (-1.2, 10.7, 2.7), (-2.6, 12.9, 5.3)), poly((.2, 7.8, 0), (-1.9, 9.7, -1.6), (-4.6, 11.8, -3.8)), poly((1.8, 9.3, .5), (3.0, 10.6, 2.8), (4.2, 11.9, 4.5))])
    s.colonize(blobs(r, 3000, B, .6), .62, 4.0, .98, r, (0, .10, 0), .18, .5, ymin=8.0); s.finish(1.45, .022)
    return dict(s=s, H=H, B=B, sides=lambda q, t: 18 if t else 9 if q > .35 else 7 if q > .2 else 5 if q > .1 else 3, tol=.17, flare=flare(1.35, 6, 1.7), twist=.10, size=1.95, n=(1450, 380), k1=1.72, crad=.09, collide=1.5, tile=2.4, card=dict(droop=.25))
def acacia(r):
    H = 7.6; B = [(0, 6.5, 0, 3.6, .75, 3.4), (3.3, 6.0, .9, 2.4, .62, 2.2), (-3.2, 6.1, 1.2, 2.4, .62, 2.3), (.4, 6.05, -3.3, 2.4, .6, 2.1), (-.6, 5.85, 3.4, 2.2, .55, 2.0), (-2.6, 5.8, -2.4, 1.8, .5, 1.7)]
    W = dict(n=6, r=r, wob=.035); f = (.05, 1.8, .1)
    s = Skel([poly((0, 0, 0), (.25, .9, .05), f, n=5), poly(f, (.9, 2.7, .1), (1.4, 4.0, .6), (2.8, 5.4, .7), **W), poly(f, (-.7, 2.9, .4), (-1.5, 3.9, .3), (-2.8, 5.4, 1.0), **W), poly((.35, 2.2, .1), (.5, 3.2, -.9), (.1, 4.4, -1.6), (.4, 5.4, -2.8), **W), poly((-.1, 2.1, .2), (.2, 3.3, .9), (-.3, 4.4, 1.5), (-.4, 5.3, 2.7), **W), poly((-.9, 3.2, .4), (-1.3, 4.1, -.8), (-2.2, 5.1, -2.0), **W), poly((.7, 2.6, .1), (.6, 4.0, .1), (.0, 5.8, .0), **W)])
    s.colonize(blobs(r, 1500, B, .3), .34, 2.2, .52, r, (0, .06, 0), .18, .45, ymin=3.4); s.finish(.30, .010)
    return dict(s=s, H=H, B=[(a, b - .5, c, d, e * 1.8, f) for a, b, c, d, e, f in B], sides=lambda q, t: 11 if t else 7 if q > .13 else 5 if q > .06 else 3, tol=.07, flare=flare(.45, 4, .3), size=1.0, n=(1450, 380), k1=1.72, crad=.045, collide=.35, card=dict(out=.55, up=.25, rnd=.3, face_up=1.0, grow=.5))
SPEC = dict(oak=oak, birch=birch, pine=pine, dead=dead, twisted=twisted, elder=elder, acacia=acacia)

def leaf_tex(k):
    p = f"{CACHE}/{k}.png"; src = os.path.getmtime(leafcards.__file__)
    if not os.path.exists(p) or os.path.getmtime(p) < src: Image.fromarray(np.concatenate([leafcards.shoot(leafcards.card(k, sd), 1, 1, (512, 512), "leaf", 20) for sd in (1, 2)], 1)).save(p)
    return np.asarray(Image.open(p))

def merge(ps):
    n = np.cumsum([0] + [len(p["pos"]) for p in ps]); return dict({k: np.concatenate([p[k] for p in ps]) for k in ("pos", "nrm", "uv", "col", "size", "cen") if all(k in p for p in ps)}, idx=np.concatenate([p["idx"] + a for p, a in zip(ps, n)]))

def foliage(t, r, n, size, tier=0):
    s, H = t["s"], t["H"]; thin = np.where((s.r < t["crad"]) & (s.plen > 0))[0]
    if t.get("frond"):
        thin = np.where(s.plen > .35)[0]; pick = thin[poisson(s.p[thin], n, r)]; c = cards(s, pick, size, H, r, t["B"], out=.25, up=.0, grow=1.0, rnd=.10, face_up=1.0, var=.12, puff=.8, taper=.45)
        P = c["pos"].reshape(-1, 4, 3); P[:, 2:, 1] -= .10 * c["size"][:, None]; ax = norm(P.mean(1) * [1, 0, 1]); up = np.zeros_like(P); up[..., 1] = .62; c["nrm"] = norm(norm(P * [1, 0, 1]) * .85 + up).reshape(-1, 3)
        k = len(pick) // 12     # top leader tuft
        return c
    pick = thin[poisson(s.p[thin], min(n, int(len(thin) * .8)), r)]
    if len(pick) < n: pick = np.concatenate([pick, r.choice(thin, n - len(pick), replace=False if len(thin) >= n - len(pick) else True)])
    return cards(s, pick, size, H, r, t["B"], **t.get("card", {}))

def shade(c, bk, all_c):
    """bake crown occlusion into G"""
    ao = occl(c["pos"], all_c["cen"], all_c["size"]); ao = np.clip((ao / np.percentile(ao, 96)), 0, 1) ** .8; ao = .46 + .54 * ao; c["col"][:, 1] = (ao * 255).astype(np.uint8)

def impostor(name, prims, tex, H):
    """emission render of albedo x baked AO, so the engine lights LOD2 exactly like LOD0"""
    P = np.concatenate([p["pos"] for p in prims]); y1 = P[:, 1].max() + .1; rad = np.hypot(P[:, 0], P[:, 2]).max() + .1; W = 2 * rad; ch = 512 if y1 >= W else int(448 * y1 / W); cw = int(ch * W / y1); cw = min(cw, 448); ch = int(cw * y1 / W); K = 2; cells = []
    views = [(1, 0, 0), (-.5, 0, .8660254), (-.5, 0, -.8660254)]
    for v in views:
        s = bl.reset(8 if FAST else 24, 0.0, denoise=False); s.cycles.max_bounces = 1
        for p, t in zip(prims, tex):
            g = p["col"][:, 1:2] / 255. * (.84 if t.shape[2] == 4 else .62) * (.80 + .20 * np.clip(p["nrm"] / np.linalg.norm(p["nrm"], axis=1, keepdims=True), -1, 1)[:, 1:2]); m = bl.material("m", bl.image(t), vcol=True, alpha=t.shape[2] == 4, emit=True); bl.mesh("o", p["pos"], p["idx"], p["uv"], np.repeat(g, 3, 1), mat=m)
        top = v[1] > .5; w, h = (cw, cw) if top else (cw, ch); bl.ortho((0, 0, 0) if top else (0, y1 / 2, 0), W if top or W >= y1 else y1, (w * K, h * K), v, (0, 0, -1) if top else (0, 1, 0), dist=80)
        a = bl.render("imp").astype(np.float32) / 255; al = a[..., 3:]; pm = np.concatenate([a[..., :3] ** 2.2 * al, al], -1).reshape(h, K, w, K, 4).mean((1, 3)); rgb = (pm[..., :3] / np.maximum(pm[..., 3:], 1e-4)) ** (1 / 2.2); al = np.clip(pm[..., 3:] * 1.15, 0, 1); q = (np.concatenate([rgb, al], -1) * 255 + .5).clip(0, 255).astype(np.uint8); f = np.zeros((max(ch, cw), cw, 4), np.uint8); f[-h:] = q; cells.append(f)
    A = np.concatenate(cells, 1); ah, aw = A.shape[:2]; A = glb.bleed(A, 60); pos, nrm, uv, idx, col = [], [], [], [], []
    for i, v in enumerate(views):
        u0, u1 = (i * cw + 1.) / aw, ((i + 1) * cw - 1.) / aw; f = np.array(v, float)
        if v[1] > .5: rt = np.array([1., 0, 0]); up = np.array([0, 0, -1.]); yh = y1 * .60; pp = [yh * np.array([0, 1, 0]) + (rt * a + up * b) * rad for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; nn = [norm(np.array([0, 1., 0]) + q * [.05, 0, .05]) for q in pp]; vt = 1 - cw / ah
        else: rt = np.cross([0, 1., 0], f); pp = [rt * a * rad + np.array([0, b * y1, 0]) for a, b in ((-1, 0), (1, 0), (1, 1), (-1, 1))]; nn = [norm(rt * a * .75 + np.array([0, b, 0])) for a, b in ((-1, .35), (1, .35), (1, .95), (-1, .95))]; vt = 1 - ch / ah
        n0 = len(pos); pos += pp; nrm += nn; uv += [(u0, 1), (u1, 1), (u1, vt + 1. / ah), (u0, vt + 1. / ah)]; idx += [(n0, n0 + 1, n0 + 2), (n0, n0 + 2, n0 + 3)]; w = .35; col += [(0 if v[1] < .5 else 60, 255, 128, 255)] * 2 + [(90, 255, 128, 255)] * 2
    return A, dict(pos=np.array(pos), nrm=np.array(nrm), uv=np.array(uv), idx=np.array(idx), col=np.array(col, np.uint8))

def build(k):
    t0 = time.time(); r = np.random.default_rng(dict(oak=4, birch=8, pine=3, dead=6, twisted=9, elder=2, acacia=5)[k]); t = SPEC[k](r); s, H = t["s"], t["H"]; b0, b1 = t.get("bud", (2000, 440)); lt = leaf_tex(k); bc, bn = bark.make(k)
    c0 = foliage(t, r, t["n"][0], t["size"]); c1 = foliage(t, r, t["n"][1], t["size"] * t["k1"]); fall = lambda p: 1.
    lod = []
    for i, (c, b, mr) in enumerate(((c0, b0, 0), (c1, b1, .02))):
        c["idx"] = c["idx"]; b = min(b, (5000, 1200)[i] - len(c["idx"])); side = t["sides"] if i == 0 else (lambda q, tr: max(3, int(t["sides"](q, tr) * .5)) if not tr else 7); bk = tubes(s, H, b, side, t["tol"] * (1, 3.2)[i], t.get("tile", 1.2), t["flare"], t.get("twist", 0.), min_r=mr, ao=None)
        shade(c, bk, c0); a = occl(bk["pos"] + bk["nrm"] * .05, c0["cen"], c0["size"], .35); base = np.clip(.6 + .4 * np.clip(bk["pos"][:, 1] / .5, 0, 1), 0, 1); bk["col"][:, 1] = (np.clip((.55 + .50 * a) * base, 0, 1) * 255).astype(np.uint8); lod.append((bk, c))
    A, imp = impostor(k, lod[0], (bc, lt), H); g = glb.Glb(); mb = g.material(k + "_bark", g.texture(glb.jpg(bc, 74)), g.texture(glb.jpg(bn, 62, 0)), rough=.92); ml = g.material(k + "_leaf", g.texture(glb.webp(lt, 66), 1), rough=.78, mask=.4, double=True); mi = g.material(k + "_impostor", g.texture(glb.webp(A, 64), 1), rough=.9, mask=.4, double=True); T = []
    for i, (bk, c) in enumerate(lod): ps = [dict(bk, mat=mb), dict(c, mat=ml)]; g.node(f"{k}_LOD{i}", ps); T.append(glb.tris(ps))
    ps = [dict(imp, mat=mi)]; g.node(f"{k}_LOD2", ps); T.append(glb.tris(ps)); P = np.concatenate([p["pos"] for p in lod[0]]); sz = g.save(OUT + k + ".glb")
    info = dict(file=f"trees/{k}.glb", nodes=[f"{k}_LOD{i}" for i in range(3)], tris=T, height=round(float(P[:, 1].max()), 2), radius=round(float(np.percentile(np.hypot(P[:, 0], P[:, 2]), 98)), 2), collision=dict(shape="cylinder", radius=t["collide"], height=round(H * .5, 1)), materials=[k + "_bark", k + "_leaf", k + "_impostor"], bytes=sz)
    json.dump(info, open(f"{CACHE}/{k}.json", "w")); print(k, "tris", T, "bark/leaf", [[len(p["idx"]) for p in l] for l in lod], "atlas", A.shape, sz // 1024, "KB", round(time.time() - t0, 1), "s", flush=True)

if __name__ == "__main__":
    for k in [a for a in sys.argv[1:] if a[0] != "-"] or list(SPEC): build(k)
