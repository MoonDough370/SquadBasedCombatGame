"""bushes.glb: bush_a (hazel-like), bush_b (berry shrub), bramble (thorny canes), log, stump, mushrooms. LOD0 / LOD1 each."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.tex import *
from lib import glb, bl, bark
from lib.leafcards import *
from lib.grow import *
from lib import leafcards
from trees import poly, shade, merge
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../game/assets/nature")) + "/"

def bushcard(kind, seed):
    r = np.random.default_rng(seed); B = Build(); b, t = (.5, -.01, 0), (.5 + r.normal(0, .04), .9, 0)
    if kind == "a":
        pal = [srgb(98, 124, 46), srgb(120, 142, 56), srgb(78, 102, 42), srgb(150, 150, 66)]; spray(B, r, b, t, .012, srgb(104, 84, 60), 9, .54, 50, lambda o, d, l, dep, e: leaves_along(B, r, o, d, l, e, 6 if dep >= 1 else 3, .135, birch, pal, [4, 3, 2, .7], 68), 1)
    elif kind == "b":
        pal = [srgb(58, 86, 44), srgb(74, 102, 50), srgb(48, 72, 42), srgb(112, 104, 48)]
        def pl(o, d, l, dep, e):
            leaves_along(B, r, o, d, l, e, 8 if dep >= 1 else 4, .092, oval(.21, .85), pal, [4, 3, 3, .6], 66)
            if r.random() < .30:
                for k in range(6): c = np.asarray(e) + [r.normal(0, .018), r.normal(-.02, .015), .10 + r.random() * .02]; B.tube(np.array([c - [0, .011, 0], c - [0, .007, 0], c + [0, .003, 0], c + [0, .010, 0]]), [.003, .0105, .0115, .004], jit(r, srgb(190, 34, 26), .15), 7)
        spray(B, r, b, t, .012, srgb(84, 66, 52), 10, .52, 48, pl, 1)
    else:
        pal = [srgb(82, 104, 44), srgb(104, 118, 50), srgb(66, 86, 40), srgb(134, 82, 44)]; cane = srgb(128, 70, 62)
        for q in range(7):
            x = .5 + r.normal(0, .10); sd = -1 if q % 2 else 1; e = np.array([.5 + sd * r.uniform(.22, .47), r.uniform(.25, .70), r.normal(0, .08)]); P = bez((x, -.01, 0), (x + sd * r.uniform(-.05, .12), r.uniform(.8, 1.15), 0), e, 26); B.tube(P, np.linspace(.009, .004, 26), jit(r, cane), 5); T = norm(np.gradient(P, axis=0))
            for k in range(2, 26):
                for sg in (-1, 1): a = np.array([-T[k][1], T[k][0], 0]) * sg; B.quadblade(P[k] + (T[k] * .01 if sg > 0 else 0), a + T[k] * .3, .024, .008, cane * 1.3)
            for k in range(4, 26, 2):
                a = np.array([-T[k][1], T[k][0], 0]) * (1 if (k // 2) % 2 else -1); o = P[k] + a * .045; B.tube(np.stack([P[k], o]), .0022, cane, 3)
                for an in (-55, 0, 55): c, s = np.cos(np.radians(an)), np.sin(np.radians(an)); B.leaf(o + [0, 0, r.uniform(0, .05)], [a[0] * c - a[1] * s, a[0] * s + a[1] * c, r.normal(0, .3)], [r.normal(0, .3), r.uniform(0, .5), 1], .092 * r.uniform(.8, 1.15), birch, jit(r, pal[r.choice(4, p=[.4, .3, .2, .1])]), r.uniform(0, .2), nu=10)
            for k in range(7): c = e + np.array([r.normal(0, .012), -.01 - .006 * k, .09 + r.random() * .015]); B.tube(np.array([c - [0, .008, 0], c, c + [0, .008, 0]]), [.003, .010, .003], jit(r, [srgb(38, 24, 44), srgb(128, 30, 40)][q % 2], .2), 6)
    return B.arrays()

def detail_tex():
    n = 256; y, x = np.mgrid[0:n, 0:n] / n * 2 - 1; q = np.hypot(x, y); th = np.arctan2(y, x); f = fbm(n, .8, 6, 100, 1); g = fbm(n, 1.6, 2, 12, 2); one = np.ones((n, n, 3), np.float32); w = q + .035 * g; ring = .5 + .5 * np.sin(w * 95 + 1.5 * g); cr = np.exp(-(np.abs(np.sin(th * 3.5 + g * .5)) / .05) ** 2) * smooth(.05, .5, q) * smooth(-.2, .8, g)
    A = mix(one * srgb(150, 118, 78), srgb(196, 166, 118), ring * .8 + .1 * f); A = mix(A, srgb(110, 80, 52), smooth(.55, .1, q) * .5); A = mix(A, srgb(52, 38, 28), cr * .8); A = mix(A, srgb(62, 48, 36), smooth(.88, .96, w)); A = mix(A, srgb(96, 108, 62), smooth(.6, 1.5, g) * .4)
    B_ = mix(one * srgb(206, 54, 30), srgb(140, 26, 20), smooth(.3, 1., q)); p = grid_points(9, 9, .7, 3, n); ids, f1, ed = voronoi(n, p, 5, np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), 1., 1.); rad = np.random.default_rng(1).uniform(3, 8, 81)[ids]; B_ = mix(B_, srgb(238, 230, 212), smooth(rad + 1, rad - 1, f1 + f * .8)); C = mix(one * srgb(166, 116, 70), srgb(104, 68, 44), smooth(.1, 1., q) + .15 * f); C = mix(C, srgb(206, 164, 112), smooth(.3, 0, q) * .5)
    u = (x + 1) / 2; D = mix(one * srgb(222, 208, 180), srgb(170, 148, 116), np.clip(.5 + .5 * np.sin(u * 2 * np.pi * 26), 0, 1) * .55 + .1 * f + .3 * smooth(.4, 1, y)); T = np.concatenate([np.concatenate([A, B_], 1), np.concatenate([C, D], 1)]); return (np.clip(to_srgb(T), 0, 1) * 255 + .5).astype(np.uint8)

def tube_mesh(P, R, S, rf=None, tile=1.2, seed=0, wrap=1):
    P = np.asarray(P, float); m = len(P); T = norm(np.gradient(P, axis=0)); a = norm(np.cross(T[0], [.2, .1, .95])); A = [a]
    for q in range(1, m): a = A[-1] - T[q] * (A[-1] @ T[q]); A.append(norm(a))
    A = np.array(A); B = np.cross(T, A); th = np.arange(S + 1) / S * 2 * np.pi; ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); pos = []; uv = []
    for q in range(m): f = np.ones(S + 1) if rf is None else rf(th, q); f[-1] = f[0]; pos.append(P[q] + (A[q] * np.cos(th)[:, None] + B[q] * np.sin(th)[:, None]) * (R[q] * f)[:, None]); uv.append(np.stack([th / 2 / np.pi * wrap, -ln[q] / tile + np.zeros(S + 1)], 1))
    I = np.array([t for q in range(m - 1) for j in range(S) for t in ((q * (S + 1) + j, (q + 1) * (S + 1) + j, q * (S + 1) + j + 1), (q * (S + 1) + j + 1, (q + 1) * (S + 1) + j, (q + 1) * (S + 1) + j + 1))]); return fin(np.concatenate(pos), np.concatenate(uv), I, P.mean(0), S + 1, axis=(P, T))
def fin(p, uv, I, cen, seam=0, axis=None):
    fn = np.cross(p[I[:, 1]] - p[I[:, 0]], p[I[:, 2]] - p[I[:, 0]]); n = np.zeros_like(p); [np.add.at(n, I[:, c], fn) for c in range(3)]
    if seam: a = np.arange(0, len(p), seam); n[a] += n[a + seam - 1]; n[a + seam - 1] = n[a]
    n = norm(n); ref = p - cen if axis is None else p - np.repeat(axis[0], seam, 0)
    if (n * ref).sum(1).mean() < 0: I = I[:, ::-1]; n = -n
    return dict(pos=p, nrm=n, uv=uv, idx=I, col=np.tile(np.array([0, 255, 128, 255], np.uint8), (len(p), 1)))
def disc(c, axis, R, S, cell, rf, bulge=0., jag=None):
    ax = norm(np.asarray(axis, float)); a = norm(np.cross(ax, [.2, .1, .95])); b = np.cross(ax, a); th = np.arange(S) / S * 2 * np.pi; f = rf(th); rim = np.asarray(c) + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None]) * (R * f)[:, None]
    if jag is not None: rim = rim + ax * jag[:, None]
    p = np.concatenate([[np.asarray(c) + ax * bulge], rim]); u0 = np.array(cell) * .5 + .25; uv = np.concatenate([[u0], u0 + np.stack([np.cos(th), np.sin(th)], 1) * .235]); I = np.array([(0, 1 + j, 1 + (j + 1) % S) for j in range(S)]); fn = np.cross(p[I[0, 1]] - p[0], p[I[0, 2]] - p[0]); I = I if fn @ ax > 0 else I[:, ::-1]; return dict(pos=p, nrm=norm(np.tile(ax, (len(p), 1)) + .0 * p), uv=uv, idx=I, col=np.tile(np.array([0, 255, 128, 255], np.uint8), (len(p), 1)))
def join(ps): 
    n = np.cumsum([0] + [len(p["pos"]) for p in ps]); return dict({k: np.concatenate([p[k] for p in ps]) for k in ("pos", "nrm", "uv", "col")}, idx=np.concatenate([p["idx"] + a for p, a in zip(ps, n)]))
def groundao(p, h=.3, lo=.5): p["col"][:, 1] = (p["col"][:, 1] * np.clip(lo + (1 - lo) * p["pos"][:, 1] / h, lo, 1)).astype(np.uint8); return p

def bush(kind, r, lod):
    if kind == "bush_a": H = 1.9; Bl = [(0, .95, 0, 1.0, .85, .95), (.75, .65, .3, .7, .6, .65), (-.7, .7, -.25, .75, .62, .7), (.1, .6, -.8, .7, .55, .55), (-.1, .55, .8, .65, .5, .5)]; st = 7; cz, n = .62, (330, 88)
    elif kind == "bush_b": H = 1.25; Bl = [(0, .6, 0, .85, .55, .8), (.75, .42, -.2, .6, .4, .55), (-.6, .45, .4, .62, .42, .6), (-.2, .4, -.7, .55, .36, .5)]; st = 7; cz, n = .50, (320, 86)
    else: H = 1.15; Bl = [(0, .42, 0, 1.0, .5, .9), (1.0, .32, .2, .7, .36, .65), (-1.0, .34, -.1, .75, .38, .65), (.1, .3, .9, .7, .32, .5)]; st = 11; cz, n = .72, (230, 70)
    tr = [poly((0, -.05, 0), (.02, .12, 0), n=2)]; tips = []
    for k in range(st):
        a = k * 6.283 / st + r.normal(0, .3); b = Bl[r.integers(len(Bl))]; l = r.uniform(.5, .95)
        if kind == "bramble": R = r.uniform(.9, 1.6); tr.append(poly((0, 0, 0), (np.cos(a) * R * .3, H * r.uniform(.65, .95), np.sin(a) * R * .3), (np.cos(a) * R * .8, H * r.uniform(.45, .7), np.sin(a) * R * .75), (np.cos(a) * R * 1.12, .06, np.sin(a) * R * 1.05), n=6))
        else: tr.append(poly((0, 0, 0), (np.cos(a) * .22, H * .3, np.sin(a) * .22), (np.cos(a) * .6 * l, H * .62 * l, np.sin(a) * .6 * l), n=4))
    s = Skel(tr)
    if kind != "bramble": s.colonize(blobs(r, 360, Bl), .14, 1.2, .2, r, (0, .05, 0), .2, .4, ymin=.15)
    s.finish(.045 if kind != "bramble" else .03, .005); s.plen = np.maximum(s.plen, .1); C = np.array(Bl); c0 = None; out = []
    th = np.where(s.p[:, 1] > .10)[0]
    for i in (0, 1): m = n[i]; pk = r.choice(th, m, replace=len(th) < m); c = cards(s, pk, cz * (1, 1.65)[i], H, r, Bl, out=.75, up=.35, grow=.35, rnd=.4, face_up=.45, nvar=1, puff=.6); c["uv"][:, 0] = (c["uv"][:, 0] + "bush_a bush_b bramble".split().index(kind)) / 3; dy = c["pos"][:, 1].reshape(-1, 4).min(1); c["pos"][:, 1] += np.repeat(np.maximum(0, -.12 - dy), 4); out.append(c)
    res = []
    for i, c in enumerate(out): bk = tubes(s, H, (320, 40)[i], lambda q, t: 5 if (q > .02 and i == 0) else 3, .02 * (1, 2.5)[i], 1.0, None, 0., 0., seed=1); shade(c, bk, out[0]); bk["col"][:, 1] = 150; res.append((bk, c))
    sc = dict(bush_a=.85, bush_b=.9, bramble=.68)[kind]
    for q in res:
        for m_ in q: m_["pos"] = m_["pos"] * sc
    return res

def log(lod):
    S = (12, 7)[lod]; m = (9, 4)[lod]; x = np.linspace(-2.1, 2.0, m); P = np.stack([x, .30 + .05 * np.sin(x * 1.3), .10 * np.sin(x * .9)], 1); R = .345 - .022 * (x + 2.1); rf = lambda th, q: 1 + .06 * np.sin(3 * th + q * .8) + .04 * np.sin(5 * th - q * 1.1) + .05 * np.cos(2 * th + q * .4); ps = [tube_mesh(P, R, S, rf, 1.2, 0, 2)]; ends = [disc(P[0] - [0, 0, 0], [-1, 0, 0], R[0], S, (0, 0), lambda th: rf(th, 0) * .985, -.015), disc(P[-1], [1, 0, 0], R[-1], S, (0, 0), lambda th: rf(th, m - 1) * .985, -.02)]
    for (bx, d, l, q) in [(-.7, (.2, .8, .6), .42, .085), (.75, (.35, .75, -.62), .62, .075), (1.35, (.5, .35, .8), .30, .06)][:(3, 2)[lod]]:
        d = norm(np.array(d)); o = np.array([bx, .32, 0]) + d * .22; s2 = (6, 4)[lod]; ps.append(tube_mesh(np.stack([o, o + d * l * .5 + [.02, 0, .02], o + d * l]), [q * 1.25, q, q * .85], s2)); ends.append(disc(o + d * l, d, q * .85, s2, (0, 0), lambda th: np.ones_like(th)))
    a = groundao(join(ps), .34, .42); return a, groundao(join(ends), .3, .6)
def stump(lod):
    S = (16, 8)[lod]; ys = np.array([-.25, 0, .07, .17, .34, .56] if lod == 0 else [-.2, 0, .17, .55]); rf = lambda th, q: 1 + np.exp(-max(ys[q], 0) / .13) * .75 * (.3 + .7 * np.clip(np.cos(5 * th + .5 * np.sin(2 * th)), -.1, 1)) + .05 * np.sin(3 * th + q * .3); P = np.stack([.02 * ys, ys, .03 * ys], 1); r = np.random.default_rng(4); j = np.zeros(S); j[(np.arange(S) / S > .55) & (np.arange(S) / S < .8)] = .16; j += r.normal(0, .012, S); b = tube_mesh(P, np.full(len(ys), .36) - ys * .05, S, rf, 1.2, 0, 2); k = len(b["pos"]) - (S + 1); b["pos"][k:, 1] += np.append(j, j[0]); d = disc(P[-1], [0, 1, 0], .36 - .55 * .05, S, (0, 0), lambda th: rf(th, len(ys) - 1) * .99, .0, j); 
    ps = [groundao(b, .3, .42)]; return ps[0], d
def shroom(lod):
    r = np.random.default_rng(9); ps = []; S = (8, 5)[lod]
    for k in range(8 if lod == 0 else 6):
        red = k % 8 < 5; a = k * 2.4; q = .02 + .105 * np.sqrt(k) * 1.25; c = np.array([np.cos(a) * q, 0, np.sin(a) * q]); h = r.uniform(.10, .27) * (1 if red else .7); w = h * r.uniform(.42, .56); ln = np.array([np.cos(a), 0, np.sin(a)]) * h * .16; top = c + ln + [0, h, 0]; st = tube_mesh(np.stack([c - [0, .03, 0], c + ln * .3 + [0, h * .5, 0], top]), [w * .27, w * .19, w * .17], (6, 4)[lod], None); st["uv"] = np.stack([.5 + .02 + .46 * (st["uv"][:, 0] % 1.0001), .98 - .4 * np.clip(st["pos"][:, 1] / h, 0, 1)], 1); th = np.arange(S + 1) / S * 2 * np.pi; prof = [(0.02, .62), (.52, .50), (.88, .20), (1., -.02), (.30, .06)] if lod == 0 else [(.02, .6), (.75, .33), (1., 0), (.3, .06)]; p = []; uv = []; cell = np.array([.75, .25] if red else [.25, .75]); m = len(prof)
        for i, (rr, y) in enumerate(prof): p.append(top + np.stack([np.cos(th) * rr * w, np.full(S + 1, y * w * 1.1 - .1 * w) + ln[0] * 0 + .10 * w * rr * np.cos(th - a), np.sin(th) * rr * w], 1)); uv.append(cell + np.stack([np.cos(th), np.sin(th)], 1) * .235 * rr if i < m - 1 else np.stack([.52 + .46 * th / 6.2832, np.full(S + 1, .60)], 1))
        I = np.array([t for i in range(m - 1) for j in range(S) for t in ((i * (S + 1) + j, i * (S + 1) + j + 1, (i + 1) * (S + 1) + j), (i * (S + 1) + j + 1, (i + 1) * (S + 1) + j + 1, (i + 1) * (S + 1) + j))]); cp = fin(np.concatenate(p), np.concatenate(uv), I, top, S + 1); cp["col"][-(S + 1):, 1] = 120; ps += [groundao(st, .05, .6), cp]
    return join(ps)

if __name__ == "__main__":
    f = os.path.join(bl.TMP, "bushcards.png")
    if not os.path.exists(f) or "--cards" in sys.argv: Image.fromarray(np.concatenate([shoot(bushcard(k, 3), 1, 1, (400, 400), "bc", 20) for k in "abc"], 1)).save(f)
    lt = np.asarray(Image.open(f)); bc, bn = bark.make("oak"); g = glb.Glb(); mb = g.material("wood_bark", g.texture(glb.jpg(bc, 72)), g.texture(glb.jpg(bn, 58, 0)), rough=.95); ml = g.material("bush_leaf", g.texture(glb.webp(lt, 70), 1), rough=.8, mask=.4, double=True); md = g.material("wood_detail", g.texture(glb.jpg(detail_tex(), 80), 1), rough=.8); info = []
    def put(k, lods, col):
        T = []
        for i, ps in enumerate(lods): g.node(f"{k}_LOD{i}", ps); T.append(glb.tris(ps))
        P = np.concatenate([p["pos"] for p in lods[0]]); info.append(dict(name=k, nodes=[f"{k}_LOD{i}" for i in range(len(lods))], tris=T, height=round(float(P[:, 1].max()), 2), radius=round(float(np.percentile(np.hypot(P[:, 0], P[:, 2]), 97)), 2), collision=col)); print(info[-1], flush=True)
    for k, sd in (("bush_a", 1), ("bush_b", 2), ("bramble", 3)): put(k, [[dict(b, mat=mb), dict(c, mat=ml)] for b, c in bush(k, np.random.default_rng(sd), 0)], None)
    put("log", [[dict(a, mat=mb), dict(b, mat=md)] for a, b in (log(0), log(1))], dict(shape="box", size=[4.2, .65, .7])); put("stump", [[dict(a, mat=mb), dict(b, mat=md)] for a, b in (stump(0), stump(1))], dict(shape="cylinder", radius=.4, height=.6)); put("mushrooms", [[dict(shroom(0), mat=md)], [dict(shroom(1), mat=md)]], None)
    sz = g.save(OUT + "bushes.glb"); json.dump(dict(file="bushes.glb", items=info, bytes=sz), open(os.path.join(bl.TMP, "bushes.json"), "w")); print(sz // 1024, "KB")
