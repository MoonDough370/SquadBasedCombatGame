"""Ground cover: cover.webp atlas (tufts modelled blade by blade, rendered in Blender) + cover.glb clump meshes for instancing."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.tex import *
from lib import glb, bl
from lib.leafcards import Build, shoot, bez, jit, oval, lance, norm, spray, leaves_along
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../game/assets/nature")) + "/"

def ribbon(B, p0, p1, p2, w, c0, c1, n=7, tw=0.):
    P = bez(p0, p1, p2, n); T = norm(np.gradient(P, axis=0)); a = norm(np.cross(T, [0, 0, 1.])); a = norm(a + np.array([0, 0, tw])); t = np.linspace(0, 1, n); ww = w * np.minimum(1, .55 + 1.8 * t) * (1 - t ** 2.6) ** .8; m = np.cross(T, a); L = P - a * ww[:, None] * .5 + m * ww[:, None] * .12; R = P + a * ww[:, None] * .5 + m * ww[:, None] * .12
    c = np.asarray(c0) * (1 - t[:, None]) + np.asarray(c1) * t[:, None]; pts = np.stack([L, P, R], 1).reshape(-1, 3); cc = np.stack([c * .92, c * 1.12, c], 1).reshape(-1, 3); I = [q for k in range(n - 1) for j in (0, 1) for q in ((k * 3 + j, k * 3 + j + 1, k * 3 + j + 4), (k * 3 + j, k * 3 + j + 4, k * 3 + j + 3))]; B.add(pts, I, np.full((n * 3, 2), .995), cc)

def tuft(B, r, W, H, n, w, pal0, pal1, wt, spread=.27, fan=.75, stiff=.6, hv=.25, droop=.35):
    for i in range(n):
        x = W / 2 + np.clip(r.normal(0, spread), -.46, .46) * W; h = H * min(.97, np.exp(r.normal(-.28, hv))) * (1 - .5 * min(1, abs(x / W - .5) * 2.05) ** 2.2); z = r.normal(0, .06); lean = ((x - W / 2) * fan + r.normal(0, .12 * H)); ex = np.clip(x + lean * 1.3 + r.normal(0, .10 * H), .015 * W, .985 * W); mx = x + (ex - x) * (1 - stiff) ; top = h * (1 - droop * r.random() ** 2)
        k = r.choice(len(pal0), p=np.asarray(wt) / np.sum(wt)); v = np.exp(r.normal(0, .13)) * np.exp(r.normal(0, .05, 3)); d = .82 + .8 * (z + .12)
        ribbon(B, (x, -.03, z), (mx, h * .72, z), (ex, top, z + r.normal(0, .05)), w * np.exp(r.normal(0, .2)), np.asarray(pal0[k]) * v * d, np.asarray(pal1[k]) * v * d, tw=r.normal(0, .5))

G0 = [srgb(50, 66, 26), srgb(58, 72, 28), srgb(44, 62, 28)]; G1 = [srgb(112, 138, 52), srgb(136, 156, 64), srgb(92, 124, 54)]; D0 = [srgb(116, 94, 54), srgb(100, 88, 46)]; D1 = [srgb(206, 180, 118), srgb(176, 158, 92)]
def flower(B, r, x, y0, y1, z, kind, sz, W):
    ex = np.clip(x + r.normal(0, .06), sz, W - sz); ribbon(B, (x, -.02, z), (x, y1 * .6, z), (ex, y1, z), .007, srgb(60, 78, 32), srgb(104, 126, 56), 6); c = np.array([ex, y1, z + .02]); ti = np.array([r.normal(0, .35), r.uniform(.2, .8), 1.])
    ti = norm(ti); u = norm(np.cross(ti, [0, 1, .2])); v = np.cross(ti, u); np_ = dict(daisy=13, poppy=5, corn=9, butter=5, bell=0)[kind]; pc = dict(daisy=srgb(242, 238, 226), poppy=srgb(196, 44, 26), corn=srgb(84, 98, 196), butter=srgb(236, 196, 46), bell=srgb(150, 104, 190))[kind]
    if kind == "bell":
        for k in range(9): t = k / 9; q = np.array([ex + (.022 if k % 2 else -.022), y1 - .20 * t * y1, z + .03]); B.leaf(q, [(.5 if k % 2 else -.5), -.8, .3], [0, .3, 1], sz * (.6 + .7 * t), oval(.32, .7, .05), jit(r, pc), .2, .2, 6)
        return
    for k in range(np_): a = k * 6.283 / np_ + r.normal(0, .08); B.leaf(c, u * np.cos(a) + v * np.sin(a), ti, sz * r.uniform(.85, 1.1), oval(dict(daisy=.14, poppy=.52, corn=.17, butter=.40)[kind], 1.3, 0), jit(r, pc, .08, .04), -.25 if kind in ("poppy", "butter") else .1, .1, 6)
    for k in range(6): a = k * 1.047; B.leaf(c + ti * .006, u * np.cos(a) + v * np.sin(a), ti, sz * .30, oval(.5, 1, 0), srgb(214, 160, 40) if kind != "poppy" else srgb(40, 34, 34), .1, 0, 4)

def cells():
    c = {}; mk = lambda seed: (np.random.default_rng(seed), Build())
    r, B = mk(1); tuft(B, r, 1, .5, 125, .013, G0, G1, [3, 2, 2]); tuft(B, r, 1, .36, 14, .011, D0, D1, [1, 1]); c["grass_a"] = (B, 1, .5, 512, 256)
    r, B = mk(2); tuft(B, r, 1, .5, 95, .017, G0, G1, [2, 3, 1], spread=.30, fan=.75, droop=.65); tuft(B, r, 1, .46, 10, .009, D0, D1, [1, 1], droop=.2); c["grass_b"] = (B, 1, .5, 512, 256)
    r, B = mk(3); tuft(B, r, 1, .5, 120, .010, D0 + [srgb(74, 78, 36)], D1 + [srgb(150, 150, 76)], [3, 2, 1], hv=.3)
    c["grass_dry"] = (B, 1, .5, 512, 256)
    r, B = mk(4)
    for i in range(74):       # woody heather sprigs with bells of blossom
        x = np.clip(.5 + r.normal(0, .23), .06, .94); h = .47 * min(1, np.exp(r.normal(-.25, .25))); ex = np.clip(x + (x - .5) * .35 + r.normal(0, .03), .03, .97); z = r.normal(0, .08); P = bez((x, -.02, z), (x, h * .6, z), (ex, h, z), 24); B.tube(P, .0035, srgb(86, 64, 48), 4); bloom = r.random() < .8
        for k in range(4, 24):
            for sd in (-1, 1): f = k / 24; col = jit(r, [srgb(152, 96, 138), srgb(126, 76, 118), srgb(172, 124, 156)][r.integers(3)] if bloom and f > .42 else [srgb(82, 98, 48), srgb(100, 108, 56)][r.integers(2)]); B.leaf(P[k] + [0, 0, .01], [sd * .8, .7, .3], [0, 0, 1], .021 if f > .42 else .024, oval(.34 if f > .42 else .14, 1, 0), col, .1, .1, 4)
    c["heather"] = (B, 1, .5, 512, 256)
    r, B = mk(5); tuft(B, r, .5, 1, 60, .012, G0 + D0[:1], G1 + D1[:1], [3, 2, 1, 1.5], spread=.2, fan=.6, hv=.22, droop=.35)
    for i in range(9):       # seed heads
        x = np.clip(.25 + r.normal(0, .08), .08, .42); ex = np.clip(x + (x - .25) * .9 + r.normal(0, .05), .05, .45); h = r.uniform(.72, .95); P = bez((x, 0, .04), (x, h * .7, .04), (ex, h, .04), 20); B.tube(P, .0022, srgb(150, 136, 84), 3)
        for k in range(13, 20):
            for sd in (-1, 1): B.leaf(P[k], [sd * .45, 1, .1], [0, 0, 1], .036, lance(.075), jit(r, srgb(160, 134, 80)), .1, .1, 5)
    c["grass_tall"] = (B, .5, 1, 256, 512)
    for nm, sd, kinds, m in (("flowers_a", 6, ["daisy", "daisy", "poppy", "butter"], 15), ("flowers_b", 7, ["corn", "bell", "bell", "daisy"], 14)):
        r, B = mk(sd); tuft(B, r, .5, .72, 62, .012, G0, G1, [3, 2, 2], spread=.24, fan=.6)
        for i in range(m): k = kinds[r.integers(4)]; flower(B, r, np.clip(.25 + r.normal(0, .11), .07, .43), 0, r.uniform(.5, .93), r.uniform(0, .1), k, dict(daisy=.036, poppy=.050, corn=.036, butter=.026, bell=.034)[k], .5)
        c[nm] = (B, .5, 1, 256, 512)
    r, B = mk(8); tuft(B, r, .5, 1, 34, .017, [srgb(66, 78, 34), srgb(96, 90, 48)], [srgb(134, 146, 70), srgb(178, 160, 96)], [3, 1.4], spread=.17, fan=.45, stiff=.75, hv=.16, droop=.4)
    for i in range(6): x = np.clip(.25 + r.normal(0, .08), .1, .4); h = r.uniform(.74, .93); ex = x + (x - .25) * .5; B.tube(bez((x, 0, .05), (x, h * .6, .05), (ex, h, .05), 8), .0035, srgb(134, 134, 72), 5); B.tube(np.array([[ex, h - .13, .06], [ex, h - .12, .06], [ex, h - .02, .06], [ex, h - .01, .06]]), [.004, .013, .013, .004], srgb(92, 58, 34), 8); B.tube(np.array([[ex, h - .02, .06], [ex, h + .035, .06]]), .0022, srgb(150, 130, 80), 3)
    c["reeds"] = (B, .5, 1, 256, 512)
    for q in (0, 1):
        r, B = mk(20 + q); P = bez((.25, -.01, 0), (.25 + (.03 if q else -.03), .5, 0), (.25, .98, 0), 40); B.tube(P, np.linspace(.006, .0015, 40), srgb(112, 112, 52), 5)
        for k in range(4, 39, 2):
            f = (k - 4) / 35; Lp = .175 * np.sin(np.pi * (.12 + .88 * f) ** .8) ** .9 * (1.0 if f < .97 else .6) + .008
            for sd in (-1, 1):
                d = norm(np.array([sd, .42 + .3 * f, r.normal(0, .06)])); e = P[k] + d * Lp; col = jit(r, [srgb(94, 124, 46), srgb(112, 138, 54), srgb(78, 106, 42)][r.integers(3)], .08); m = max(3, int(Lp / .0125)); B.tube(np.stack([P[k], e]), .0018, col * .9, 3); B.leaf(P[k], d, [0, 0, 1], Lp * 1.04, oval(.055, .55, 0), col * .92, .1, .1, 10)
                for j in range(m):
                    for s2 in (-1, 1): u = (j + .5) / m; a = norm(np.array([d[0] * .35 - s2 * d[1] * 1., d[1] * .35 + s2 * d[0] * 1., .1])); B.leaf(P[k] + d * Lp * u, a, [0, 0, 1], .027 * (1 - u * .8) + .003, oval(.24, .8, 0), col * np.exp(r.normal(0, .07)), .1, .1, 4)
        c["fern%d" % q] = (B, .5, 1, 256, 512)
    return c
POS = dict(grass_a=(0, 0), grass_b=(512, 0), grass_dry=(0, 256), heather=(512, 256), grass_tall=(0, 512), flowers_a=(256, 512), flowers_b=(512, 512), reeds=(768, 512), fern0=(1024, 0), fern1=(1280, 0), grass_a2=(1024, 512), grass_b2=(1024, 768)); AW, AH = 1536, 1024
MEAN = dict(grass_a=srgb(84, 101, 43), grass_b=srgb(82, 102, 42), grass_dry=srgb(138, 118, 74), grass_tall=srgb(106, 108, 56), grass_a2=srgb(86, 101, 43), grass_b2=srgb(86, 101, 42), flowers_a=srgb(98, 101, 50), flowers_b=srgb(90, 96, 58))
def atlas():
    A = np.zeros((AH, AW, 4), np.uint8); c = cells(); r = np.random.default_rng(11); B = Build(); tuft(B, r, 1, .5, 90, .012, G0, G1, [3, 2, 2], spread=.27, hv=.32, droop=.5); c["grass_a2"] = (B, 1, .5, 512, 256); r = np.random.default_rng(12); B = Build(); tuft(B, r, 1, .5, 70, .018, G0, G1, [2, 3, 1], spread=.25, fan=.95, droop=.7); c["grass_b2"] = (B, 1, .5, 512, 256)
    for k, (B, w, h, pw, ph) in c.items():
        a = shoot(B.arrays(fit=False), w, h, (pw, ph), "cov", 20, key=.8, sky=.75, detail=False)
        if k in MEAN: o = a[..., 3] > 120; f = (a[..., :3] / 255.) ** 2.2; f *= MEAN[k] / f[o].mean(0); a[..., :3] = (np.clip(f, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        x, y = POS[k]; A[y:y + ph, x:x + pw] = a
    return A

def quads(spec, up=.86):
    """spec: list of (cx, cz, yaw, lean_out, width, height, cell, u-flip, segs, curve)"""
    P, N, U, C, I = [], [], [], [], []
    for q, (cx, cz, yaw, lean, w, h, cell, fl, seg, curve) in enumerate(spec):
        x, y = POS[cell]; pw, ph = (512, 256) if cell in ("grass_a", "grass_b", "grass_dry", "heather", "grass_a2", "grass_b2") else (256, 512); u0, u1, v0, v1 = (x + 1.5) / AW, (x + pw - 1.5) / AW, (y + 1.5) / AH, (y + ph - 1) / AH; rt = np.array([np.cos(yaw), 0, -np.sin(yaw)]); fw = np.array([np.sin(yaw), 0, np.cos(yaw)]); n0 = len(P); u0, u1 = (u1, u0) if fl else (u0, u1)
        for s in range(seg + 1):
            t = s / seg; c = np.array([cx, 0, cz]) + fw * (lean * t + curve * t * t) * h + np.array([0, h * (t - .12 * curve * t * t * 4 * (seg > 1)), 0]) - [0, .02 * h, 0]
            for sd in (-1, 1): P.append(c + rt * sd * w * .5); out = norm(P[-1] * [1, 0, 1] + 1e-6); N.append(norm(np.array([0, up, 0]) + (1 - up) * 1.6 * out)); U.append((u0 if sd < 0 else u1, v1 + (v0 - v1) * t)); C.append((int(255 * t ** 1.3), int(255 * (.60 + .40 * t)), (q * 89 + 30) % 255, 255))
        for s in range(seg): a = n0 + s * 2; I += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    return dict(pos=np.array(P), nrm=np.array(N), uv=np.array(U), col=np.array(C, np.uint8), idx=np.array(I))
def star(cells_, w, h, n=3, off=.10, lean=.10, seg=1, curve=0., rot=.3): return quads([(off * np.sin(rot + k * 2 * np.pi / n), off * np.cos(rot + k * 2 * np.pi / n), rot + k * 2 * np.pi / n + (.5 if n == 3 else 0), lean, w, h * (1 - .10 * k), cells_[k % len(cells_)], k % 2, seg, curve) for k in range(n)])
MESH = dict(grass_a=lambda: star(["grass_a", "grass_a2", "grass_a"], .78, .39), grass_b=lambda: star(["grass_b", "grass_b2", "grass_b"], .84, .42, lean=.16), grass_tall=lambda: star(["grass_tall"], .46, .92, off=.09, seg=2, curve=.12), grass_dry=lambda: star(["grass_dry"], .84, .44, rot=1.), flowers_a=lambda: star(["flowers_a", "flowers_a", "grass_a"], .34, .66, off=.09), flowers_b=lambda: star(["flowers_b", "flowers_b", "grass_b"], .34, .68, off=.09, rot=.9),
    fern=lambda: quads([(0, 0, k * 2 * np.pi / 5 + .3 * (k % 2), .95, .52, .66 * (1 - .06 * k), "fern%d" % (k % 2), 0, 1, 0.) for k in range(6)], .75), reeds=lambda: star(["reeds"], .85, 1.75, off=.14, lean=.05, seg=2, curve=.05), heather=lambda: star(["heather"], .78, .40, off=.12, lean=.14))

if __name__ == "__main__":
    A = atlas() if "--mesh" not in sys.argv else np.asarray(Image.open(OUT + "cover.webp")); mime, data = glb.webp(A, 68) if "--mesh" not in sys.argv else ("image/webp", open(OUT + "cover.webp", "rb").read()); open(OUT + "cover.webp", "wb").write(data)
    g = glb.Glb(); m = g.material("cover", g.texture((mime, data), 1), rough=.9, mask=.4, double=True); info = []
    for k, f in MESH.items():
        p = f()
        if k.startswith("flowers"):      # third card is a grass tuft: fix its size
            q = p["pos"][-4:]; c = q.mean(0) * [1, 0, 1]; q[:] = (q - c) * [2.1, .55, 2.1] + c
        p["mat"] = m; g.node(k, [p]); info.append(dict(node=k, tris=glb.tris([p]), height=round(float(p["pos"][:, 1].max()), 2), radius=round(float(np.hypot(p["pos"][:, 0], p["pos"][:, 2]).max()), 2)))
    sz = g.save(OUT + "cover.glb"); json.dump(dict(file="cover.glb", atlas="cover.webp", items=info, bytes=sz), open(os.path.join(bl.TMP, "cover.json"), "w")); print(info, sz // 1024, "KB", len(data) // 1024)
