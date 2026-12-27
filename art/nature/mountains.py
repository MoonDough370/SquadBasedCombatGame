"""mountains.glb: three eroded mountain rings (inner foot at r~850 m, crest ~1200 m). Heightfield in (angle, radius), droplet-eroded,
albedo + normal painted from it at 3.7 m/px, mesh rows follow the crest line so the silhouette stays crisp."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.tex import *
from lib import glb
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../game/assets/nature")) + "/"
W, Hh = 2048, 320; R0, R1 = 840., 1420.; DX = 2 * np.pi * 1200 / W; DY = (R1 - R0) / Hh

@njit(cache=True, fastmath=True)
def erode(h, drops, seed, dx, dy, ero, dep):
    np.random.seed(seed); H, W = h.shape
    for _ in range(drops):
        x = np.random.random() * W; y = 1 + np.random.random() * (H - 3); vx = 0.; vy = 0.; sed = 0.; wat = 1.; sp = 1.
        for s in range(70):
            i = int(y); j = int(x) % W; j1 = (j + 1) % W; fy = y - i; fx = x - np.floor(x)
            if i < 0 or i >= H - 1: break
            a, b, c, d = h[i, j], h[i, j1], h[i + 1, j], h[i + 1, j1]; gx = ((b - a) * (1 - fy) + (d - c) * fy) / dx; gy = ((c - a) * (1 - fx) + (d - b) * fx) / dy; z = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
            vx = vx * .55 - gx * .45; vy = vy * .55 - gy * .45; l = np.sqrt(vx * vx + vy * vy) + 1e-9; vx /= l; vy /= l; nx = x + vx * .9; ny = y + vy * .9 * dx / dy; i2 = int(ny); j2 = int(np.floor(nx)) % W
            if i2 < 0 or i2 >= H - 1: break
            f2 = ny - i2; g2 = nx - np.floor(nx); z2 = (h[i2, j2] * (1 - g2) + h[i2, (j2 + 1) % W] * g2) * (1 - f2) + (h[i2 + 1, j2] * (1 - g2) + h[i2 + 1, (j2 + 1) % W] * g2) * f2; dz = z2 - z
            cap = max(-dz / dx, .02) * sp * wat * 5.
            if dz > 0 or sed > cap: q = min(dz, sed) if dz > 0 else (sed - cap) * dep; sed -= q
            else: q = -min((cap - sed) * ero, -dz * .8); sed -= q
            h[i, j] += q * (1 - fx) * (1 - fy); h[i, j1] += q * fx * (1 - fy); h[i + 1, j] += q * (1 - fx) * fy; h[i + 1, j1] += q * fx * fy
            sp = min(4., np.sqrt(max(0., sp * sp - dz * .25))); wat *= .975; x = nx % W; y = ny
    return h

def square(seed, beta, lo, hi, arc=None): n = fbm(1024, beta, lo, hi, seed); rows = ((np.arange(Hh)[:, None] if arc is None else arc) * DY / (2 * np.pi * 1200) * 1024) + 100; return map_coordinates(n, np.broadcast_arrays(rows, (np.arange(W) / 2.)[None]), order=3, mode="grid-wrap").astype(np.float32)
def ring(kind):
    sd = dict(green=100, snow=200, desert=300)[kind]; r = np.linspace(0, 1, Hh)[:, None]; th = np.arange(W)[None]; f1 = lambda s, lo, hi, b=1.5: np.interp(np.arange(W), np.arange(1024) * 2, fbm(1024, b, lo, hi, s)[0], period=W)[None]
    crest = .56 + .055 * f1(sd + 1, 2, 9); hgt = np.clip(dict(green=215, snow=262, desert=175)[kind] + dict(green=42, snow=52, desert=38)[kind] * f1(sd + 2, 2, 14, 1.0), 110, 350); prof = np.where(r < crest, smooth(0., 1., np.clip(r / crest, 0, 1)) ** 1.25, 1 - .75 * smooth(0, 1, np.clip((r - crest) / (1 - crest), 0, 1)))
    warp1 = square(sd + 3, 1.7, 5, 30); rd = 0; a = 1.; w = 1.
    for k, lo in enumerate((9, 19, 40, 85, 170)): n = 1 - np.abs(square(sd + 10 + k, 1.0, lo * .7, lo * 1.5)) * .85; n = np.clip(n, 0, 1) ** 2; rd = rd + n * a * w; w = np.clip(n * 1.3, 0, 1); a *= .52
    rd = rd / 1.9
    if kind == "desert":
        h = prof * hgt * (.50 + .85 * rd) + warp1 * 7 * prof; mes = hgt * .92 * np.clip(prof * (.6 + .62 * rd), 0, 1); st = 38.; q = (mes + warp1 * 5) / st; t = np.floor(q) + smooth(.62, .96, q - np.floor(q)); h = .25 * h + .75 * (t * st + (q - np.floor(q)) * 5)
    else: h = prof * hgt * (.34 + 1.05 * rd)
    h = np.maximum(h, 0) - (1 - smooth(0, .10, r)) * 14; h = h.astype(np.float64); h = erode(h, 220000 if kind != "desert" else 60000, sd, DX, DY, .32, .25).astype(np.float32); h = gaussian_filter(h, .7, mode=("nearest", "wrap")); return h * min(1, 350 / h.max())

def paint(kind, h):
    arc = np.cumsum(np.sqrt(1 + (np.gradient(gaussian_filter(h, 2, mode=('nearest', 'wrap')), axis=0) / DY * 1.6) ** 2), 0); n2 = lambda s, b, lo, hi: square(s, b, lo, hi, arc); gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 / DX; gy = np.gradient(h, axis=0) / DY; sl = np.hypot(gx, gy); f = n2(1, .6, 60, 500); g = n2(2, 1.3, 8, 80); z = h / 300; bl = lambda s: gaussian_filter(h, s, mode=("nearest", "wrap")); cur = (bl(3) - h); ao = 1 / (1 + np.maximum(0, bl(5) - h) * .05 + np.maximum(0, bl(14) - h) * .018); one = np.ones((Hh, W, 3), np.float32)
    band = np.sin(h * .42 + g * 1.2) * .5 + np.sin(h * 1.1 + g) * .3
    if kind == "green":
        rock = mix(one * srgb(112, 108, 100), srgb(142, 134, 120), np.clip(.5 + .25 * f + .2 * band, 0, 1)); gr = mix(one * srgb(92, 106, 54), srgb(128, 126, 72), np.clip(.45 + .25 * g + .5 * (z - .4), 0, 1)); fo = mix(one * srgb(42, 58, 34), srgb(62, 78, 42), np.clip(.5 + .4 * f, 0, 1)); C = mix(gr, fo * (1 + .22 * n2(5, .3, 200, 700))[..., None], smooth(.1, .45, (n2(3, 1.2, 12, 120) + .30 * n2(6, .5, 120, 700)) + .22 * f - (z - .32) * 3.2 - .5 * smooth(.5, 1., sl))); C = mix(C, rock, smooth(.62, .98, sl + .22 * f + .25 * (z - .6))); C = mix(C, srgb(226, 230, 236), smooth(.92, 1.08, z + .05 * f - .15 * (sl - .7)) * .85)
    elif kind == "snow":
        rock = mix(one * srgb(78, 80, 86), srgb(118, 116, 114), np.clip(.5 + .3 * f + .2 * band, 0, 1)); sn = mix(one * srgb(212, 222, 236), srgb(238, 242, 247), np.clip(.5 + .3 * g, 0, 1)); fo = one * srgb(38, 50, 46) * (1 + .3 * f)[..., None]; C = mix(sn, fo, smooth(.2, .6, (n2(3, 1.2, 12, 120) + .30 * n2(6, .5, 120, 700)) + .25 * f - (z - .22) * 4.5) * (.55 + .45 * smooth(-.6, .6, n2(5, .3, 200, 700)))); C = mix(C, rock, smooth(.78, 1.05, sl + .20 * f + .12 * g - .05 * cur))
    else:
        t = np.clip(.5 + .5 * band, 0, 1); rock = mix(one * srgb(158, 98, 66), srgb(206, 154, 106), t); rock = mix(rock, srgb(122, 72, 54), smooth(.5, .9, np.sin(h * .21 + 1.3 + .6 * g)) * .7); sa = mix(one * srgb(200, 166, 118), srgb(214, 184, 138), np.clip(.5 + .3 * f, 0, 1)); C = mix(sa, rock, smooth(.45, .85, sl + .10 * f)); C = mix(C, srgb(120, 116, 76), smooth(.9, 1.6, n2(3, .8, 40, 400)) * (z < .3) * .5)
    C = C * (ao * (1 + .06 * f))[..., None]; k = 1.; d = h - bl(9); nx = -(np.roll(d, -1, 1) - np.roll(d, 1, 1)) / 2 / DX * k; ny = np.gradient(d, axis=0) / DY * k; n = np.stack([nx, -ny * -1, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); return C, n

def mesh(h, NA=244, NR=12):
    sm = gaussian_filter(h, (1.5, 2.5), mode=("nearest", "wrap")); a = np.arange(NA + 1) / NA; col = (a * W) % W; H2 = map_coordinates(sm, np.broadcast_arrays(np.arange(Hh)[:, None] * 1., col[None]), order=1, mode="grid-wrap"); cr = np.argmax(H2, 0).astype(float); cr = gaussian_filter(cr[:-1], .7, mode="wrap"); cr = np.append(cr, cr[0]); P, U, I = [], [], []; k = np.array([0, .10, .22, .34, .46, .58, .69, .79, .89, 1.0]); back = np.array([.22, .55, 1.0]); rows = np.concatenate([k[:, None] * cr[None], cr[None] + back[:, None] * (Hh - 1 - cr)[None]]); assert len(rows) == NR + 1
    for i, rw in enumerate(rows):
        s = map_coordinates(h, [rw, col], order=1, mode="grid-wrap")
        if k[min(i, 9)] == 1. and i == 9: s = np.maximum(s, np.stack([map_coordinates(h, [np.clip(rw + o, 0, Hh - 1), (col + c) % W], order=1, mode="grid-wrap") for o in (-3, 0, 3) for c in (-1, 0, 1)]).max(0))
        rr = R0 + rw * DY; t = a * 2 * np.pi; P.append(np.stack([rr * np.cos(t), s, rr * np.sin(t)], 1)); U.append(np.stack([a, (rw + .5) / Hh], 1))
    P = np.stack(P); U = np.stack(U); g = lambda i, j: i * (NA + 1) + j
    for i in range(NR):
        for j in range(NA):
            q = [(g(i, j), g(i + 1, j), g(i + 1, j + 1)), (g(i, j), g(i + 1, j + 1), g(i, j + 1))] if abs(P[i, j, 1] - P[i + 1, j + 1, 1]) < abs(P[i + 1, j, 1] - P[i, j + 1, 1]) else [(g(i, j), g(i + 1, j), g(i, j + 1)), (g(i + 1, j), g(i + 1, j + 1), g(i, j + 1))]; I += q
    p = P.reshape(-1, 3); I = np.array(I); fn = np.cross(p[I[:, 1]] - p[I[:, 0]], p[I[:, 2]] - p[I[:, 0]])
    if fn[:, 1].mean() < 0: I = I[:, ::-1]; fn = -fn
    n = np.zeros_like(p); [np.add.at(n, I[:, c], fn) for c in range(3)]; n = n.reshape(P.shape); n[:, 0] += n[:, -1]; n[:, -1] = n[:, 0]; return dict(pos=p, nrm=n.reshape(-1, 3), uv=U.reshape(-1, 2), idx=I)

if __name__ == "__main__":
    g = glb.Glb(); info = []; u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    for k in ("green", "snow", "desert"):
        t = time.time(); h = ring(k); C, n = paint(k, h); p = mesh(h); tc = g.texture(glb.jpg(u8(to_srgb(C)), 66)); tn = g.texture(glb.jpg(u8(n * .5 + .5), 58)); p["mat"] = g.material("ring_" + k, tc, tn, rough=1.0); g.node("ring_" + k, [p]); info.append(dict(name="ring_" + k, nodes=["ring_" + k], tris=[glb.tris([p])], peak=round(float(p["pos"][:, 1].max()), 1), innerRadius=R0, outerRadius=R1)); print(info[-1], round(time.time() - t, 1))
    sz = g.save(OUT + "mountains.glb"); json.dump(dict(file="mountains.glb", items=info, bytes=sz), open(os.path.join(os.environ.get("NATURE_TMP", "/tmp"), "mountains.json"), "w")); print(sz // 1024, "KB")
