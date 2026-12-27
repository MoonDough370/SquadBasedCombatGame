"""rocks.glb: boulders, slabs and cliffs sculpted as signed-distance fields (chipped convex blocks + joints + noise),
polygonised at ~100k tris, decimated in Blender; shading normals and AO are transferred from the sculpt.
All share one tiling 1024 texture set, box-mapped at real-world scale."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.tex import *
from lib import glb, bl
from skimage.measure import marching_cubes
from scipy.ndimage import map_coordinates as mc
import bpy
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../game/assets/nature")) + "/"
norm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

def textures():
    N = 2048; r = np.random.default_rng(3); d1 = fbm(N, 1.5, 3, 100, 1) * 15; d2 = fbm(N, 1.5, 3, 100, 2) * 15; yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    def oc(nx, ny, sd, hs, gs, c, sx, sy, k=1.): q = grid_points(nx, ny, 1., sd, N); m = len(q); return facets(N, q, r.normal(0, gs, (m, 2)), r.normal(0, hs, m), c, max(5, min(nx, ny)), d1 * k, d2 * k, sx, sy)
    A, _, ia = oc(7, 10, 3, 14, .10, .0022, .7, 1.1); B, _, ib = oc(22, 32, 4, 7, .20, .008, .75, 1.1); D, _, _ = oc(80, 100, 5, 2.6, .26, .024, .85, 1.1, .8); chip = smooth(-.9, .9, fbm(N, 1.2, 3, 18, 6))
    bed = fbm(N, 1.3, 8, 120, 7, (.35, 2.4)); cr = np.abs(warp(fbm(N, 1.6, 3, 60, 8), d1, d2)); H = A * .9 + B * .8 + D * (.3 + .7 * chip) + bed * 2.0 - np.exp(-cr / .018) * 10 * smooth(.1, 1., fbm(N, 1.3, 2, 20, 9)) + fbm(N, 1.5, 8, 260, 10) * 2.4 + fbm(N, .5, 130, 800, 11) * 1.0
    pit = smooth(1.4, 1.9, fbm(N, .9, 50, 200, 12)); H -= pit * 3; H = H.astype(np.float32); f = fbm(N, .55, 60, 800, 13); g = fbm(N, 1.4, 3, 60, 14)
    C = mix(np.broadcast_to(srgb(122, 119, 113), (N, N, 3)), srgb(150, 140, 124), np.clip(.45 + .16 * f + .14 * g, 0, 1)) * (np.exp(r.normal(0, .08, 70))[ia] * np.exp(r.normal(0, .07, 704))[ib] * (1 + .09 * f))[..., None]
    C = mix(C, srgb(140, 110, 82), smooth(.9, 2., g) * .30); cav = smooth(0, 7, blur(H, 9) - H); C = mix(C, srgb(64, 58, 52), cav * .5); C = mix(C, srgb(192, 187, 175), smooth(1.5, 7, H - blur(H, 6)) * .45); up = smooth(-1, 6, H - blur(H, 25))
    C = mix(C, srgb(172, 174, 150), smooth(.95, 1.25, fbm(N, 1.0, 9, 160, 15)) * up * .55); C = mix(C, srgb(176, 146, 80), smooth(1.75, 1.95, fbm(N, 1.0, 10, 160, 16)) * .5); C = mix(C, srgb(70, 72, 66), smooth(1.3, 1.6, fbm(N, 1.0, 12, 160, 17)) * .5)
    ao = ao_from(H, k=.8); C = C * (ao ** .6)[..., None]; C = flatten_low(C, N / 9, .5); C *= srgb(142, 135, 124) / C.mean((0, 1)); n = down2(normals(blur(H, 1.0), .75)); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    o = np.stack([ao, np.clip(.84 + .05 * f - .10 * smooth(1.5, 7, H - blur(H, 6)), 0, 1), np.zeros_like(H)], -1); u = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8); return u(to_srgb(down2(C))), u(n * .5 + .5), u(down2(down2(o)))

V3 = [fbm(256, 0, 1, 2, 0)]      # placeholder keeps numba warm
def noise3(P, f, seed, oct=4, beta=.5):
    """tiled value noise from a random lattice, cubic-smoothed"""
    r = np.random.default_rng(seed); L = r.normal(0, 1, (32, 32, 32)).astype(np.float32); o = 0; a = 1.; s = 0
    for k in range(oct):
        q = P * f * 2 ** k + k * 7.3; i = np.floor(q); t = q - i; q = i + t * t * (3 - 2 * t); o = o + a * mc(L, [q[..., 0], q[..., 1], q[..., 2]], order=1, mode="grid-wrap"); s += a * a; a *= beta
    return o / s ** .5
def block(P, c, half, rot, r, nf=12, chip=.22, k=.05):
    """convex chunk: box planes jittered + random corner chips; smooth max of planes"""
    q = (P - c) @ rot; half = np.asarray(half, float); m = np.concatenate([np.eye(3), -np.eye(3)]); m = norm(m + r.normal(0, .13, m.shape)); d = np.abs(m) @ half * r.uniform(.9, 1.05, 6); e = norm(r.choice([-1, 1], (nf, 3)) * r.uniform(.25, 1, (nf, 3)) / half * half.min()); de = np.linalg.norm(e * half, axis=1) * r.uniform(1.0 - chip * .3, 1.0 + chip, nf); M = np.concatenate([m, e]); De = np.concatenate([d, de]); s = np.full(P.shape[:-1], -1e9, np.float32)
    for a, b in zip(M, De): v = q @ a - b; h = np.clip(.5 + .5 * (v - s) / k, 0, 1); s = s * (1 - h) + v * h + k * h * (1 - h)
    return s
def rot(r, yaw=None, tilt=.2):
    a = r.random() * 6.283 if yaw is None else yaw; b, c = r.normal(0, tilt, 2); Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]); Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]); return Ry @ Rx @ Rz

def field(kind, r):
    """returns bounds and sdf function"""
    if kind.startswith("boulder"):
        i = "abcd".index(kind[-1]); hs = [(1.0, .80, .85), (1.45, 1.15, 1.2), (.75, 1.05, .70), (1.9, 1.0, 1.45)][i]; R = rot(r, tilt=.3); st = r.bit_generator.state; s2 = i * 11 + 5; c = np.array([0, hs[1] * .62, 0]); b = max(hs) * 1.7
        def f(P): r.bit_generator.state = st; d = block(P, c, hs, R, r, 26, .10, .045 * hs[0]); return d + noise3(P, 1.1 / hs[0], s2, 3) * .055 * hs[0] + np.maximum(0, noise3(P, 2.6 / hs[0], s2 + 1, 3)) * .03 * hs[0] - np.exp(-(noise3(P, .7 / hs[0], s2 + 2, 2) / .05) ** 2) * -.05 * hs[0]
        return (-b, b, -.35 * hs[1], hs[1] * 2.6, -b, b), f
    if kind.startswith("slab"):
        i = "ab".index(kind[-1]); L = [[((0, .10, 0), (1.9, .40, 1.35)), ((.45, .60, -.2), (1.30, .26, .95))], [((0, 1.25, 0), (.85, 1.75, .36)), ((1.1, .35, .3), (.75, .45, .4)), ((-.9, .3, -.25), (.6, .4, .45))]][i]; Rs = [rot(r, yaw=r.normal(0, .5), tilt=[.07, .20][i]) for _ in L]; st = r.bit_generator.state
        def f(P):
            r.bit_generator.state = st; d = 1e9
            for (c, h), R in zip(L, Rs): d = np.minimum(d, block(P, np.array(c), h, R, r, [4, 20][i], .10, .035))
            if i == 1: d = np.maximum(d, np.maximum((P - [.25, 2.55, 0]) @ norm(np.array([.75, .62, .2])), (P - [-.3, 2.7, 0]) @ norm(np.array([-.42, .9, -.15]))))
            return d + noise3(P * [1, 2.4, 1], .8, i + 60, 4) * .035 + np.maximum(0, noise3(P, 2.2, i + 62, 3)) * .02
        return (-3.3, 3.3, -.4, [1.9, 4.6][i], -2.7, 2.7), f
    i = "ab".index(kind[-1]); H = [8.6, 11.8][i]; L = []; n = [15, 20][i]
    for k in range(n):       # leaning columns stepping up to the back, plus fallen blocks at the foot
        t = k / (n - 1); x = (r.random() - .5) * [10.5, 9.][i]; z = r.uniform(-1.6, 1.4) - .9 * abs(x) * .12; h = H * (1 - .055 * abs(x) ** 1.35 * .5) * r.uniform(.42, 1.0) * (1 if z < .3 else .62); L.append(((x, h * .5 - .3, z), (r.uniform(1.1, 2.2), h * .5, r.uniform(.9, 1.7)), rot(r, yaw=r.normal(0, .35), tilt=.055)))
    L += [((0, H * .46, -1.0), ([3.6, 2.9][i], H * .50, 1.5), rot(r, yaw=.1, tilt=.03))]; L += [((r.uniform(-5, 5), .35, r.uniform(1.8, 3.2)), (r.uniform(.5, 1.1), r.uniform(.45, .8), r.uniform(.5, 1.)), rot(r, tilt=.5)) for _ in range(6)]; st = r.bit_generator.state
    def f(P):
        r.bit_generator.state = st; d = 1e9; w = noise3(P, .16, 70 + i, 2) * .5
        for c, h, R in L: d = np.minimum(d, block(P, np.array(c), h, R, r, 8, .16, .045))
        y = P[..., 1] + w + .06 * P[..., 0]; s = noise3(np.stack([y * 0 + 3.3, y, y * 0], -1), 1.05, 80 + i, 2); bed = (np.abs(((y / 1.35 + .25 * s) % 1) - .5) * 2) ** 6      # recessed bedding joints
        return d + s * .10 + bed * .20 + noise3(P * [1, 1.5, 1], .5, 75 + i, 4) * .11 + np.maximum(0, noise3(P, 1.5, 77 + i, 3)) * .06
    return (-9.4, 9.4, -.7, H + 2.2, -4.8, 5.6), f

def sculpt(kind, seed, res):
    r = np.random.default_rng(seed); b, f = field(kind, r); size = np.array([b[1] - b[0], b[3] - b[2], b[5] - b[4]]); h = (size.prod() / res) ** (1 / 3); ax = [np.arange(b[2 * k], b[2 * k + 1] + h, h) for k in range(3)]; G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32); S = f(G).astype(np.float32); S[[0, -1]] = np.maximum(S[[0, -1]], .01); S[:, [0, -1]] = np.maximum(S[:, [0, -1]], .01); S[:, :, [0, -1]] = np.maximum(S[:, :, [0, -1]], .01)
    from scipy.ndimage import label; lb, m = label(S < 0); big = np.bincount(lb.ravel())[1:].argmax() + 1 if m > 1 else 1
    if m > 1: S = np.where((lb != 0) & (lb != big) & (np.bincount(lb.ravel())[lb] < 400), .05, S)
    v, t, _, _ = marching_cubes(S, 0, spacing=(h, h, h)); v = v + [b[0], b[2], b[4]]; return v.astype(np.float32), t[:, ::-1].copy(), S, np.array([b[0], b[2], b[4]]), h

def decimate(v, t, n):
    bl.reset(1); o = bl.mesh("hi", v, t); m = o.modifiers.new("d", "DECIMATE"); m.ratio = n / len(t); m.use_collapse_triangulate = True; dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg).to_mesh(); p = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", p); p = p.reshape(-1, 3); e.calc_loop_triangles(); q = np.empty(len(e.loop_triangles) * 3, np.int32); e.loop_triangles.foreach_get("vertices", q); return np.stack([p[:, 0], p[:, 2], -p[:, 1]], -1), q.reshape(-1, 3)

def finish(v, t, S, o, h, tile, r, ymin):
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); c = v[t].mean(1); smp = lambda A, p: mc(A, ((p - o) / h).T, order=1, mode="nearest"); Sm = gaussian_filter(S, 1.6); g3 = np.stack(np.gradient(Sm), -1)
    grad = lambda p: norm(np.stack([smp(g3[..., k], p) for k in range(3)], -1))
    if (np.einsum("ij,ij->i", fn, grad(c)) > 0).mean() < .5: t = t[:, ::-1]; fn = -fn
    keep = v[t][:, :, 1].max(1) > ymin; t = t[keep]; fn = norm(fn[keep]); gn = grad(v); a = np.abs(fn); ax = np.argmax(a * [1, 1.0, 1], 1); key = t * 3 + ax[:, None]; u, inv = np.unique(key.ravel(), return_inverse=True); vi, va = u // 3, u % 3; p = v[vi]; acc = np.zeros((len(u), 3)); np.add.at(acc, inv, np.repeat(fn, 3, 0)); n = norm(gn[vi] * .45 + norm(acc) * .55)
    uv = np.where((va == 0)[:, None], np.stack([-p[:, 2], -p[:, 1]], 1), np.where((va == 1)[:, None], np.stack([p[:, 0], p[:, 2]], 1), np.stack([p[:, 0], -p[:, 1]], 1))) / tile
    ao = np.ones(len(p)); L = h * 26
    for k in range(1, 7): d = L * k / 6; ao -= .30 * .72 ** k * np.clip((d - np.clip(smp(S, p + n * d), 0, None)) / d, 0, 1) * 1.5
    ao = np.clip(ao, .25, 1) * np.clip(.62 + .38 * (p[:, 1] - 0) / max(.5, L * .6), .55, 1); edge = np.clip(smp(gaussian_filter(S, 4) - S, p) / h * .22, -.18, .22); tone = np.clip(.90 * ao ** .7 * (1 + edge), 0, 1); w = noise3(p, 1.2 / tile, 5, 3) * .04; col = np.clip(np.stack([tone * (1 + w), tone, tone * (1 - w * 1.4), np.ones(len(p))], 1), 0, 1)
    return dict(pos=p, nrm=n, uv=uv, col=(col * 255 + .5).astype(np.uint8), idx=inv.reshape(-1, 3))

ITEMS = dict(boulder_a=(2, 2.2), boulder_b=(3, 2.4), boulder_c=(4, 2.0), boulder_d=(5, 2.6), slab_a=(6, 2.6), slab_b=(7, 2.6), cliff_a=(8, 3.6), cliff_b=(12, 3.8))
if __name__ == "__main__":
    t0 = time.time(); c, n, o = textures(); S_ = os.environ.get("NATURE_TMP", "/tmp"); Image.fromarray(np.concatenate([c, n], 1)).save(S_ + "/rocktex.jpg"); g = glb.Glb(); m = g.material("rock", g.texture(glb.jpg(c, 74)), g.texture(glb.jpg(n, 62, 0)), g.texture(glb.jpg(o, 66))); info = []
    for k, (sd, tile) in ITEMS.items():
        big = k.startswith("cliff"); v, t, S, og, h = sculpt(k, sd, 2.6e6 if big else 9e5); T = []; r = np.random.default_rng(sd)
        for i, lim in enumerate((1190, 248)):
            q = lim
            for _ in range(4):
                a, b = decimate(v, t, q); p = finish(a, b, S, og, h, tile, r, -.25); x = len(p["idx"])
                if x > lim: q = int(q * lim / x * .985)
                elif x < lim * .93: q = int(q * lim / x * .99)
                else: break
            p["mat"] = m; g.node(f"{k}_LOD{i}", [p]); T.append(x)
            if i == 0: P = p["pos"]
        info.append(dict(name=k, nodes=[k + "_LOD0", k + "_LOD1"], tris=T, min=np.round(P.min(0), 2).tolist(), max=np.round(P.max(0), 2).tolist(), radius=round(float(np.percentile(np.hypot(P[:, 0], P[:, 2]), 90)), 2), collision=dict(shape="box" if big else "cylinder", radius=round(float(np.percentile(np.hypot(P[:, 0], P[:, 2]), 75)), 2)))); print(k, "sculpt", len(t), "->", T, round(time.time() - t0, 1), flush=True)
    sz = g.save(OUT + "rocks.glb"); json.dump(dict(file="rocks.glb", items=info, bytes=sz), open(os.path.join(bl.TMP, "rocks.json"), "w")); print(sz // 1024, "KB")
