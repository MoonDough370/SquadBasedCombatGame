"""Shared tiling / trim PBR sets.  python textures.py [set ...]
stone   1024 = 4 m   ashlar, 10 courses of 0.4 m
rubble  1024 = 3 m   mortared field stone
slate   1024 = 3 m   roof slates, 12 rows
thatch  1024 = 3 m   layered straw
plaster 1024 = 4 m   limewash over daub
trim    1024 = 4 m   U-tiling strips (see STRIPS) - planks, beams, logs, iron, rope, bone, leather + a row of cells
fabric  1024 = 3 m   U-tiling strips: canvas, hide, fur, cloth hem
"""
import sys, json
from texlib import *
N = 1024


def grade(b, sat=1.0, gain=1.0):
    l = b.mean(-1, keepdims=True); return (l + (b - l) * sat) * gain


RECTS = []   # px rects (x, y, w, h) of every block of the last rect_courses() call


# ------------------------------------------------------------------ stone
def rect_courses(h, w, courses, wmin, wmax, seed, gap, warp=3.0, round_=7, jitter=True):
    """Running-bond blocks: returns sdf (px, + inside), id map, local coords (-1..1)."""
    g = rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    wx = fnoise(h, w, 90, beta=2.2, seed=seed + 1) * warp; wy = fnoise(h, w, 120, beta=2.2, seed=seed + 2) * warp
    X = (x + wx) % w; Y = (y + wy) % h
    hs = np.ones(courses) + (g.uniform(-.16, .16, courses) if jitter else 0); hs = hs / hs.sum() * h
    ye = np.r_[0, np.cumsum(hs)]
    RECTS.clear()
    sdf = np.zeros((h, w)); ids = np.zeros((h, w), int); lx = np.zeros((h, w)); ly = np.zeros((h, w)); nid = 0
    row = np.clip(np.searchsorted(ye, Y, 'right') - 1, 0, courses - 1)
    for c in range(courses):
        ws = []
        while sum(ws) < w: ws.append(g.uniform(wmin, wmax))
        ws = np.array(ws); ws = ws / ws.sum() * w
        xe = np.r_[0, np.cumsum(ws)]; off = g.uniform(0, w)
        m = row == c
        RECTS.extend([[float(xe[j] + off), float(ye[c]), float(ws[j]), float(hs[c])] for j in range(len(ws))])
        xx = (X[m] - off) % w; k = np.clip(np.searchsorted(xe, xx, 'right') - 1, 0, len(ws) - 1)
        hw = ws[k] / 2; hh = hs[c] / 2
        dx = xx - (xe[k] + hw); dy = Y[m] - (ye[c] + hh)
        r = round_ * (0.6 + 0.9 * g.random(len(ws)))[k]
        qx = np.abs(dx) - (hw - gap / 2 - r); qy = np.abs(dy) - (hh - gap / 2 - r)
        sdf[m] = -(np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r)
        ids[m] = nid + k; lx[m] = dx / hw; ly[m] = dy / hh; nid += len(ws)
    return sdf, ids, lx, ly, nid


def stone_surface(sdf, ids, lx, ly, nid, seed, pal, mortar, bevel=9, relief=9, tool=0.5, moss=0.35, pit=1.0, wear=.5):
    g = rng(seed + 50); h, w = sdf.shape
    nb = fnoise(h, w, 60, beta=1.4, seed=seed + 3); nf = fnoise(h, w, 9, beta=1.0, seed=seed + 4); nl = fnoise(h, w, 400, beta=2, seed=seed + 5)
    e = sdf + nb * 1.6 + nf * .7
    chip = smooth(1.25, 2.4, fnoise(h, w, 34, beta=2.4, seed=seed + 6)) * np.exp(-np.maximum(sdf, 0) / 11)
    prof = smooth(-1.5, bevel, e - chip * 12)
    ph = g.uniform(-.55, .45, nid)[ids]; tx = g.normal(0, .22, nid)[ids]; ty = g.normal(0, .2, nid)[ids]
    ang = g.uniform(-.5, .5, nid)[ids] + .75
    yy, xx = np.mgrid[0:h, 0:w]
    # chisel dressing, broken up
    marks = np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * 0.62 + nb * 1.2)
    marks *= n01(fnoise(h, w, 80, beta=2, seed=seed + 7), .9) * (g.random(nid) > .35)[ids]
    pits = smooth(1.35, 2.3, fnoise(h, w, 12, beta=2.0, seed=seed + 8)) * pit
    body = 1 + ph * .5 + tx * lx * .5 + ty * ly * .5 + nb * .13 + nl * .05
    hgt = prof * relief * body + nf * .30 * prof - pits * 2.2 + marks * .45 * tool * prof
    hgt += (1 - prof) * (fnoise(h, w, 14, beta=1.2, seed=seed + 9) * .5)
    pal = np.asarray(pal, float)
    pick = g.integers(0, len(pal), nid); c = pal[pick] * g.uniform(.80, 1.16, nid)[:, None]
    col = c[ids]
    col = col * (1 + .10 * nb + .055 * nf + .05 * nl)[..., None]
    # mineral blotches
    blot = smooth(.6, 2.0, fnoise(h, w, 70, beta=1.7, seed=seed + 10)); col = mix(col, col * [1.12, 1.03, .88], blot * .7)
    edge = np.exp(-((sdf - bevel * .75) / (bevel * .45)) ** 2) * n01(nb, 1.2) * prof
    col = mix(col, col * 1.32 + .03, edge * wear)
    col = mix(col, col * .62, pits * .8)
    mort = np.asarray(mortar) * (1 + .13 * fnoise(h, w, 10, beta=1.0, seed=seed + 11) + .1 * nl)[..., None]
    col = mix(mort, col, prof)
    # soot / rain streaks (vertical), moss in joints
    st = smooth(.4, 2.2, fnoise(h, w, 24, 420, beta=1.6, seed=seed + 12)); col = mix(col, col * [.66, .66, .68], st * .5)
    ms = smooth(.9, 2.2, fnoise(h, w, 230, beta=1.8, seed=seed + 13) * 1.15 + (1 - prof) * .75 + nf * .15) * moss
    mc = mix([.21, .225, .12], [.37, .375, .20], n01(fnoise(h, w, 8, beta=1, seed=seed + 14), 1))
    col = mix(col, mc, np.clip(ms * (.35 + .75 * (1 - prof)), 0, 1)); hgt += ms * (1 + nf * .6) * 1.0
    col = mix(col, col.mean(-1, keepdims=True) * [1.05, 1.0, .93], .32) * 1.08
    lich = smooth(1.75, 2.3, fnoise(h, w, 42, beta=1.6, seed=seed + 15)) * prof; col = mix(col, [.66, .66, .52], lich * .55)
    rough = .80 + .06 * nf + .08 * (1 - prof) - .07 * edge
    return col, hgt, rough, prof


def stone():
    d = rect_courses(N, N, 10, 125, 285, 11, 5.5, warp=2.6)
    pal = [[.565, .545, .505], [.60, .57, .51], [.51, .505, .495], [.62, .575, .49], [.54, .50, .455], [.575, .565, .54]]
    c, h, r, p = stone_surface(*d, 11, pal, [.36, .335, .30])
    save('stone', c, h, r, np.zeros_like(r), .8)
    json.dump(RECTS, open(f'{OUT}/stone_rects.json', 'w'))


def cobble(h, w, r, seed, sx=.72, warp=9):
    pts = poisson(h, w, r, seed, sx, 1.0)
    t = cKDTree(np.c_[pts[:, 0] * sx, pts[:, 1]] % [w * sx, h], boxsize=[w * sx, h])
    y, x = np.mgrid[0:h, 0:w].astype(float)
    x = x + fnoise(h, w, 70, beta=2, seed=seed + 1) * warp * .6; y = y + fnoise(h, w, 70, beta=2, seed=seed + 2) * warp * .6
    q = np.c_[(x.ravel() * sx) % (w * sx), y.ravel() % h]
    dd, ii = t.query(q, k=2, workers=2)
    P = np.c_[pts[:, 0] * sx, pts[:, 1]]
    a, b = P[ii[:, 0]], P[ii[:, 1]]; box = np.array([w * sx, h])
    ab = b - a; ab -= box * np.round(ab / box); qa = q - a; qa -= box * np.round(qa / box)
    ln = np.linalg.norm(ab, axis=1); sd = ln / 2 - (qa * ab).sum(1) / ln
    lx = (qa[:, 0] / r).reshape(h, w); ly = (qa[:, 1] / r).reshape(h, w)
    return sd.reshape(h, w), ii[:, 0].reshape(h, w), lx, ly, len(pts)


def rubble():
    sd, ids, lx, ly, n = cobble(N, N, 88, 21, .74, 5)
    pal = [[.50, .47, .425], [.56, .52, .455], [.44, .43, .415], [.58, .51, .41], [.47, .42, .37], [.41, .42, .43]]
    dome = np.clip(1 - (lx ** 2 + ly ** 2), 0, 1)
    c, h, r, p = stone_surface(sd - 1.2, ids, lx, ly, n, 21, pal, [.40, .36, .30], bevel=13, relief=15, tool=.12, moss=.42, pit=1.2, wear=.35)
    h += dome * 6 * p
    save('rubble', c * (.9 + .16 * dome[..., None]), h, r, np.zeros_like(r), .72)


def slate():
    rows = 12; H = N // rows; g = rng(31); h = np.zeros((N, N)); col = np.zeros((N, N, 3)); r = np.full((N, N), .6)
    y, x = np.mgrid[0:N, 0:N].astype(float)
    wob = fnoise(N, N, 160, beta=2.2, seed=32) * 1.6
    pal = np.array([[.305, .335, .385], [.265, .285, .33], [.35, .355, .375], [.33, .305, .335], [.385, .36, .34], [.24, .265, .295]])
    nb = fnoise(N, N, 40, beta=1.6, seed=33); nf = fnoise(N, N, 60, 8, beta=1.1, seed=34)
    RH = N / rows
    # paint rows bottom-up in image space so upper rows overlap lower ones; each tile hangs below its row line
    top = np.full((N, N), -1e9)
    for k in range(rows):
        ws = []
        while sum(ws) < N: ws.append(g.uniform(58, 104))
        ws = np.array(ws) / sum(ws) * N; xe = np.r_[0, np.cumsum(ws)]; off = g.uniform(0, N)
        xx = (x - off) % N; i = np.clip(np.searchsorted(xe, xx, 'right') - 1, 0, len(ws) - 1)
        nT = len(ws); lx = (xx - xe[i]) / ws[i]
        drop = g.normal(0, 4.5, nT); sl = g.normal(0, 5, nT)
        yl = ((y - k * RH + wob) % N)           # 0 at tile top, RH at next line
        ln = RH * 1.34 + drop[i] + sl[i] * (lx - .5) + nb * 1.3
        # clipped corners
        cl = g.choice([0, 0, 0, 14, 22], nT)[i]; cr = g.choice([0, 0, 0, 14, 24], nT)[i]
        ln = ln - np.maximum(0, cl - lx * ws[i]) - np.maximum(0, cr - (1 - lx) * ws[i])
        ins = (yl < ln) & (np.minimum(lx, 1 - lx) * ws[i] > 1.4)
        ed = np.minimum(ln - yl, np.minimum(lx, 1 - lx) * ws[i])
        hh = 3 + yl / RH * 9 + g.uniform(-1.4, 1.6, nT)[i] + (lx - .5) * g.normal(0, 2, nT)[i] - np.exp(-ed / 2.2) * 2.6
        c = pal[g.integers(0, len(pal), nT)][i] * g.uniform(.76, 1.22, nT)[i][..., None]
        m = ins & (hh > top); top[m] = hh[m]; col[m] = c[m]
        wear = np.exp(-ed / 3.0); col[m] = mix(col, col * 1.45 + .04, wear * .6)[m]
        r[m] = (.52 + g.uniform(-.08, .1, nT)[i])[m]
    gap = top < -1e8; top[gap] = 0; col[gap] = .08
    h = top + nf * .5 + nb * .35
    ms = smooth(1.4, 2.6, fnoise(N, N, 200, beta=1.8, seed=35) + (1 - cavity(h, (4,), .1)) * 1.4 + nb * .2)
    col = col * (1 + .07 * nf + .09 * nb)[..., None]
    col = mix(col, mix([.24, .27, .12], [.42, .42, .20], n01(nf, 1)), ms * .42); h += ms * 1.5
    st = smooth(.9, 2.3, fnoise(N, N, 30, 300, beta=1.7, seed=36)); col = mix(col, col * [1.25, 1.15, 1.0] + .03, st * .3)
    ao = cavity(h, (3, 9), .13); save('slate', col * (.45 + .55 * ao[..., None]), h, r + ms * .3 + .05 * nb, 0 * r, .75, ao)


def thatch():
    g = rng(41); y, x = np.mgrid[0:N, 0:N].astype(float); layers = 5; LH = N / layers
    h = np.full((N, N), -1e9); col = np.zeros((N, N, 3))
    for k in range(layers):
        s1 = fnoise(N, N, 4, 130, beta=1.1, seed=42 + k); s2 = fnoise(N, N, 14, 150, beta=1.4, seed=52 + k)
        lean = fnoise(N, N, 500, 900, beta=2.6, seed=62 + k) * 9
        s1 = remap(s1, lean + 0, 0 * lean); s2 = remap(s2, lean, 0 * lean)
        rag = fnoise(N, N, 7, 2000, beta=.55, seed=72 + k)[0] * 11 + fnoise(N, N, 240, 4000, beta=2, seed=82 + k)[0] * 13
        yl = (y - k * LH) % N; ln = LH * 1.32 + rag[None, :] + s1 * 5
        m = yl < ln
        hh = yl / LH * 19 + s1 * 1.8 + s2 * 2.0 - np.exp(-(ln - yl) / 7) * 5
        c = mix([.40, .315, .19], [.69, .575, .37], n01(s1 * .75 + s2 * .5, .9)) * (0.80 + .26 * np.clip(yl / LH, 0, 1.3))[..., None]
        grey = n01(fnoise(N, N, 300, beta=2, seed=92 + k), .9); c = mix(c, c.mean(-1, keepdims=True) * [1.0, .97, .90], grey * .62)
        c = mix(c, c * .5, np.exp(-(ln - yl) / 4) * .55)
        u = m & (hh > h); h[u] = hh[u]; col[u] = c[u]
    ao = cavity(h, (2, 7, 16), .13)
    ms = smooth(1.2, 2.2, fnoise(N, N, 200, beta=1.8, seed=98)) * .45; col = mix(col, [.31, .33, .15], ms)
    save('thatch', col * (.42 + .58 * ao[..., None]), h, .9 + 0 * h, 0 * h, .5, ao)


def plaster():
    nl = fnoise(N, N, 420, beta=1.9, seed=101); nb = fnoise(N, N, 60, beta=1.6, seed=102); nf = fnoise(N, N, 7, beta=1, seed=103)
    trowel = fnoise(N, N, 170, 28, beta=1.8, seed=104)
    base = mix([.70, .635, .52], [.83, .785, .685], n01(nl * .8 + nb * .5, .9)) * (1 + .03 * nf + .025 * trowel)[..., None]
    h = trowel * 1.0 + nb * .9 + nf * .22
    # cracks = voronoi edges, warped, masked
    sd, ids, lx, ly, n = cobble(N, N, 120, 105, 1.0, 30)
    cm = smooth(.2, 1.4, fnoise(N, N, 260, beta=2, seed=106)); cr = np.exp(-(sd / 1.3) ** 2) * cm
    h -= cr * 3; base = mix(base, [.36, .30, .23], cr * .75)
    # fallen patches showing clay daub with straw
    f = fnoise(N, N, 200, beta=2.0, seed=107) + nb * .22; hole = smooth(1.95, 2.05, f); rim = smooth(1.7, 1.95, f) * (1 - hole)
    straw = fnoise(N, N, 40, 5, beta=1.2, seed=108); daub = mix([.42, .31, .205], [.56, .43, .29], n01(straw, .9))
    base = mix(base, daub, hole); base = mix(base, base * .84, rim); h = h - hole * 6 + hole * straw * 1.0
    st = smooth(.3, 2.3, fnoise(N, N, 36, 520, beta=1.6, seed=109)); base = mix(base, base * [.72, .66, .56], st * .55)
    save('plaster', base, h, .9 - .03 * nb, 0 * h, .8)


# ------------------------------------------------------------------ trim sheet
# name: (top px, height px)  (image space, row 0 = top)
STRIPS = dict(planks=(0, 240), beamA=(240, 84), beamB=(324, 84), log=(408, 104), bark=(512, 104), cells=(616, 128),
              band=(744, 48), plate=(792, 72), rope=(864, 32), bone=(896, 64), leather=(960, 64))
CELLS = ['endsq', 'endround', 'window', 'void', 'barreltop', 'boss', 'shutter', 'glow']


def wood(hh, n, seed, dark, light, grey, gap=3, edge=5, rnd=2.5, knots=3, crack=.8):
    """n boards stacked in V, grain along U."""
    W = N; g = rng(seed); h = np.zeros((hh, W)); col = np.zeros((hh, W, 3)); ed = np.zeros((hh, W))
    es = np.r_[0, np.cumsum(np.ones(n) + g.uniform(-.17, .17, n) * (n > 1))]; es = np.round(es / es[-1] * hh).astype(int)
    for i in range(n):
        a, b = es[i], es[i + 1]; H = b - a; P = max(128, 2 * H)
        y, x = np.mgrid[0:P, 0:W].astype(float)
        bend = fnoise(P, W, 300, 90, beta=2.4, seed=seed + 10 * i + 1) * 5
        kn = np.zeros((P, W)); kd = np.full((P, W), 1e9)
        for _ in range(knots):
            kx, ky, kr = g.uniform(0, W), g.uniform(.2, .8) * H, g.uniform(3.5, 8)
            dx = (x - kx + W / 2) % W - W / 2; dy = y - ky
            d = np.hypot(dx / 1.8, dy); kd = np.minimum(kd, d / kr)
            bend += np.sign(dy) * -kr * 1.5 * np.exp(-(dx / 60) ** 2) * np.exp(-np.abs(dy) / 26)
        def al(lx, ly, be, s): return ndi.map_coordinates(fnoise(P, W, lx, ly, beta=be, seed=seed + 10 * i + s), [(y + bend) % P, x], order=1, mode='grid-wrap')
        g1 = al(500, 9, 1.35, 2); g2 = al(180, 3.5, .9, 3); g3 = al(700, 40, 2, 4)
        ck = smooth(1.7, 2.5, al(260, 5, 1.6, 5)) * crack
        t = n01(g1 * .8 + g2 * .4 + g3 * .5, .85)
        c = mix(dark, light, t) * g.uniform(.82, 1.14)
        gy = n01(fnoise(P, W, 260, 60, beta=2, seed=seed + 10 * i + 6), .9); c = mix(c, c.mean(-1, keepdims=True) * np.asarray(grey), gy * .55)
        kk = np.exp(-(kd / 1.1) ** 2); c = mix(c, c * .42, kk * .8); c = mix(c, c * .40, ck * .85)
        hg = g1 * .55 + g2 * .35 + g3 * .4 - ck * 3 + kk * .8
        c, hg = c[:H], hg[:H]; yy = np.arange(H)[:, None] + fnoise(P, W, 60, 30, beta=1.6, seed=seed + 10 * i + 7)[:H] * 1.1
        e = np.minimum(yy, H - 1 - yy); pr = 1 - np.exp(-np.maximum(e, 0) / rnd)
        ch = smooth(1.3, 2.1, fnoise(P, W, 30, 12, beta=2, seed=seed + 10 * i + 8)[:H]) * np.exp(-e / 7); pr = pr - ch * .5
        wr = np.exp(-((e - edge) / 3.2) ** 2) * n01(fnoise(P, W, 50, 20, beta=1.6, seed=seed + 10 * i + 9)[:H], 1.1)
        c = mix(c, c * 1.5 + .05, wr * .5); c = mix(c * .22, c, smooth(0, gap, e))
        h[a:b] = hg + pr * 6.5; col[a:b] = c; ed[a:b] = e
    return col, h, .80 - .05 * n01(h - 6, .5), 0 * h


def iron(hh, seed, rivets=0, tone=1.0):
    P = max(128, hh * 2); W = N
    nb = fnoise(P, W, 46, beta=1.9, seed=seed)[:hh]; nf = fnoise(P, W, 8, beta=1, seed=seed + 1)[:hh]; nl = fnoise(P, W, 200, beta=2, seed=seed + 2)[:hh]
    y, x = np.mgrid[0:hh, 0:W].astype(float); e = np.minimum(y, hh - 1 - y) + nb * .8
    c = mix([.27, .275, .29], [.50, .505, .52], n01(nb * .7 + nf * .4, .9)); rust = smooth(.5, 1.7, nl + nf * .35 + nb * .4); c = mix(c, mix([.27, .16, .095], [.44, .27, .15], n01(nf, 1)), rust * .72)
    h = nb * .9 + nf * .25 + smooth(0, 5, e) * 4.5; ed = np.exp(-((e - 4) / 2.2) ** 2); c = mix(c, c * 1.7 + .08, ed * .55)
    m = .62 - rust * .5; r = .46 + rust * .35 + nf * .04
    if rivets:
        for cx in np.arange(rivets / 2, W, rivets):
            d = np.hypot(x - cx, y - hh / 2); q = np.clip(1 - (d / 8.5) ** 2, 0, 1); h += np.sqrt(q) * 7; ring = np.exp(-((d - 10) / 2) ** 2)
            c = mix(c, c * .5, ring * .6); c = mix(c, c * 1.4 + .05, smooth(.3, 1, q) * .6)
    c = mix(c * .3, c, smooth(0, 2, e)); return c * tone, h, r, m


def cells(hh, seed):
    W = N; col = np.zeros((hh, W, 3)); h = np.zeros((hh, W)); r = np.full((hh, W), .85); m = np.zeros((hh, W))
    y, x = np.mgrid[0:hh, 0:hh].astype(float); cx = cy = hh / 2 - .5; dx, dy = x - cx, y - cy; d = np.hypot(dx, dy); an = np.arctan2(dy, dx)
    nb = fnoise(128, 128, 40, beta=1.8, seed=seed); nf = fnoise(128, 128, 7, beta=1, seed=seed + 1)
    def rings(cxo, cyo, rad):
        dd = np.hypot(x - cx - cxo, y - cy - cyo) + nb * 2.2; g1 = np.sin(dd * 1.15 + nb * .6)
        ck = np.exp(-(np.abs(np.sin(an * 3.5 + nb * .35)) * d / 2.0) ** 2) * smooth(6, 30, d)
        c = mix([.40, .29, .18], [.62, .485, .32], n01(g1 + nf * .5, .8)); c = mix(c, c * .35, ck * .8); c = mix(c, c * .72, smooth(rad * .5, rad, d) * .6)
        return c, g1 * .5 - ck * 3
    def put(i, c, hg, rr=.85, mm=0.):
        s = slice(i * hh, (i + 1) * hh); col[:, s] = c; h[:, s] = hg; r[:, s] = rr; m[:, s] = mm
    c, q = rings(26, -18, 80); e = 64 - np.maximum(abs(dx), abs(dy)); put(0, mix(c * .5, c, smooth(0, 7, e)), q + smooth(0, 6, e) * 4)
    c, q = rings(3, 2, 62); e = 62 - d; c = mix([.21, .155, .10], c, smooth(4, 9, e + nb)); put(1, c, q + smooth(-2, 6, e) * 5)
    # leaded window
    u, v = (dx + dy) / 15, (dx - dy) / 15; ld = np.minimum(abs(u - np.round(u)), abs(v - np.round(v))) * 15; lead = np.exp(-(ld / 1.7) ** 2)
    pid = (np.floor(u + .5) * 7 + np.floor(v + .5) * 13) % 11 / 11; g = mix([.075, .10, .115], [.24, .29, .27], pid[..., None] * .8 + .2 * n01(nb)[..., None])
    fr = smooth(9, 8, 64 - np.maximum(abs(dx), abs(dy))) + smooth(4.5, 3.5, abs(dx)); fr = np.clip(fr, 0, 1)
    c = mix(g, [.13, .13, .135], lead); c = mix(c, mix([.24, .165, .10], [.42, .31, .2], n01(nf)), fr); put(2, c, lead * 2 + fr * 6 + pid * .6, mix(.18, .6, lead)[..., 0] * (1 - fr) + .8 * fr)
    put(3, np.array([.018, .016, .015]) * np.ones((hh, hh, 1)), 0 * d, 1.)
    # barrel / shield top: boards + rim
    bd = np.abs(((dx + 64) / 21.4) % 1 - .5) * 21.4; ge = fnoise(128, 128, 5, 300, beta=1.2, seed=seed + 4)
    c = mix([.27, .19, .115], [.50, .37, .235], n01(ge, .9)); jn = smooth(8.4, 10.4, bd); c = mix(c, c * .25, jn); rim = smooth(53, 56, d)
    c = mix(c, [.31, .31, .32], rim); c = mix(c, c * .4, np.exp(-((d - 52) / 2.5) ** 2) * .8); put(4, c, ge * .5 - jn * 4 + rim * 6, .8 - rim * .35, rim * .8)
    q = np.clip(1 - (d / 46) ** 2, 0, 1); c = mix([.21, .21, .225], [.50, .50, .52], n01(nb * .5 + nf * .3 + q * 1.8 - .8, 1.)); ring = np.exp(-((d - 47) / 3) ** 2); c = mix(c, c * .35, ring)
    put(5, c, np.sqrt(q) * 24 + nb * .6, .42, .9)
    # shutter boards with iron straps
    bd = np.abs(((dx + 64) / 32) % 1 - .5) * 32; c = mix([.25, .17, .105], [.45, .33, .21], n01(ge, .9)); jn = smooth(13.6, 15.6, bd); c = mix(c, c * .22, jn)
    st = smooth(9, 7.6, np.minimum(abs(dy - 34), abs(dy + 34))); riv = np.exp(-(((bd) / 4) ** 2 + (np.minimum(abs(dy - 34), abs(dy + 34)) / 4) ** 2)); c = mix(c, mix([.17, .17, .18], [.34, .33, .33], n01(nb)), st); c = mix(c, c * 1.8, riv * .7)
    put(6, c, ge * .5 - jn * 4 + st * 4 + riv * 5, .8 - st * .3, st * .8)
    # warm glow window (used for lit windows / embers); emissive is optional in engine
    fl = n01(nb * .6 - d / 40 + .9, 1.); c = mix([.10, .045, .02], [.95, .62, .22], fl); em = smooth(.2, 1.2, fnoise(128, 128, 18, beta=1.7, seed=seed + 9)); put(7, mix(c, c * .25, em * .8), -em * 3, .95)
    return col, h, r, m


def rope(hh, seed):
    y, x = np.mgrid[0:hh, 0:N].astype(float); t = (y - hh / 2 + .5) / (hh / 2); ph = x / N * 2 * np.pi * 40 + np.arcsin(np.clip(t, -.99, .99)) * 1.4
    s = np.abs(np.sin(ph)); fib = fnoise(128, N, 14, 4, beta=1, seed=seed)[:hh]; c = mix([.27, .205, .125], [.62, .51, .345], np.clip(s * .85 + fib * .13, 0, 1)); return c, s * 5 + fib * .4 + np.sqrt(np.clip(1 - t * t, 0, 1)) * 5, .92 + 0 * s, 0 * s


def bone(hh, seed):
    a = fnoise(128, N, 180, 10, beta=1.5, seed=seed)[:hh]; b = fnoise(128, N, 60, beta=1.8, seed=seed + 1)[:hh]; f = fnoise(128, N, 7, beta=1, seed=seed + 2)[:hh]
    ck = smooth(1.75, 2.4, fnoise(128, N, 200, 7, beta=1.7, seed=seed + 3)[:hh]); c = mix([.60, .505, .36], [.86, .80, .665], n01(a * .5 + b * .6, .9)); c = mix(c, [.30, .22, .14], ck * .75); pit = smooth(1.5, 2.4, f + b * .3); c = mix(c, c * .6, pit * .6)
    return c, a * .5 + b * .5 - ck * 2.6 - pit, .62 + .05 * f, 0 * a


def leather(hh, seed):
    a = fnoise(128, N, 90, beta=1.8, seed=seed)[:hh]; f = np.abs(fnoise(128, N, 9, beta=1.3, seed=seed + 1)[:hh]); y, x = np.mgrid[0:hh, 0:N].astype(float); e = np.minimum(y, hh - 1 - y)
    c = mix([.215, .13, .075], [.42, .27, .16], n01(a * .8 - f * .3 + .3, .8)); st = np.exp(-((e - 10) / 2) ** 2) * (np.sin(x / N * 2 * np.pi * 64) > -.1); c = mix(c, [.62, .53, .38], st * .75)
    c = mix(c * .35, c, smooth(0, 3, e)); return c, a * .8 - f * .9 + smooth(0, 5, e) * 3 + st * 1.8 - np.exp(-((e - 10) / 4) ** 2) * 1.2, .68 + .06 * a, 0 * a


def trim():
    B = np.zeros((N, N, 3)); H = np.zeros((N, N)); R = np.zeros((N, N)); M = np.zeros((N, N)); NM = np.zeros((N, N, 3)); A = np.ones((N, N))
    oakD, oakL, gr = [.265, .19, .125], [.56, .43, .30], [1.10, 1.03, .93]
    src = dict(planks=wood(240, 4, 200, [.29, .215, .15], [.61, .49, .355], gr, edge=6),
               beamA=wood(84, 1, 260, oakD, oakL, gr, gap=4, edge=6, rnd=4, crack=1), beamB=wood(84, 1, 300, [.235, .168, .11], [.50, .385, .27], gr, gap=4, edge=6, rnd=4, crack=1),
               log=wood(104, 1, 340, [.32, .235, .155], [.62, .485, .335], gr, gap=0, edge=-20, rnd=.1, knots=5), cells=cells(128, 420), band=iron(48, 440, 64), plate=iron(72, 460),
               rope=rope(32, 480), bone=bone(64, 500), leather=leather(64, 520))
    bk = fnoise(208, N, 130, 11, beta=1.3, seed=380)[:104]; b2 = fnoise(208, N, 44, 6, beta=1.4, seed=381)[:104]; pl = smooth(-.3, .5, bk + b2 * .6)
    src['bark'] = (mix([.115, .085, .062], [.40, .315, .235], np.clip(pl * .75 + b2 * .12, 0, 1)), pl * 6 + b2 * .8, .93 + 0 * bk, 0 * bk)
    for k, (c, h, r, m) in src.items():
        y0, hh = STRIPS[k]; s = slice(y0, y0 + hh)
        ao = np.clip(1 - np.maximum(0, ndi.gaussian_filter(h, 4, mode=('nearest', 'wrap')) - h) * .13, .3, 1)
        B[s] = c * (.55 + .45 * ao[..., None]); R[s] = r; M[s] = m; A[s] = ao
        NM[s] = normal_from_height(h, .62 if k != 'cells' else .7, wrap_y=False) * .5 + .5
    save('trim', B, H, R, M, 1, A); cv2.imwrite(f'{OUT}/trim_normal.png', (NM[..., ::-1] * 255 + .5).astype(np.uint8))


# ------------------------------------------------------------------ fabric
FSTRIPS = dict(canvas=(0, 448), hide=(448, 448), fur=(896, 80), hem=(976, 48))


def fabric():
    B = np.zeros((N, N, 3)); H = np.zeros((N, N)); R = np.full((N, N), .92)
    hh = 448; y, x = np.mgrid[0:hh, 0:N].astype(float)
    nl = fnoise(512, N, 300, beta=2, seed=600)[:hh]; nb = fnoise(512, N, 50, beta=1.7, seed=601)[:hh]; nf = fnoise(512, N, 4, beta=.6, seed=602)[:hh]
    weave = np.sin(x * np.pi / 2.0) * np.cos(y * np.pi / 2.0); slub = fnoise(512, N, 90, 2, beta=.8, seed=603)[:hh] + fnoise(512, N, 2, 90, beta=.8, seed=604)[:hh]
    fold = fnoise(512, N, 90, 460, beta=2.4, seed=605)[:hh]
    c = np.array([.80, .775, .72]) * (1 + .05 * nl + .03 * slub + .035 * weave + .05 * fold)[..., None]
    stn = smooth(.7, 2.2, fnoise(512, N, 180, beta=1.8, seed=606)[:hh]); c = mix(c, c * [.80, .72, .58], stn * .6)
    h = weave * .5 + slub * .3 + fold * 3.2 + nb * .4
    for sx in (0, 512):  # panel seams
        d = np.abs((x - sx - 256 + 512) % N - 512); s = np.exp(-(d / 7) ** 2); h += s * 3 - np.exp(-(d / 2) ** 2) * 2.5
        st = np.exp(-((np.abs(d - 5)) / 1.5) ** 2) * (np.sin(y * .7) > 0); c = mix(c, c * .6, st * .7); c = mix(c, c * .82, np.exp(-(d / 2) ** 2))
    B[:hh], H[:hh] = c, h
    # patched hides
    sd, ids, lx, ly, n = cobble(512, N, 205, 611, .75, 7); sd, ids, lx, ly = [a[:hh] for a in (sd, ids, lx, ly)]
    sd = np.minimum(sd, np.minimum(y, hh - 1 - y) + 4); g = rng(612)
    pal = np.array([[.47, .36, .25], [.41, .30, .205], [.54, .43, .31], [.37, .285, .21], [.50, .41, .31], [.44, .32, .215]])
    a = fnoise(512, N, 120, beta=1.9, seed=613)[:hh]; wr = np.abs(fnoise(512, N, 40, 22, beta=1.6, seed=614)[:hh]); fi = fnoise(512, N, 6, beta=1., seed=615)[:hh]
    c = pal[g.integers(0, 6, n)][ids] * g.uniform(.85, 1.18, n)[ids][..., None] * (1 + .10 * a - .07 * wr + .06 * fi)[..., None]
    spot = smooth(.9, 1.5, fnoise(512, N, 70, beta=2, seed=616)[:hh]) * (g.random(n) > .5)[ids]; c = mix(c, c * .55, spot * .7)
    lift = 1 - np.exp(-np.maximum(sd, 0) / 5); c = mix(c * .55, c, smooth(0, 4, sd)); rimw = np.exp(-((sd - 8) / 3) ** 2); c = mix(c, c * 1.3 + .03, rimw * .4)
    along = np.arctan2(ly, lx); st = np.exp(-((sd - 11) / 5.5) ** 2) * (np.sin(along * 26 + g.uniform(0, 6, n)[ids]) > .62); c = mix(c, [.62, .52, .37], st * .7)
    B[448:896] = c; H[448:896] = lift * 6 + g.uniform(0, 3, n)[ids] + a * 1.2 - wr * 1.3 + fi * .3 + st * 2.2; R[448:896] = .82 + .05 * fi
    f1 = fnoise(160, N, 5, 60, beta=1.1, seed=620)[:80]; f2 = fnoise(160, N, 30, 60, beta=1.6, seed=621)[:80]
    B[896:976] = mix([.17, .125, .085], [.55, .44, .31], n01(f1 * .8 + f2 * .7, .9)); H[896:976] = f1 * 2.2 + f2 * 3
    yy = np.arange(48)[:, None]; xx = np.arange(N)[None]; zz = np.abs(((xx / 32 + yy / 32) % 1) - .5) * 2; hm = fnoise(96, N, 6, beta=.9, seed=630)[:48]
    B[976:] = mix([.52, .40, .16], [.86, .72, .38], n01(np.sin(zz * 6) + hm * .4, .8)); H[976:] = np.sin(zz * 6) * 1.6 + smooth(0, 6, np.minimum(yy, 47 - yy)) * 3 + hm * .3
    ao = cavity(H, (3, 9), .1); save('fabric', B * (.6 + .4 * ao[..., None]), H, R, 0 * R, .6, ao)


def rock():
    n = 512; sd, ids, lx, ly, k = cobble(n, n, 90, 701, 1., 14); g = rng(702); nb = fnoise(n, n, 70, beta=1.7, seed=703); nf = fnoise(n, n, 10, beta=1.1, seed=704); cr = np.exp(-(sd / 2.2) ** 2) * smooth(-.4, 1, fnoise(n, n, 150, beta=2, seed=705))
    fac = g.uniform(-1, 1, k)[ids] * lx + g.uniform(-1, 1, k)[ids] * ly; h = fac * 9 + nb * 2.2 + nf * .8 - cr * 5
    c = mix([.36, .35, .335], [.63, .61, .57], n01(nb * .5 + nf * .45 + fac * .5, .9)); c = mix(c, [.24, .23, .21], cr * .7); li = smooth(1.0, 1.9, fnoise(n, n, 60, beta=1.5, seed=706) + nf * .2); c = mix(c, [.60, .60, .47], li * .5); ms = smooth(.9, 2, fnoise(n, n, 130, beta=1.7, seed=707) + nf * .3); c = mix(c, [.27, .29, .16], ms * .55)
    save('rock', c, h, .88 + 0 * h, 0 * h, .6, orm_size=256)


ALL = dict(rock=rock, stone=stone, rubble=rubble, slate=slate, thatch=thatch, plaster=plaster, trim=trim, fabric=fabric)
if __name__ == '__main__':
    import time
    for k in (sys.argv[1:] or ALL):
        t = time.time(); ALL[k](); print(k, round(time.time() - t, 1), 's')
