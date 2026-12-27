"""Atlas for the campaign-map miniatures: U-tiling strips, 128 px per map unit, plus an emissive map for lit windows."""
from textures import *
MS = dict(ashlar=(0, 96), roof=(96, 96), obsidian=(192, 96), ivory=(288, 96), granite=(384, 96), planks=(480, 48), thatch=(528, 48), hide=(576, 48), foliage=(624, 96), ground=(720, 96), cliff=(816, 128), gold=(944, 24), bone=(968, 24), cells=(992, 32))
MC = ['warm', 'violet', 'gate', 'void', 'ember', 'boss', 'teal', 'red']


def blocks(hh, courses, wmin, wmax, seed, pal, mort, rel=5, mossy=.2, bev=5):
    # periodic in V is not needed: strips are inset
    d = rect_courses(hh, N, courses, wmin, wmax, seed, 3, warp=1.0, round_=3); sdf, ids, lx, ly, nid = d; g = rng(seed + 9); nb = np.tile(fnoise(96, N, 40, beta=1.6, seed=seed + 1), (2, 1))[:hh]; nf = np.tile(fnoise(96, N, 7, beta=1., seed=seed + 2), (2, 1))[:hh]
    p = smooth(-.5, bev, sdf + nb * .6); h = p * rel * (1 + g.uniform(-.3, .3, nid)[ids]) + nf * .25; c = np.asarray(pal)[g.integers(0, len(pal), nid)][ids] * g.uniform(.82, 1.15, nid)[ids][..., None] * (1 + .08 * nb + .06 * nf)[..., None]; e = np.exp(-((sdf - 4) / 2) ** 2); c = mix(c, c * 1.35 + .03, e * .5); c = mix(np.asarray(mort) * np.ones((hh, N, 1)), c, p); return c, h, .8 - .05 * nb, 0 * h


def atlas():
    B = np.zeros((N, N, 3)); Hh = np.zeros((N, N)); R = np.full((N, N), .8); M_ = np.zeros((N, N)); NM = np.zeros((N, N, 3)); A = np.ones((N, N)); E = np.zeros((N, N, 3)); s = {}
    fn = lambda hh, lx, ly, be, sd: fnoise(256, N, lx, ly, beta=be, seed=sd)[:hh]
    s['ashlar'] = blocks(96, 4, 34, 66, 801, [[.62, .585, .52], [.56, .54, .50], [.67, .62, .53]], [.33, .30, .26])
    # neutral roof tiles - tinted by vertex colour
    y, x = np.mgrid[0:96, 0:N].astype(float); k = np.floor(y / 16); xx = (x + (k % 2) * 8) % 16; ly = y % 16; g = rng(805); tid = ((x + (k % 2) * 8) // 16 + k * 70).astype(int); v = g.uniform(.72, 1.0, 1000)[tid % 1000]; ed = np.minimum(np.minimum(xx, 16 - xx), 16 - ly); c = np.array([.86, .84, .82]) * (v * (1 + .05 * fn(96, 30, 30, 1.6, 806)))[..., None]; c = c * (.45 + .55 * smooth(0, 3, ed))[..., None]; s['roof'] = (c, ly / 16 * 5 + g.uniform(-1, 1, 1000)[tid % 1000] - np.exp(-ed / 1.5) * 2, .72 + 0 * v, 0 * v)
    c, h, r, m = blocks(96, 3, 50, 120, 811, [[.175, .165, .205], [.13, .125, .16], [.21, .195, .235]], [.035, .03, .045], 4); vv = np.exp(-(np.abs(fn(96, 90, 60, 1.8, 812)) / .035) ** 2); c = mix(c, [.42, .30, .56], vv * .5); s['obsidian'] = (c, h, .38 + 0 * h, m)
    nb = fn(96, 120, 60, 1.8, 821); c = np.array([.86, .835, .77]) * (1 + .04 * nb + .03 * fn(96, 260, 8, 1.4, 822))[..., None]; h = nb * .3; fl = np.abs(x % 64 - 32); fluting = np.exp(-(fl / 3) ** 2); c = mix(c, c * .72, fluting * .8); h -= fluting * 2; w = 48 + 14 * np.sin(x / N * 2 * np.pi * 16); go = np.exp(-((y - w) / 2.6) ** 2) + np.exp(-((y - 96 + w) / 2.6) ** 2) + smooth(8, 6, y) + smooth(88, 90, y); go = np.clip(go, 0, 1); c = mix(c, [.86, .64, .27], go); s['ivory'] = (c, h + go * 2, .5 - .15 * go, go * .7)
    c, h, r, m = blocks(96, 2, 60, 110, 831, [[.40, .425, .46], [.35, .375, .41], [.45, .465, .49]], [.17, .18, .20], 5); kn = np.minimum(np.abs(((x + y) % 32) - 16), np.abs(((x - y) % 32) - 16)); kb = (smooth(20, 22, y) * smooth(44, 42, y)); kn2 = np.exp(-(kn / 2.5) ** 2) * kb; c = mix(c, c * .55, kb); c = mix(c, [.80, .50, .26], kn2); s['granite'] = (c, h * (1 - kb) + kb * 1 + kn2 * 4, .6 - .2 * kn2, kn2 * .75)
    c, h, r, m = wood(48, 4, 841, [.28, .20, .135], [.58, .45, .31], [1.1, 1.03, .93], gap=2, edge=3, rnd=1.5); s['planks'] = (c, h * .6, r, m)
    q = fn(48, 5, 60, 1.1, 851); c = mix([.42, .33, .19], [.76, .63, .39], n01(q, .9)); lay = (np.arange(48)[:, None] % 24) / 24 + fn(48, 9, 2000, .6, 852)[:1] * .06; c = c * (.62 + .45 * np.clip(lay, 0, 1))[..., None]; s['thatch'] = (c, q * 1.2 + lay * 5, .92 + 0 * q, 0 * q)
    a = fn(48, 70, 40, 1.8, 861); st = np.exp(-(((x[:48] % 73) - 36) / 2) ** 2); s['hide'] = (mix([.36, .25, .16], [.62, .47, .32], n01(a, .9)) * (1 - .6 * st)[..., None], a - st * 4, .85 + 0 * a, 0 * a)
    pts = poisson(192, N, 11, 871); t, X, Y = voronoi(192, N, pts); d_, i_ = t.query(np.c_[X.ravel(), Y.ravel()], k=1, workers=2); d_ = d_.reshape(192, N)[:96]; i_ = i_.reshape(192, N)[:96]; lv = rng(872).uniform(.6, 1.15, len(pts))[i_]; c = np.array([.60, .66, .42]) * (lv * (1.12 - .07 * d_))[..., None]; s['foliage'] = (c, -d_ * .9 + lv * 4, .85 + 0 * d_, 0 * d_)
    a, b, f = fn(96, 120, 90, 1.8, 881), fn(96, 26, 26, 1.5, 882), fn(96, 5, 5, .9, 883); c = mix([.36, .30, .20], [.62, .54, .38], n01(a * .7 + b * .5, .9)) * (1 + .09 * f)[..., None]; pb = smooth(1.5, 2., f + b * .4); c = mix(c, [.62, .59, .53], pb * .6); s['ground'] = (c, b * 1.2 + f * .5 + pb * 2, .93 + 0 * a, 0 * a)
    a, b, f = fn(128, 130, 48, 1.8, 891), fn(128, 40, 60, 1.5, 892), fn(128, 7, 7, 1., 893); ck = np.exp(-(np.abs(a * .6 + b * .7) / .07) ** 2); c = mix([.37, .365, .36], [.60, .585, .56], n01(a * .6 + b * .5 + f * .25, .9)); c = mix(c, c * .6, ck * .6); s['cliff'] = (c, a * 2.5 + b * 2 + f * .5 - ck * 3, .88 + 0 * a, 0 * a)
    a, f = fn(24, 60, 20, 1.7, 901), fn(24, 6, 6, 1., 902); yy = np.arange(24)[:, None]; c = mix([.55, .37, .13], [.95, .74, .36], n01(a * .6 + f * .4 + .3, .9)); s['gold'] = (c, a * .6 + np.sin(yy / 23 * np.pi) * 4, .36 + .05 * f, .85 + 0 * a)
    c, h, r, m = bone(24, 911); s['bone'] = (c, h, r, m)
    cc = np.zeros((32, N, 3)); hh = np.zeros((32, N)); ee = np.zeros((32, N, 3)); yy, xx = np.mgrid[0:32, 0:32].astype(float); dx, dy = xx - 15.5, yy - 15.5; arch = np.where(dy < -4, np.hypot(dx, (dy + 4)) - 10, np.abs(dx) - 10); fr = smooth(-1.2, 0, arch); lead = np.exp(-(np.minimum(np.abs(dx), np.abs(dy - 2)) / 1.0) ** 2)
    for i, nme in enumerate(MC):
        z = slice(i * 32, i * 32 + 32)
        if nme in ('warm', 'violet', 'teal', 'red'): gl = dict(warm=[1., .66, .26], violet=[.62, .22, 1.], teal=[.25, .95, .85], red=[1., .28, .12])[nme]; gw = (1 - fr) * (1 - lead * .75) * (1.05 - .02 * np.hypot(dx, dy)); cc[:, z] = mix(mix([.12, .10, .10], gl, gw), [.34, .32, .30] if nme == 'warm' else [.10, .09, .13], fr); ee[:, z] = np.asarray(gl) * gw[..., None]; hh[:, z] = fr * 3 + lead
        elif nme == 'gate': bd = np.abs((xx / 6.4) % 1 - .5) * 6.4; b_ = (np.minimum(abs(dy - 8), abs(dy + 6)) < 2); cc[:, z] = mix([.33, .235, .15], [.12, .085, .055], smooth(2, 3.2, bd)); cc[:, z][b_] = [.30, .30, .31]; hh[:, z] = b_ * 2 - smooth(2, 3.2, bd) * 2
        elif nme == 'void': cc[:, z] = .015
        elif nme == 'ember': em = n01(fnoise(32, 32, 14, beta=1.6, seed=921), 1.2); cc[:, z] = mix([.12, .05, .03], [1., .60, .18], em); ee[:, z] = np.array([1., .45, .1]) * (em ** 2)[..., None]
        else: q = np.clip(1 - (np.hypot(dx, dy) / 13) ** 2, 0, 1); cc[:, z] = mix([.25, .25, .27], [.70, .70, .72], q); hh[:, z] = np.sqrt(q) * 6
    sn = fn(32, 30, 12, 1.6, 931); cc[:, 280:] = np.clip(np.array([.90, .93, .97]) + .035 * sn[:, 280:, None], 0, 1)
    s['cells'] = (cc, hh, .7 + 0 * hh, 0 * hh)
    for k, (c, h, r, m) in s.items():
        y0, hh_ = MS[k]; z = slice(y0, y0 + hh_); ao = np.clip(1 - np.maximum(0, ndi.gaussian_filter(h, 3, mode=('nearest', 'wrap')) - h) * .13, .35, 1); B[z] = c * (.5 + .5 * ao[..., None]); R[z] = r; M_[z] = m; A[z] = ao; NM[z] = normal_from_height(h, .7, False) * .5 + .5
    y0 = MS['cells'][0]; E[y0:y0 + 32] = ee; save('map', B, Hh, R, M_, 1, A); cv2.imwrite(f'{OUT}/map_normal.png', (NM[..., ::-1] * 255 + .5).astype(np.uint8)); cv2.imwrite(f'{OUT}/map_emissive.png', (np.clip(E, 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8))


if __name__ == '__main__': atlas()
