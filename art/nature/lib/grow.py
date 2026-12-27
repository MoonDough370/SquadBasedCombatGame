"""Tree growth: space colonisation (or explicit whorls), pipe-model radii, tube meshing, leaf-card placement."""
import numpy as np
from scipy.spatial import cKDTree
def norm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

def blobs(r, n, bl, shell=.55):
    """points in a union of ellipsoids [(cx,cy,cz, rx,ry,rz)], biased to the outside"""
    bl = np.asarray(bl, float); vol = np.prod(bl[:, 3:], 1) ** .8; out = []
    for b, m in zip(bl, (n * vol / vol.sum()).astype(int) + 1):
        d = norm(r.normal(0, 1, (m, 3))); q = r.random(m) ** (1 / 3); q = np.where(r.random(m) < shell, .72 + .28 * r.random(m), q); p = d * q[:, None]; p[:, 1] = np.where(p[:, 1] < -.55, -p[:, 1] * .6, p[:, 1]); out.append(b[:3] + p * b[3:])
    return np.concatenate(out)

class Skel:
    def __init__(s, trunks):
        """trunks: list of polylines (first starts at ground); later ones may start anywhere on the tree (nearest node is their parent)"""
        s.p, s.par = [], []
        for t in trunks:
            t = np.asarray(t, float); par = -1 if not s.p else int(np.argmin(np.linalg.norm(np.array(s.p) - t[0], axis=1)))
            for k, q in enumerate(t):
                if k == 0 and par >= 0: continue
                s.p.append(q); s.par.append(par); par = len(s.p) - 1
    def colonize(s, A, step, di, dk, r, trop=(0, .1, 0), jitter=.12, inertia=.35, iters=220, ymin=0.):
        A = A.copy(); trop = np.asarray(trop, float)
        dirs = [np.array([0, 1., 0])] * len(s.p); p = list(s.p)
        for i in range(len(p)): dirs[i] = norm(p[i] - p[s.par[i]]) if s.par[i] >= 0 else np.array([0, 1., 0])
        kids = np.zeros(200000, int)
        for _ in range(iters):
            if len(A) == 0: break
            P = np.array(p); ok = np.where(P[:, 1] >= ymin)[0]; d, j = cKDTree(P[ok]).query(A); j = ok[j]; near = d < di
            if not near.any(): di *= 1.35; continue
            v = norm(A[near] - P[j[near]]); u, inv = np.unique(j[near], return_inverse=True); acc = np.zeros((len(u), 3)); np.add.at(acc, inv, v); grew = False
            for q, a in zip(u, acc):
                if kids[q] >= 3: continue
                g = norm(norm(a) + dirs[q] * inertia + trop + r.normal(0, jitter, 3)); n = P[q] + g * step
                kids[q] += 1; p.append(n); s.par.append(int(q)); dirs.append(g); grew = True
            d, _ = cKDTree(np.array(p)).query(A); A = A[d > dk]
            if not grew: break
        s.p = p
    def finish(s, base_r, tip_r, smooth=2):
        s.p = np.array(s.p); s.par = np.array(s.par); n = len(s.p); s.kids = [[] for _ in range(n)]
        for i, q in enumerate(s.par):
            if q >= 0: s.kids[q].append(i)
        for _ in range(smooth):
            m = s.p.copy()
            for i in range(n):
                if s.par[i] > 3 and s.kids[i]: m[i] = .5 * s.p[i] + .25 * s.p[s.par[i]] + .25 * np.mean(s.p[s.kids[i]], 0)
            s.p = m
        order = []; st = [0]
        while st: i = st.pop(); order.append(i); st += s.kids[i]
        s.order = order; lo, hi = 1.2, 5.
        for _ in range(26):
            e = (lo + hi) / 2; R = np.zeros(n)
            for i in reversed(order): R[i] = (sum(R[k] ** e for k in s.kids[i])) ** (1 / e) if s.kids[i] else tip_r
            if R[0] > base_r: lo = e
            else: hi = e
        # thin gradually along unbranched runs as well
        for i in reversed(order):
            if s.kids[i]: R[i] = max(R[i], max(R[k] for k in s.kids[i]) * 1.012)
        s.r = R * base_r / R[0]; s.r = np.maximum(s.r, tip_r * .5); s.plen = np.zeros(n); s.main = np.zeros(n, int) - 1
        for i in order:
            if s.kids[i]: s.main[i] = max(s.kids[i], key=lambda k: s.r[k])
        for i in order[1:]: q = s.par[i]; trunk = s.r[i] > .45 * base_r; s.plen[i] = 0 if trunk else s.plen[q] + np.linalg.norm(s.p[i] - s.p[q])
        s.dir = np.array([norm(s.p[i] - s.p[s.par[i]]) if s.par[i] >= 0 else np.array([0, 1., 0]) for i in range(n)])
    def chains(s):
        out = []; st = [(0, -1)]
        while st:
            i, q = st.pop(); c = [i]
            while s.main[c[-1]] >= 0:
                for k in s.kids[c[-1]]:
                    if k != s.main[c[-1]]: st.append((k, c[-1]))
                c.append(s.main[c[-1]])
            out.append(([q] if q >= 0 else []) + c)
        return out
    def sway(s, H):
        return np.clip(.28 * (np.clip(s.p[:, 1], 0, None) / H) ** 1.4 + .42 * (s.plen / max(1e-6, s.plen.max())) ** 1.1, 0, .75)

def rdp(P, R, tol):
    keep = np.zeros(len(P), bool); keep[[0, -1]] = True; st = [(0, len(P) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2: continue
        d = P[b] - P[a]; L = np.linalg.norm(d) + 1e-9; q = P[a + 1:b] - P[a]; t = np.clip(q @ d / L / L, 0, 1); e = np.linalg.norm(q - t[:, None] * d, axis=1) + .8 * np.abs(R[a + 1:b] - (R[a] + (R[b] - R[a]) * t)); k = int(np.argmax(e))
        if e[k] > tol: k += a + 1; keep[k] = True; st += [(a, k), (k, b)]
    return np.where(keep)[0]

def tubes(s, H, budget, side_fn, tol, tile=1.2, flare=None, twist=0., min_r=0., lump=.05, seed=0, ao=None):
    """returns prim dict. longest/thickest chains win the triangle budget. flare(theta, y)->radius multiplier for the trunk"""
    r = np.random.default_rng(seed); ch = s.chains(); w = s.sway(H); sc = []
    for c in ch: L = np.linalg.norm(np.diff(s.p[c], axis=0), axis=1).sum(); sc.append(L * s.r[c[min(1, len(c) - 1)]] ** 1.1)
    pos, nrm, uv, col, idx = [], [], [], [], []; n0 = 0; used = 0
    for rank, k in enumerate(np.argsort(sc)[::-1]):
        c = np.array(ch[k]); trunk = c[0] == 0
        if len(c) < 2: continue
        P = s.p[c].copy(); R = s.r[c].copy(); W = w[c].copy()
        if not trunk: R[0] = min(R[1] * 1.22, s.r[c[0]] * .9)
        if R[min(1, len(R) - 1)] < min_r: continue
        kp = rdp(P, R, tol * (.35 + R[1] * 1.6) if not trunk else tol * .8); P, R, W = P[kp], R[kp], W[kp]
        if trunk and flare is not None:      # add rings near the ground for the root flare
            g = np.array([-.5, 0., .12, .32, .7, 1.3]) * (R[0] / .45) ** .6; top = P[P[:, 1] > g[-1] * 1.25]; f = np.interp(g, P[:, 1], np.arange(len(P))); base = np.stack([np.interp(g, P[:, 1], P[:, a]) for a in range(3)], 1); base[:, 1] = g; rr = np.interp(g, P[:, 1], R); W = np.concatenate([np.zeros(len(g)), W[len(P) - len(top):]]); R = np.concatenate([rr, R[len(P) - len(top):]]); P = np.concatenate([base, top])
        S = side_fn(R[min(1, len(R) - 1)], trunk); m = len(P); t = 2 * S * (m - 1)
        if used + t > budget:
            if rank < 3: continue
            if used > budget * .97: break
            continue
        used += t; T = norm(np.gradient(P, axis=0)); a = norm(np.cross(T[0], [.31, .05, .95])); A = [a]
        for q in range(1, m): a = A[-1] - T[q] * (A[-1] @ T[q]); A.append(norm(a))
        A = np.array(A); B = np.cross(T, A); th = np.arange(S + 1) / S * 2 * np.pi; ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); rep = max(1, round(2 * np.pi * R[0] / tile)); vo = r.random(); tw = twist * ln
        for q in range(m):
            f = np.ones(S + 1)
            if trunk and flare is not None: f = flare(th + tw[q], P[q, 1])
            elif R[q] > .10: f = 1 + lump * np.sin(3 * th + ln[q] * 1.7 + rank) + lump * .7 * np.sin(2 * th - ln[q] * 1.1)
            n = A[q] * np.cos(th)[:, None] + B[q] * np.sin(th)[:, None]; pos.append(P[q] + n * (R[q] * f)[:, None])
            df = np.gradient(f, th) if S > 5 else 0 * f; tg = -A[q] * np.sin(th)[:, None] + B[q] * np.cos(th)[:, None]; nn = n * f[:, None] - tg * (df if S > 5 else np.zeros(S + 1))[:, None]
            if q in (0, m - 1): dr = (R[min(q + 1, m - 1)] - R[max(q - 1, 0)]) / max(1e-6, ln[min(q + 1, m - 1)] - ln[max(q - 1, 0)])
            else: dr = (R[q + 1] - R[q - 1]) / max(1e-6, ln[q + 1] - ln[q - 1])
            nn = norm(nn) - T[q] * np.clip(dr, -1, 1); nn[-1] = nn[0]; nrm.append(norm(nn))
            uv.append(np.stack([th / 2 / np.pi * rep, np.full(S + 1, vo - ln[q] / tile * min(1.6, max(1., rep * tile / (2 * np.pi * max(R[q], .02)) ) ** .5))], 1)); g = 1. if ao is None else ao(pos[-1]); col.append(np.stack([np.full(S + 1, W[q]), np.broadcast_to(g, (S + 1,)), np.full(S + 1, .5), np.ones(S + 1)], 1))
        I = np.arange(S); 
        for q in range(m - 1): a0 = n0 + q * (S + 1) + I; b0 = a0 + S + 1; idx.append(np.stack([a0, b0, a0 + 1, a0 + 1, b0, b0 + 1], 1).reshape(-1, 3))
        n0 += m * (S + 1)
    P = np.concatenate(pos); I = np.concatenate(idx); N = np.concatenate(nrm)
    f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]); 
    if ((f * N[I[:, 0]]).sum(1) > 0).mean() < .5: I = I[:, ::-1]
    return dict(pos=P, nrm=N, uv=np.concatenate(uv), col=(np.clip(np.concatenate(col), 0, 1) * 255 + .5).astype(np.uint8), idx=I)

def poisson(P, n, r):
    """greedy thinning of candidate sites to ~n well-spaced ones"""
    o = r.permutation(len(P)); lo, hi = .01, 6.; T = cKDTree(P); best = o[:n]
    for _ in range(14):
        d = (lo + hi) / 2; ok = np.ones(len(P), bool); keep = []
        for i in o:
            if ok[i]:
                keep.append(i); ok[T.query_ball_point(P[i], d)] = False
                if len(keep) > n * 1.6: break
        if len(keep) > n: lo = d
        else: hi = d; best = np.array(keep)
    return best

def cards(s, sites, size, H, r, crown, out=.6, up=.25, grow=.6, rnd=.5, face_up=.4, var=.22, nvar=2, puff=.65, taper=0., flat=False, droop=0.):
    """leaf cards at skeleton nodes. crown: list of blobs (for volumetric normals). returns prim dict (before AO)"""
    n = len(sites); C = np.asarray(crown, float); w = s.sway(H); O = s.p[sites]; d = ((O[:, None] - C[None, :, :3]) / C[None, :, 3:]); k = np.argmin((d ** 2).sum(-1), 1); cc = C[k, :3]; cr = C[k, 3:]; o = norm((O - cc) / cr); gc = np.average(C[:, :3], 0, np.prod(C[:, 3:], 1)); go = norm(O - gc)
    D = norm(s.dir[sites] * grow + o * out + np.array([0, up - droop, 0]) + r.normal(0, rnd, (n, 3))); F = norm(o * (1 - face_up) + np.array([0, face_up * 1.4, 0]) + r.normal(0, .45, (n, 3))); F = norm(F - D * (F * D).sum(1, keepdims=True)); X = np.cross(D, F); S = size * np.exp(r.normal(0, var, n)); S = np.clip(S, size * .6, size * 1.5)
    if taper: S *= 1 - taper * np.clip(O[:, 1] / H, 0, 1)
    fl = r.choice([-1, 1], n); v = r.integers(0, nvar, n); b = O - D * (S * .06)[:, None]; q = S[:, None] * .5; e = b + D * S[:, None]
    P = np.stack([b - X * q, b + X * q, e + X * q, e - X * q], 1); u0 = v / nvar; u1 = u0 + 1 / nvar; ul = np.where(fl > 0, u0, u1); ur = np.where(fl > 0, u1, u0); UV = np.stack([np.stack([ul, np.ones(n)], 1), np.stack([ur, np.ones(n)], 1), np.stack([ur, np.zeros(n)], 1), np.stack([ul, np.zeros(n)], 1)], 1)
    N = norm(puff * norm((P - cc[:, None]) / cr[:, None]) + (1 - puff) * norm(P - gc) + np.array([0, .22, 0]) + .18 * F[:, None]); wb = w[sites]; wt = np.clip(wb + .25, 0, 1); ph = r.random(n)
    col = np.zeros((n, 4, 4)); col[:, :2, 0] = wb[:, None]; col[:, 2:, 0] = wt[:, None]; col[..., 1] = 1; col[..., 2] = ph[:, None]; col[..., 3] = 1; I = (np.arange(n)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])[None]).reshape(-1, 3)
    return dict(pos=P.reshape(-1, 3), nrm=N.reshape(-1, 3), uv=UV.reshape(-1, 2), col=col.reshape(-1, 4), idx=I, size=S, cen=P.mean(1))

def occl(points, cen, size, k=.5, nd=20):
    """soft sky occlusion of points by leaf cards treated as fuzzy balls"""
    i = np.arange(nd) + .5; ph = np.arccos(1 - 1.25 * i / nd); th = np.pi * (1 + 5 ** .5) * i; D = np.stack([np.cos(th) * np.sin(ph), np.cos(ph), np.sin(th) * np.sin(ph)], 1); o = np.zeros(len(points)); R2 = (size * .42) ** 2
    for d in D:
        for a in range(0, len(points), 2000):
            v = cen[None] - points[a:a + 2000, None]; t = v @ d; p2 = (v ** 2).sum(-1) - t * t; o[a:a + 2000] += np.exp(-k * (np.exp(-p2 / R2) * (t > size * .3)).sum(1))
    return o / nd
