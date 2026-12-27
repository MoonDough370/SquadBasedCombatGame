"""Vocal-tract synthesiser: per-cycle glottal source (jitter, shimmer, subharmonics, false-fold
roughness, aspiration) -> time-varying all-pole tract with formants up to 20 kHz."""
from dsp import *

# F1..F4 (Hz) for an adult male tract; shouted variants have a raised F1 (open jaw)
V = {
    "a": (780, 1180, 2500, 3500), "A": (930, 1320, 2650, 3600), "ae": (720, 1680, 2450, 3500), "e": (540, 1800, 2520, 3500),
    "i": (320, 2220, 2950, 3600), "o": (560, 900, 2450, 3350), "O": (680, 1000, 2500, 3400), "u": (340, 860, 2250, 3300),
    "V": (650, 1220, 2450, 3400), "@": (500, 1480, 2500, 3500), "r": (500, 1280, 1680, 3300), "m": (260, 1050, 2200, 3200),
    "gr": (420, 1050, 2150, 3100), "U": (440, 1020, 2300, 3300),
}


@njit(cache=True, fastmath=True)
def _glot(f0, oq, ta, amp, asp, rough, jit, shim, sub, nz, rnd, os):
    """Derivative glottal flow. f0.. are per-output-sample arrays; runs os-times oversampled."""
    n = len(f0) * os; y = np.zeros(n); sr = 44100.0 * os; ph = 1.0; T = 100.0; A = 1.0; c = 0; ff = 0.0; ffp = 0.0; te = 0.5; k = 0
    lpn = 0.0
    for i in range(n):
        j = i // os
        if ph >= 1.0:
            ph -= 1.0; k = (k + 7) % (len(rnd) - 8); c += 1
            T = sr / f0[j] * max(.5, 1 + jit * rnd[k] + sub * (.10 if c % 2 else -.10))
            A = max(0.05, 1 + shim * rnd[k + 1]) * (1 - sub * (c % 2))
            # false folds: slow entrained oscillation with irregular depth
            ffp += 1.0 / 3.0 + .10 * rnd[k + 2]
            ff = .5 - .5 * np.cos(2 * np.pi * ffp)
            A *= 1 - rough[j] * ff * min(1.3, .75 + .35 * abs(rnd[k + 3]))
            te = min(.95, max(.2, oq[j] * (1 + min(.06, 1.5 * jit) * rnd[k + 4])))
        if ph < te:
            u = ph / te; v = 3 * (2 * u - 3 * u * u); op = u * u * (1 - u) * 6.75
        else:
            v = -3 * np.exp(-(ph - te) * T / (ta[j] * sr)); op = 0.0
        lpn += .5 * (nz[i] - lpn)
        y[i] = amp[j] * (A * v + asp[j] * lpn * (.35 + 1.5 * op))
        ph += 1.0 / T
    return y


@njit(cache=True, fastmath=True)
def _tract(x, F, B, step):
    """Cascade of unity-DC resonators, formants F[k, m], bandwidths B[k, m], linear interpolation between control frames."""
    n = len(x); y = x.copy(); M = F.shape[1]
    for m in range(M):
        y1 = 0.0; y2 = 0.0; a = b = c = 0.0
        for i in range(n):
            if i % 16 == 0:
                q = i / step; k = min(int(q), F.shape[0] - 2); u = q - k
                f = F[k, m] * (1 - u) + F[k + 1, m] * u; w = B[k, m] * (1 - u) + B[k + 1, m] * u
                if f > 19500: a = 1.0; b = 0.0; c = 0.0
                else:
                    r = np.exp(-np.pi * w / 44100); c = -r * r; b = 2 * r * np.cos(2 * np.pi * f / 44100); a = 1 - b - c
            v = a * y[i] + b * y1 + c * y2; y2 = y1; y1 = v; y[i] = v
    return y


def tract(x, path, scale=1.0, bw=1.0, openness=1.0, rng=None, wob=.0):
    """path: [(t, vowel or 4-tuple)], scale <1 = longer tract (bigger creature)."""
    n = len(x); step = 128; K = n // step + 2; t = np.arange(K) * step / SR; tp = [p[0] for p in path]
    P = np.array([V[p[1]] if isinstance(p[1], str) else p[1] for p in path], float); L = [np.interp(t, tp, P[:, i]) for i in range(4)]
    L[0] = L[0] * openness; base = 4400
    F = L + [np.full(K, base + 1050.0 * i) for i in range(int((20000 / scale - base) / 1050))]
    F = np.array(F).T * scale
    if rng is not None and wob: F[:, :4] *= 1 + wob * np.stack([slow(K, 6 * step, rng) for _ in range(4)], 1)
    B = np.maximum(70, 45 + F * .045 + (F / 5200.0) ** 2 * 60) * bw; B[:, 0] = np.maximum(B[:, 0], 85 * bw)
    return _tract(np.asarray(x, float), F, B, float(step))


def voice(dur, f0, path, amp, rng, scale=1.0, oq=.5, ta=.12, asp=.05, jit=.01, shim=.06, sub=0.0, rough=0.0,
          drift=.018, trem=0.0, trem_rate=6.0, bw=1.0, bursts=(), drive=1.4, hpf=90, openness=1.0, presence=3.0, effort=0.0):
    """Curves are floats or [(t, value)]. ta in ms (small = pressed, bright). bursts: [(t, dur, f_lo, f_hi, gain)]."""
    n = N(dur); c = lambda v, k="lin": np.full(n, float(v)) if np.isscalar(v) else env(v, n, k)
    f = c(f0, "cos") * np.exp(drift * slow(n, 4, rng) + .5 * drift * slow(n, 14, rng))
    am = c(amp, "cos")
    if trem:
        ph = 2 * np.pi * np.cumsum(trem_rate * (1 + .12 * slow(n, 3, rng))) / SR
        f = f * (1 + trem * .35 * np.sin(ph)); am = am * (1 - trem * (.5 + .5 * np.sin(ph + .6)))
    os = 2
    g = _glot(f, c(oq), c(ta) / 3200, am, c(asp), c(rough), jit, shim, sub, rng.normal(size=n * os), rng.normal(size=4096), os)
    g = ss.decimate(np.concatenate([g, np.zeros(64)]), os, ftype="fir")[:n]
    y = tract(g, path, scale, bw, openness, rng, .015)
    y /= np.sqrt((y ** 2).mean()) + 1e-9
    for (t, d, a, b, gn) in bursts:
        m = N(d); s = bp(rng.normal(size=m), a, b, 2); s *= np.sin(np.pi * np.linspace(0, 1, m)) ** .7 / (s.std() + 1e-9); y = np.pad(y, (0, max(0, N(t) + m - len(y)))); add(y, s, t, gn)
    y = hp(y, hpf); y = shelf(peak(y, 3000 * scale ** .5, presence, .7), 1500, 6)
    if effort: y = shelf(shelf(y, 750, -7 * effort, False), 1400, 3.5 * effort)   # shouted voices lose H1 and gain 1-5 kHz
    return sat(y / (np.abs(y).max() + 1e-9), drive)


def breath(dur, path, amp, rng, scale=1.0, bw=1.6, color=((100, 0), (1000, 0), (8000, -14), (20000, -30)), openness=1.):
    """Whispered (noise-excited) tract."""
    n = N(dur); x = shaped_noise(n, color, rng); a = env(amp, n, "cos")
    d = np.diff(tract(x * a, path, scale, bw, openness, rng, .03), prepend=0); return d / (np.abs(d).max() + 1e-9)


# ---------------------------------------------------------------- races
def _env_shout(d, r, att=.05, sus=.6):
    return [(0, 0), (att, 1), (d * sus, r.uniform(.75, .95)), (d * .85, .35), (d, 0)]


def human(kind, r, female=False, elf=False, dwarf=False):
    """Returns a dry utterance."""
    s = 1.17 if female else (1.05 if elf else (.93 if dwarf else r.uniform(.96, 1.04)))
    fb = r.uniform(300, 350) if female else r.uniform(205, 250) if not dwarf else r.uniform(165, 205)
    if elf and not female: fb *= 1.12
    gr = dict(jit=.014, shim=.11, rough=.28, asp=.15, effort=1.0, openness=1.12) if not elf else dict(jit=.008, shim=.07, rough=.12, asp=.12, effort=1.1, openness=1.15)
    if dwarf: gr = dict(jit=.02, shim=.14, rough=.42, asp=.16, sub=.12, effort=.8, openness=1.08)
    if kind == "shout":
        w = r.integers(0, 5); d = r.uniform(.42, .72); pk = fb * r.uniform(1.25, 1.55)
        path, bu, f = [
            ([(0, "V"), (.08, "A"), (d * .8, "A"), (d, "V")], [(0, .07, 700, 3500, .12)], [(0, fb), (.09, pk), (d * .55, pk * .96), (d, fb * .8)]),       # "HAA!"
            ([(0, "i"), (.10, "e"), (.17, "A"), (d, "V")], [], [(0, fb * .95), (.13, pk), (d * .6, pk * .9), (d, fb * .75)]),                             # "YAH!"
            ([(0, "u"), (.08, "O"), (d * .6, "A"), (d, "V")], [(0, .06, 400, 1800, .10)], [(0, fb), (.10, pk * .95), (d, fb * .7)]),                                      # "HOH!"
            ([(0, "ae"), (.10, "e"), (d * .8, "e"), (d, "i")], [(0, .08, 900, 4500, .12)], [(0, fb * 1.1), (.08, pk * 1.05), (d * .6, pk), (d, fb)]),     # "HEY!"
            ([(0, "r"), (.10, "A"), (d * .7, "ae"), (d, "@")], [], [(0, fb * .8), (.14, pk), (d * .5, pk * 1.05), (d, fb * .7)]),                          # "RAAH!"
        ][w]
        return voice(d, f, path, _env_shout(d, r), r, s, oq=[(0, .55), (.06, .38), (d, .55)], ta=[(0, .3), (.07, .07), (d * .7, .09), (d, .35)], bursts=bu, drive=1.8, presence=5, **gr)
    if kind == "pain":
        d = r.uniform(.28, .6); pk = fb * r.uniform(1.15, 1.75); w = r.integers(0, 3)
        path = [[(0, "@"), (.05, "V"), (d, "U")], [(0, "A"), (d * .5, "ae"), (d, "@")], [(0, "u"), (.06, "V"), (d * .6, "m"), (d, "m")]][w]
        g = dict(gr); g["rough"] = g["rough"] + .15; g["asp"] = .22
        y = voice(d, [(0, pk * 1.05), (.05, pk), (d * .4, pk * .82), (d, fb * .62)], path, [(0, 0), (.018, 1), (d * .35, .7), (d * .75, .28), (d, 0)], r, s,
                  oq=[(0, .38), (d, .6)], ta=[(0, .06), (d * .5, .11), (d, .35)], drive=1.6, **g)
        if r.random() < .5:   # gasp after the hit
            b = breath(.3, [(0, "@"), (.3, "V")], [(0, 0), (.12, 1), (.3, 0)], r, s); y = np.pad(y, (0, N(.27))); add(y, b, d + .02, .10)
        return y
    if kind == "death":
        d = r.uniform(.95, 1.45); pk = fb * r.uniform(1.35, 1.8); g = dict(gr); g["rough"] = [(0, g["rough"]), (d * .5, .35), (d, .85)]; g["asp"] = [(0, .08), (d * .5, .2), (d, .7)]
        g["jit"] = .022; v0, v1, v2 = [("A", "V", "@"), ("ae", "A", "U"), ("V", "O", "u")][r.integers(0, 3)]
        y = voice(d, [(0, pk * .9), (.1, pk), (d * .3, pk * .93), (d * .6, fb * .9), (d, fb * .42)], [(0, v0), (d * .45, v1), (d, v2)],
                  [(0, 0), (.03, 1), (d * .35, .9), (d * .6, .5), (d * .85, .22), (d, 0)], r, s, oq=[(0, .42), (d * .5, .55), (d, .8)], ta=[(0, .07), (d * .5, .2), (d, .8)], drive=1.7, trem=.12, trem_rate=8, **g)
        b = breath(.5, [(0, "V"), (.5, "@")], [(0, 0), (.08, 1), (.5, 0)], r, s); y = np.pad(y, (0, N(.42))); return add(y, b, d - .1, .09)
    if kind == "charge":
        w = r.integers(0, 3); pk = fb * r.uniform(1.4, 1.65); d = r.uniform(1.35, 1.75)
        if w == 0:    # "CHAAARGE!"
            path = [(0, "i"), (.07, "A"), (d * .55, "A"), (d * .8, "r"), (d, "i")]; bu = [(0, .11, 2300, 6500, .38), (d - .02, .10, 1900, 5500, .14)]
        elif w == 1:  # "AATTAAAACK!" -> open, stop, open
            path = [(0, "V"), (.18, "ae"), (.3, "ae"), (d * .8, "A"), (d, "V")]; bu = [(.225, .05, 2500, 8000, .35), (d + .02, .05, 1400, 5000, .22)]
        else:         # "YAAAAAH!"
            path = [(0, "i"), (.12, "ae"), (.25, "A"), (d * .8, "A"), (d, "O")]; bu = []
        am = _env_shout(d, r, .10 if w else .13, .75)
        if w == 1: am = [(0, 0), (.04, .8), (.16, .75), (.20, 0), (.25, 0), (.31, 1), (d * .75, .85), (d - .04, .5), (d, 0)]
        return voice(d, [(0, fb), (.2, pk * .95), (d * .5, pk), (d * .8, pk * .92), (d, fb * .9)], path, am, r, s, oq=.42, ta=[(0, .2), (.15, .06), (d * .8, .08), (d, .3)], bursts=bu, drive=2.0, presence=5, trem=.06, **gr)


def ork(kind, r, scale=.80, base=None):
    b = base or r.uniform(92, 122); g = dict(jit=.035, shim=.22, sub=.32, asp=.28, drive=2.8, presence=4, hpf=60, effort=.4)
    def grow(y): # chest layer: same gesture an octave-ish lower, dirtied
        return y
    if kind == "shout":
        d = r.uniform(.5, .85); pk = b * r.uniform(1.5, 1.95); w = r.integers(0, 4)
        path = [[(0, "gr"), (.12, "A"), (d * .7, "O"), (d, "U")], [(0, "u"), (.1, "a"), (d * .6, "a"), (d, "gr")], [(0, "r"), (.14, "ae"), (d, "@")], [(0, "O"), (.2, "A"), (d, "u")]][w]
        y = voice(d, [(0, b), (.12, pk), (d * .55, pk * .92), (d, b * .8)], path, _env_shout(d, r, .06, .62), r, scale, oq=.45, ta=[(0, .4), (.1, .10), (d * .7, .12), (d, .5)], rough=[(0, .8), (.15, .5), (d * .6, .6), (d, .9)], bursts=[(0, .06, 500, 2500, .15)], **g)
    elif kind == "pain":
        d = r.uniform(.35, .65); pk = b * r.uniform(1.4, 1.9)
        y = voice(d, [(0, pk), (d * .3, pk * .85), (d, b * .65)], [(0, "V"), (.08, "a"), (d, "gr")], [(0, 0), (.02, 1), (d * .4, .7), (d * .75, .3), (d, 0)], r, scale, oq=.5, ta=[(0, .1), (d, .6)], rough=[(0, .45), (d, .95)], **g)
    elif kind == "death":
        d = r.uniform(1.2, 1.7); pk = b * r.uniform(1.6, 2.0)
        y = voice(d, [(0, pk * .9), (.12, pk), (d * .35, pk * .8), (d * .7, b * .75), (d, b * .4)], [(0, "a"), (d * .4, "O"), (d * .75, "gr"), (d, "u")], [(0, 0), (.04, 1), (d * .4, .85), (d * .7, .5), (d * .9, .25), (d, 0)], r, scale,
                  oq=[(0, .45), (d, .75)], ta=[(0, .1), (d * .6, .3), (d, .9)], rough=[(0, .5), (d * .5, .7), (d, 1.0)], **g)
    else:
        d = r.uniform(1.5, 1.9); pk = b * r.uniform(1.7, 2.1)
        path = [(0, "u"), (.18, "gr"), (.36, "A"), (d * .75, "A"), (d, "O")]
        y = voice(d, [(0, b * .9), (.3, pk * .8), (.5, pk), (d * .75, pk * .95), (d, b * .8)], path, [(0, 0), (.08, .55), (.25, .5), (.4, 1), (d * .75, .95), (d * .9, .4), (d, 0)], r, scale, oq=.43, ta=[(0, .4), (.35, .09), (d * .8, .12), (d, .5)], rough=[(0, .9), (.4, .55), (d * .7, .65), (d, .95)], trem=.10, trem_rate=9, **g)
    return y


def beast(kind, r):
    """Beastmen: goat/bull hybrid. Bleating tremolo over a rough low bellow."""
    b = r.uniform(140, 185); g = dict(jit=.03, shim=.2, sub=.22, asp=.2, drive=2.3, presence=4, hpf=70, effort=.7); s = .86
    if kind == "shout":
        d = r.uniform(.6, 1.0); pk = b * r.uniform(1.5, 2.0)
        return voice(d, [(0, b), (.1, pk), (d * .6, pk * .9), (d, b * .8)], [(0, "m"), (.09, "ae"), (d * .7, "e"), (d, "@")], _env_shout(d, r, .07, .7), r, s, oq=.42, ta=[(0, .3), (.1, .08), (d, .4)], rough=.4, trem=r.uniform(.45, .65), trem_rate=r.uniform(10, 14), **g)
    if kind == "pain":
        d = r.uniform(.35, .55); pk = b * r.uniform(1.8, 2.3)
        return voice(d, [(0, pk), (d * .4, pk * .85), (d, b)], [(0, "e"), (d * .5, "ae"), (d, "m")], [(0, 0), (.02, 1), (d * .5, .7), (d, 0)], r, s, oq=.42, ta=[(0, .08), (d, .4)], rough=.45, trem=.5, trem_rate=15, **g)
    d = r.uniform(1.2, 1.6); pk = b * r.uniform(1.7, 2.1)
    return voice(d, [(0, pk * .9), (.1, pk), (d * .4, pk * .8), (d, b * .5)], [(0, "e"), (d * .3, "ae"), (d * .7, "O"), (d, "gr")], [(0, 0), (.03, 1), (d * .4, .8), (d * .75, .4), (d, 0)], r, s, oq=[(0, .42), (d, .7)], ta=[(0, .09), (d, .7)], rough=[(0, .35), (d, .9)],
                 trem=.5, trem_rate=[(0, 14)][0][1] * .8, **g)


def undead(kind, r):
    if kind == "rattle":   # vocal-fry clicks through a dry throat + bone chatter
        d = r.uniform(.7, 1.1); n = N(d)
        y = voice(d, [(0, 34), (d * .5, r.uniform(20, 28)), (d, 15)], [(0, "U"), (d * .5, "V"), (d, "@")], [(0, 0), (.08, 1), (d * .7, .8), (d, 0)], r, .95, oq=.25, ta=.12, asp=.10, jit=.22, shim=.5, rough=.3, drive=1.6, hpf=150, presence=5, bw=.8)
        b = breath(d, [(0, "@"), (d * .5, "V"), (d, "u")], [(0, 0), (.15, 1), (d, 0)], r, .92); return .8 * y + .4 * b
    if kind == "moan":
        d = r.uniform(1.4, 2.0); f = r.uniform(95, 135)
        y = voice(d, [(0, f * .85), (d * .3, f * 1.2), (d * .6, f * 1.08), (d, f * .7)], [(0, "u"), (d * .35, "O"), (d * .7, "U"), (d, "u")], [(0, 0), (d * .25, .9), (d * .55, 1), (d, 0)], r, .93, oq=.72, ta=.45, asp=.55, jit=.02, shim=.12, sub=.15, rough=[(0, .2), (d * .6, .4), (d, .9)], drive=1.2, drift=.035, trem=.12, trem_rate=5, hpf=80)
        b = breath(d, [(0, "u"), (d * .4, "O"), (d, "u")], [(0, 0), (d * .3, 1), (d, 0)], r, .9); return y + .32 * b
    d = r.uniform(1.1, 1.5); f = r.uniform(210, 270)
    y = voice(d, [(0, f), (.12, f * 1.35), (d * .5, f * .9), (d, 40)], [(0, "V"), (d * .3, "ae"), (d, "u")], [(0, 0), (.05, 1), (d * .5, .6), (d, 0)], r, .97, oq=.6, ta=.25, asp=[(0, .5), (d, 1.4)], jit=.04, shim=.25, rough=[(0, .3), (d * .6, .8), (d, 1)], drive=1.5)
    y = np.pad(y, (0, N(.4))); n = len(y)
    c = sum_bones(n, r, [(d * .55 + i * r.uniform(.05, .11)) for i in range(7)]); return y + .6 * c


def sum_bones(n, r, times):
    y = np.zeros(n)
    for t in times: add(y, bone_hit(r, r.uniform(.6, 1.2)), min(t, n / SR - .02), r.uniform(.3, 1))
    return y


def bone_hit(r, size=1.0):
    """Dry hollow tubular tock."""
    n = N(.11); f = np.array([1, 2.3, 2.9, 4.4, 6.1, 8.3]) * r.uniform(620, 1000) / size * (1 + .06 * r.normal(size=6))
    y = resonate(contact(r, .0004), f, r.uniform(.018, .055, 6), np.array([1, .8, .7, .5, .4, .3]) * r.uniform(.5, 1.2, 6), n); return y / np.abs(y).max()
