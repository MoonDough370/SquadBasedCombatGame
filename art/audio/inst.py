"""Instrument models for the score (also used by horns and a few stingers). Notes return stereo arrays."""
from voice import *
from voice import _glot


def mtof(m): return 440.0 * 2 ** ((m - 69) / 12)


def pan(x, p):
    """constant-power pan, p in -1..1"""
    a = (p + 1) * np.pi / 4; return np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.2


def adsr(n, a, rel, d=0.0, s=1.0, curve=1.0):
    """n covers sustain+release"""
    t = tt(n); L = n / SR; e = np.minimum(1, t / max(a, 1e-4)); e = e * e * (3 - 2 * e)
    if d: e = e * (s + (1 - s) * np.exp(-np.maximum(0, t - a) / d))
    k = np.clip((L - t) / rel, 0, 1); return e * k * k * (3 - 2 * k)


# ---------------------------------------------------------------- bowed strings
def body(x, kind):
    """Static body response: broad wood resonances, bridge hill, roll-off."""
    P = {"vln": [(290, 4, 2.5), (480, 4, 3), (900, -3, 1.2), (2600, 5, 1.0)], "vla": [(220, 4, 2.5), (380, 4, 3), (750, -3, 1.2), (2100, 4, 1)], "vc": [(110, 3, 2.5), (190, 4, 3), (420, 3, 2.5), (900, -3, 1.3), (1900, 4, 1.1)], "cb": [(65, 4, 2), (120, 4, 2.5), (300, 2, 2), (1200, 2, 1)]}[kind]
    for f, g, q in P: x = peak(x, f, g, q)
    return lp(x, {"vln": 8500, "vla": 7000, "vc": 5800, "cb": 3600}[kind], 1)


def strings_note(m, dur, vel, r, players=7, attack=.12, rel=.28, spread=.5, trem=False, short=False):
    """Section note: detuned saw players with individual vibrato, bow noise, loudness dependent brightness."""
    if short: dur, attack, rel = min(dur, .16), .012, .13
    n = N(dur + rel); y = np.zeros((n, 2)); t = tt(n); f0 = mtof(m)
    for p in range(players):
        dt = r.normal() * 7; vr = r.uniform(4.9, 6.1); vd = 0 if short else r.uniform(8, 17)
        c = dt + vd * np.clip((t - .15) / .35, 0, 1) * np.sin(2 * np.pi * vr * t + r.uniform(0, 6.3)) + 3.5 * slow(n, 2.5, r)
        e = adsr(n, attack * r.uniform(.8, 1.3), rel, .11 if short else .5, .25 if short else .86)
        if trem: e = e * (.35 + .65 * np.abs(np.sin(np.pi * (r.uniform(6.2, 7.4) * t + r.random()))))
        s = saw(f0 * 2 ** (c / 1200), r) * e
        y += pan(s, spread * r.uniform(-1, 1))
    e = adsr(n, attack, rel, .10 if short else .5, .3 if short else .85); cut = np.clip(900 + f0 * 1.5 + 5200 * vel ** 1.6 * e, 300, 14000)
    bn = shaped_noise(n, [(200, -12), (1200, 0), (4000, -2), (12000, -14)], r) * e * (.10 if not short else .3) * (1 + 1.5 * np.exp(-t / .03))
    y = np.stack([svf(y[:, k] / players ** .75 + .35 * bn, cut, .6) for k in (0, 1)], 1)
    return y * vel ** 1.3 * .55


def glide_line(notes, n, porta=.05, tail=.0):
    """Continuous f0/time curves for a monophonic line. notes: [(midi, start s, dur s, vel)]"""
    f = np.full(n, notes[0][0], float); ons = []
    for j, (m, s, d, v) in enumerate(notes):
        i = N(s); f[i:] = m
        if j and s - (notes[j - 1][1] + notes[j - 1][2]) < .06:
            k = N(porta); i0 = max(0, i - k // 2); q = min(n, i0 + k); u = .5 - .5 * np.cos(np.pi * np.arange(q - i0) / k); f[i0:q] = notes[j - 1][0] + (m - notes[j - 1][0]) * u
        ons.append(i)
    return f, ons


def solo_string(notes, total, r, kind="vc", p=0.0, vib=22, players=1, noise=.05, porta=.055):
    """Legato solo line (cello / fiddle): one continuous bowed oscillator, bow changes, delayed vibrato, messa di voce."""
    n = N(total); out = np.zeros((n, 2)); t = tt(n)
    for pl in range(players):
        f, ons = glide_line(notes, n, porta); a = np.zeros(n); vd = np.zeros(n); br = np.zeros(n)
        for j, (m, s, d, v) in enumerate(notes):
            i = N(s); e = min(n, N(s + d)); k = e - i; u = np.arange(k) / SR
            tied = j + 1 < len(notes) and notes[j + 1][1] - (s + d) < .06; att = .075 if d > .3 else .04
            q = np.minimum(1, u / att); q = q * q * (3 - 2 * q); lv = .8 + .2 * np.sin(np.pi * np.clip(u / d, 0, 1)) if d > .5 else np.ones(k)
            prev = a[i - 1] if i else 0; w = v * lv; seg = prev * .55 * (1 - q) + w * q
            if not tied: z = np.clip((d - u) / min(.22, d * .5), 0, 1); seg = seg * z * z * (3 - 2 * z)
            a[i:e] = seg; vd[i:e] = np.clip((u - .18) / .4, 0, 1) * min(1, d / .7); br[i:e] = np.exp(-u / .025)
        vd = lp(vd, 8, 1); vr = 5.4 * (1 + .06 * slow(n, 1.5, r)); vph = 2 * np.pi * np.cumsum(vr) / SR
        c = vib * vd * np.sin(vph) + 2.5 * slow(n, 5, r) + 1.2 * slow(n, 25, r) + (r.normal() * 5 if players > 1 else 0)
        s = saw(mtof(f) * 2 ** (c / 1200), r); a2 = a * (1 + .09 * vd * np.sin(vph + .9)) * (1 + .03 * slow(n, 9, r))
        bn = shaped_noise(n, [(300, -10), (1500, 0), (5000, -1), (12000, -12)], r) * noise * (1 + 2.5 * br)
        x = svf(s + bn, np.clip(700 + mtof(f) * 2 + 6500 * a2 ** 1.5, 300, 13000), .6) * a2
        # sparse narrow body modes make the timbre shimmer as vibrato sweeps partials across them
        fm = np.exp(r.uniform(np.log(180 if kind == "vc" else 300), np.log(4500), 26)); g = r.normal(size=26) * (fm / 600) ** -.2; b = resonate(x, fm, np.full(26, .035), g * .012, n)
        x = body(x + b, kind); out += pan(x, p + (r.uniform(-.2, .2) if players > 1 else 0)) / players ** .7
    return out * .8


# ---------------------------------------------------------------- brass
BK = {"horn": (1.0, 420, .55, 3.0), "trombone": (1.5, 560, .8, 4.0), "trumpet": (2.0, 1150, .9, 4.5), "tuba": (.8, 300, .5, 2.6), "bone": (1.5, 480, 1.0, 5.0), "carnyx": (1.7, 900, 1.0, 6.0)}


def _brass_osc(f, a, r, kind, growl=0.0):
    """Lip source -> level-dependent brightness (lagging the amplitude) -> bore formant + bell."""
    n = len(f); br, form, bz, q = BK[kind]; s = saw(f, r); s = s + .4 * np.sign(s) * np.abs(s) ** 3
    if growl: gp = 2 * np.pi * np.cumsum(f / 3.0 * (1 + .02 * slow(n, 6, r))) / SR; s = s * (1 - growl * (.5 + .5 * np.sin(gp))) * (1 + .3 * growl * slow(n, 45, r))
    al = lp(a, 14, 1); cut = np.clip(f * (1.2 + 13 * br * al ** 2) + 350 + 900 * br * al ** 2, 100, 16000); x = svf(svf(s, cut, .8), cut * 1.6, .6)
    air = shaped_noise(n, [(300, -10), (1500, 0), (6000, -6)], r) * .018 * (1 + 1.5 * bz); x = (x + air * al) * a
    x = peak(peak(x, form, 5, .9), form * 2.6, 4 * bz, 1.0); return hp(x, 62)


def brass_note(m, dur, vel, r, kind="horn", players=3, attack=.05, rel=.16, spread=.35, swell=0.0, stab=False):
    n = N(dur + rel); y = np.zeros((n, 2)); t = tt(n)
    for p in range(players):
        a = adsr(n, attack * r.uniform(.8, 1.3), rel, .18 if stab else .35, .55 if stab else .82)
        if swell: a = a * ((1 - swell) + swell * np.clip(t / max(dur, .1), 0, 1) ** 1.5)
        c = r.normal() * 5 - 45 * np.exp(-t / .028) * r.uniform(.4, 1) + 4 * slow(n, 4, r) + 7 * np.clip((t - .4) / .5, 0, 1) * np.sin(2 * np.pi * r.uniform(4.6, 5.4) * t + r.uniform(0, 6))
        x = _brass_osc(mtof(m) * 2 ** (c / 1200), a * vel, r, kind); y += pan(x, spread * r.uniform(-1, 1))
    return y / players ** .75 * .62


def brass_line(notes, r, kind="horn", players=3, spread=.25):
    """Slurred natural-horn call. notes: [(midi, start, dur)]"""
    end = max(s + d for _, s, d in notes); n = N(end + .5); y = np.zeros((n, 2)); t = tt(n); ex = kind in ("bone", "carnyx")
    for p in range(players):
        f, ons = glide_line([(m, s, d, 1) for m, s, d in notes], n, .11 if ex else .05); a = np.zeros(n); dl = r.uniform(0, .035)
        for (m, s, d) in notes:
            i = N(s + dl); k = min(n - i, N(d + .12)); u = np.arange(k) / SR; last = s + d >= end - .01
            e = np.minimum(1, u / .07) * (.82 + .18 * np.clip(u / d, 0, 1)) * np.clip((d + .12 - u) / (.38 if last else .14), 0, 1); a[i:i + k] = np.maximum(a[i:i + k], e)
        c = r.normal() * 4 + (14 if ex else 5) * slow(n, 3, r) + (9 if ex else 5) * np.sin(2 * np.pi * r.uniform(4.3, 5.2) * t) * np.clip(t - .8, 0, 1) - 130 * np.exp(-t / .05) * (1.6 if ex else 1)
        fall = np.clip((t - (end - .18)) / .3, 0, 1); c = c - fall * (260 if ex else 60)
        x = _brass_osc(mtof(f) * 2 ** (c / 1200), a * r.uniform(.92, 1), r, kind, .45 if kind == "bone" else (.3 if kind == "carnyx" else 0)); y += pan(x, spread * r.uniform(-1, 1))
    if ex: y = sat(y / np.abs(y).max(), 2.0)
    return y / np.abs(y).max()


# ---------------------------------------------------------------- choir, winds, plucked
def choir_note(m, dur, vel, r, vowel="a", players=6, attack=.25, rel=.45, spread=.7, male=None):
    male = m < 58 if male is None else male; n = N(dur + rel); y = np.zeros((n, 2)); t = tt(n); T = n / SR; a = adsr(n, attack, rel, .8, .85)
    for p in range(players):
        c = r.normal() * 9 + 5 * slow(n, 2, r) + r.uniform(14, 26) * np.clip((t - .2) / .5, 0, 1) * np.sin(2 * np.pi * r.uniform(4.9, 5.9) * t + r.uniform(0, 6)) - 40 * np.exp(-t / .05)
        f = mtof(m) * 2 ** (c / 1200); g = _glot(f, np.full(n, .58), np.full(n, .00022 - .00013 * vel), a * (1 + .06 * slow(n, 5, r)), np.full(n, .035), np.zeros(n), .002, .02, 0.0, r.normal(size=n), r.normal(size=4096), 1)
        x = tract(g, [(0, "u" if vowel != "u" else "u"), (min(.16, T * .3), vowel), (T, vowel)], (1.0 if male else 1.17) * r.uniform(.96, 1.04), 1.0); y += pan(x, spread * r.uniform(-1, 1))
    return shelf(hp(y, 90), 1600, 5) / players ** .7 * vel * .42


def pluck(m, dur, vel, r, kind="lute", p=0.0):
    n = N(min(dur, 3.2)); f = mtof(m); k = dict(lute=(2.0, .42, .17, 4200, 2), harp=(3.2, .30, .35, 3000, 1), citole=(1.3, .30, .11, 6500, 2), bass=(2.4, .6, .25, 1500, 1))[kind]
    x = sum(ks(f * (1 + .0011 * j * r.uniform(.5, 1.5)), n, r, k[0] * (220 / f) ** .35, k[1], k[2], k[3] * (.55 + .6 * vel)) for j in range(k[4])) / k[4]
    tn = tt(n); x = x + .06 * shaped_noise(n, [(300, 0), (2500, 0), (8000, -10)], r) * np.exp(-tn / .006)
    for ff, g, q in ((115, 4, 2.5), (230, 4, 3), (430, 3, 3), (2400, 3, 1)): x = peak(x, ff, g, q)
    return pan(fade(hp(x, 60), .0003, .15) * vel * .9, p)


def flute_line(notes, total, r, p=0.0, vib=16, breathy=.16):
    """Wooden whistle / low flute, with chiffs and cuts on repeated notes."""
    n = N(total); t = tt(n); f, ons = glide_line(notes, n, .022); a = np.zeros(n); vd = np.zeros(n); ch = np.zeros(n)
    for j, (m, s, d, v) in enumerate(notes):
        i = N(s); e = min(n, N(s + d)); u = np.arange(e - i) / SR; q = np.clip(u / .035, 0, 1); q = q * q * (3 - 2 * q); prev = a[i - 1] if i else 0; z = np.clip((d - u) / .07, 0, 1) if not (j + 1 < len(notes) and notes[j + 1][1] - s - d < .05) else 1
        a[i:e] = (prev * .5 * (1 - q) + v * q * (.9 + .1 * np.sin(np.pi * np.clip(u / d, 0, 1)))) * z; vd[i:e] = np.clip((u - .22) / .35, 0, 1); ch[i:e] = np.exp(-u / .018)
        if d > .45 and r.random() < .55: g = N(.045); f[i:i + g] += 2   # grace cut
    f = lp(np.pad(f, (0, 0)) - f[0], 60, 1) + f[0]; vp = 2 * np.pi * np.cumsum(5.1 * (1 + .05 * slow(n, 1.5, r))) / SR; F = mtof(f) * 2 ** ((vib * vd * np.sin(vp) + 4 * slow(n, 4, r)) / 1200); ph = 2 * np.pi * np.cumsum(F) / SR; a = a * (1 + .10 * vd * np.sin(vp + .5))
    x = np.sin(ph) * a + .32 * a ** 1.5 * np.sin(2 * ph + .4) + .20 * a ** 1.8 * np.sin(3 * ph + 1) + .05 * a ** 2 * np.sin(4 * ph) + .03 * a ** 2 * np.sin(5 * ph)
    nb = shaped_noise(n, [(300, -10), (2000, 0), (7000, -4), (15000, -18)], r); x = x + breathy * a * (svf(nb, F * 2, 3, "bp") * 1.2 + .22 * nb) * (1 + 2.2 * ch); return pan(hp(x, 180) * .55, p)


def throat(m, dur, vel, r, sweep=None, players=3):
    """Khoomei-like drone: pressed fry an octave below, with a narrow overtone formant gliding across harmonics."""
    n = N(dur + .5); y = np.zeros((n, 2)); T = n / SR; f = mtof(m); a = adsr(n, .35, .6)
    for p in range(players):
        ff = f * 2 ** ((r.normal() * 6 + 7 * slow(n, 2, r)) / 1200); g = _glot(ff, np.full(n, .32), np.full(n, .00005), a, np.full(n, .05), np.full(n, .30), .012, .08, .38, r.normal(size=n), r.normal(size=4096), 1)
        hs = np.array(sweep or [6, 8, 9, 8, 6, 5]) * f; k = len(hs); path = [(T * i / (k - 1), (380 + 60 * (i % 2), h, 2500, 3300)) for i, h in enumerate(hs)]; y += pan(tract(g, path, .92, .75), .5 * r.uniform(-1, 1))
    return sat(hp(y, 45) / (np.abs(y).max() + 1e-9), 1.6) * vel * .55


# ---------------------------------------------------------------- percussion
_MEM = np.array([1, 1.594, 2.136, 2.296, 2.653, 2.918, 3.156, 3.501, 3.6, 4.06, 4.6, 5.13])


def drum(r, dur, f0, vel, t60=.6, drop=.18, skin=.5, tone=1.0, hf=3500, drop_t=.03):
    n = N(dur); t = tt(n); y = np.zeros(n); bend = 1 + drop * vel * np.exp(-t / drop_t); ph = 2 * np.pi * np.cumsum(f0 * bend) / SR
    for j, q in enumerate(_MEM):
        q *= 1 + .012 * r.normal(); y += tone * np.sin(q * ph + r.uniform(0, .6)) * np.exp(-6.9 * t / (t60 * q ** -.9)) * (1 if j == 0 else .55 * q ** -.7 * r.uniform(.5, 1.2) * (.4 + .8 * vel))
    s = shaped_noise(n, [(80, -6), (400, 0), (hf, -4), (hf * 3, -22)], r); y += skin * vel * s * (np.exp(-t / .010) + .22 * np.exp(-t / .05)); a = max(2, N(.0012)); y[:a] *= np.linspace(0, 1, a)
    return sat(y / 2.6, 1.0 + 1.2 * vel) * (.25 + .75 * vel)


def taiko(r, dur=1.2, f0=66, vel=1.0): return drum(r, dur, f0 * (1 + .006 * r.normal()), vel, .85, .22, .55, 1.0, 1800, .045)
def frame(r, vel, kind="dum"):
    if kind == "dum": return drum(r, .7, 98 * (1 + .01 * r.normal()), vel, .42, .12, .35, 1.0, 2500)
    n = N(.22); return norm_(drum(r, .22, 330 if kind == "tek" else 270, vel, .08, .05, 1.0, .7, 5500)[:n] + .35 * bp(r.normal(size=n), 2500, 9000) * decay(n, .03)) * vel * .55
def norm_(x): return x / (np.abs(x).max() + 1e-9)
def snare(r, vel):   # rope-tension field drum
    n = N(.28); t = tt(n); return drum(r, .28, 172, vel, .16, .08, .9, .8, 5500) + .30 * vel * shaped_noise(n, [(300, -14), (1800, -2), (4500, 0), (12000, -8)], r) * np.exp(-t / .055)
def anvil(r, vel, f0=None):
    n = N(.9); f = (f0 or 780) * np.array([1, 1.007, 2.41, 2.9, 4.13, 5.02, 6.6, 7.9, 9.4, 11.8]) * (1 + .004 * r.normal(size=10)); return norm_(resonate(contact(r, .00015, 2, .004), f, .75 * (f / f[0]) ** -.45, np.array([.8, .7, 1, .8, .9, .6, .5, .4, .3, .2]) * r.uniform(.7, 1.3, 10), n) ) * vel * .5
def shaker(r, vel, d=.07): n = N(d + .05); return shaped_noise(n, [(2000, -20), (5500, 0), (11000, -3), (17000, -16)], r) * env([(0, 0), (d * .5, 1), (d + .05, 0)], n, "cos") ** 2 * vel * .16
def jing(r, vel): m = 14; return resonate(contact(r, .0002, 4, .03), np.exp(r.uniform(np.log(3800), np.log(11000), m)), r.uniform(.05, .2, m), r.normal(size=m), N(.25)) * vel * .10
def cymbal(r, dur, vel, swell=False):
    n = N(dur); m = 160; f = np.exp(r.uniform(np.log(320), np.log(14000), m)); g = r.normal(size=m) * (f / 3000) ** .1; e = env([(0, 0), (dur * .86, 1), (dur, 0)], n) ** 2.6 if swell else np.exp(-tt(n) / (dur * .28))
    x = resonate(contact(r, .0004, 3, .01), f, 2.5 * (f / 800) ** -.4, g, n) if not swell else 0; x = (norm_(x) if not swell else 0) + .30 * shaped_noise(n, [(300, -20), (2500, -5), (7000, 0), (14000, -8)], r); return x * e * vel * .35
def boom(r, vel): n = N(2.4); return (thud(n, 78, 31, .09, 1.7, drive=2.2) * .8 + .5 * norm_(shaped_noise(n, [(30, 0), (120, 0), (500, -14), (3000, -34)], r) * decay(n, .9, .004))) * vel
