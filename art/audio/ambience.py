"""Seamless loop beds. Everything is written into a circular buffer (periodic FFT noise, wrapped events),
then exported with pre/post roll so MP3 padding never reaches the loop points."""
from sfx import *
from dsp import _IR

LOOPS = {}
def loop(name, dur, target, gain, kind="ambience", kbps="56k", lowpass=14000):
    def d(f): LOOPS[name] = dict(fn=f, dur=dur, target=target, gain=gain, kind=kind, kbps=kbps, lowpass=lowpass); return f
    return d


def bed(n, pts, r): return shaped_noise(n, pts, r, periodic=True)
def cs(n, rate, r): return slow(n, rate, r, periodic=True)


def csvf(x, fc, q, mode="bp"):
    """circular time-varying filter: warm up on the last second"""
    k = N(1.0); fc = np.broadcast_to(fc, len(x)); return svf(np.concatenate([x[-k:], x]), np.concatenate([fc[-k:], fc]), q, mode)[k:]


def cconv(x, ir, wet):
    m = len(x); h = np.zeros(m); L = min(m, len(ir)); h[:L] = ir[:L]; return x + wet * irfft(rfft(x) * rfft(h), m)


def wind(n, r, lo=180, hi=700, gust=.12, body_=0., q=.9):
    g = cs(n, gust, r); g = np.exp(.55 * g + .18 * cs(n, gust * 5, r)); fc = lo * (hi / lo) ** np.clip(.45 + .22 * g + .06 * cs(n, 1.2, r) - .1, 0, 1.2)
    x = bed(n, [(40, 0), (300, -2), (1500, -9), (6000, -22)], r); return norm(csvf(x, fc, q) * g + .3 * csvf(x, fc * .4, .8) * g + body_ * bed(n, [(40, 0), (120, -3), (500, -20)], r) * .3 * g), g


def chirp(r, seg, dur_gap=.02, harm=.12):
    """seg: [(dur, f0, f1, curve_mid or None, amp, trill_rate, trill_depth)]"""
    out = []
    for (d, a, b, c, g, tr, td) in seg:
        n = N(d); u = np.linspace(0, 1, n); f = a + (b - a) * u if c is None else a * (1 - u) ** 2 + 2 * c * u * (1 - u) + b * u ** 2
        f = f * (1 + td * np.sin(2 * np.pi * tr * u * d)) * (1 + .003 * slow(n, 60, r)); ph = 2 * np.pi * np.cumsum(f) / SR; e = np.sin(np.pi * u) ** .6 * (1 - .3 * td * 8 * (.5 + .5 * np.sin(2 * np.pi * tr * u * d + 1)))
        out += [g * e * (np.sin(ph) + harm * np.sin(2 * ph)), np.zeros(N(dur_gap * r.uniform(.6, 1.5)))]
    return np.concatenate(out)


def bird(r, sp):
    u = r.uniform
    if sp == "warbler": return chirp(r, [(u(.05, .12), u(3200, 5200), u(3000, 5600), u(2800, 6200), u(.5, 1), u(20, 50), u(0, .05)) for _ in range(r.integers(6, 12))], .025)
    if sp == "lark": return chirp(r, [(u(.035, .08), u(3000, 4400), u(3400, 5200), u(2600, 6000), u(.4, 1), 0, 0) for _ in range(r.integers(14, 26))], .012)
    if sp == "tit": a = u(4300, 5000); b = a * .78; return chirp(r, [(.11, a, a * .98, None, 1, 0, 0), (.13, b, b * .98, None, .9, 0, 0)] * int(r.integers(2, 5)), .035, .05)
    if sp == "thrush":
        m = [(u(.09, .2), u(1900, 3200), u(1900, 3300), u(1700, 3800), u(.6, 1), u(15, 35), u(0, .04)) for _ in range(3)]; return chirp(r, m * 2 + [(u(.15, .25), u(3500, 5500), u(3500, 5000), None, .35, 60, .12)], .04)
    if sp == "cuckoo": return chirp(r, [(.17, 640, 625, None, 1, 0, 0), (.02, 520, 520, None, 0, 0, 0), (.28, 512, 500, None, .9, 0, 0)], .06, .05)
    if sp == "dove": return chirp(r, [(.25, 430, 470, 510, .6, 0, 0), (.5, 480, 455, 520, 1, 0, 0), (.3, 440, 430, None, .7, 0, 0)], .09, .05)
    if sp == "finch": a = u(3800, 5600); q = int(r.integers(5, 11)); return chirp(r, [(u(.045, .075), a * (1 - .035 * k), a * (.8 - .03 * k), None, .5 + .05 * k, 0, 0) for k in range(q)] + [(u(.1, .22), u(2300, 3300), u(3600, 4800), 5200, 1, 0, 0)], .022)
    if sp == "owl": return chirp(r, [(.32, 380, 372, 395, .9, 0, 0), (.45, 1, 1, None, 0, 0, 0), (.13, 375, 385, None, .5, 0, 0), (.95, 392, 350, 402, 1, 11, .012)], .04, .06)
    if sp == "crow":
        x = voice(.33, [(0, 420), (.1, 520), (.33, 400)], [(0, (900, 1500, 2700, 3800)), (.33, (800, 1350, 2500, 3600))], [(0, 0), (.03, 1), (.22, .8), (.33, 0)], r, 1.1, oq=.4, ta=.06, jit=.04, shim=.3, sub=.35, rough=.5, asp=.3, drive=2.5); return np.concatenate([np.concatenate([x, np.zeros(N(.16))]) for _ in range(int(r.integers(2, 4)))])
    if sp == "hawk": return chirp(r, [(u(.7, .9), 3300, 2300, 3500, 1, 40, .015)], .1, .35)


def far(x, dist, r):
    """distance: HF absorption + a smear of woodland/field reflections"""
    y = lp(x, np.interp(dist, [0, 1], [11000, 2600]), 1); h = np.zeros(N(.35)); k = 26; h[(np.sort(r.random(k)) ** 1.5 * (len(h) - 1)).astype(int)] = r.normal(size=k) * np.exp(-np.linspace(0, 3.2, k)) * .5 * dist; h[0] = 1; return ss.fftconvolve(y, h)


def sprinkle(y, r, items, count, g, dist=(.2, 1)):
    n = len(y) / SR; ts = (np.arange(count) + r.uniform(.1, .9, count)) / count * n
    for t in ts: d = r.uniform(*dist); sp = items[r.integers(len(items))]; add_circ(y, far(norm(bird(r, sp)), d, r), t, g * (1.15 - .8 * d) * r.uniform(.6, 1))


def cricket(n, r, f, rate, pulses=3, duty=.5):
    """circular chirper: integer number of chirps per loop"""
    T = n / SR; k = int(rate * T); y = np.zeros(n); m = N(.017); u = np.linspace(0, 1, m); p = np.sin(np.pi * u) ** 1.2 * np.sin(2 * np.pi * f * u * .017 * (1 + .01 * u))
    for i in range(k):
        t = (i + .12 * r.random()) / k * T; g = 1 if (i // 11 + r.integers(0, 2)) % 6 else .0
        for q in range(pulses): add_circ(y, p * (.6 + .4 * q / pulses), t + q * .026, g)
    return y


@loop("amb_meadow", 21, -23, .5)
def _(n, r):
    w, g = wind(n, r, 160, 560); grass = bed(n, [(800, -20), (3500, 0), (8000, -5)], r) * (.4 + .6 * np.clip(g / 2, 0, 1.3)) ** 2; y = .8 * w + .035 * grass
    sprinkle(y, r, ["lark", "warbler", "finch", "tit"], 11, .22); sprinkle(y, r, ["cuckoo", "crow"], 2, .11, (.8, 1))
    ins = bed(n, [(3000, -40), (4800, -4), (6200, 0), (7800, -6), (11000, -30)], r) * (1 + .7 * np.sin(2 * np.pi * np.round(22 * n / SR) * np.arange(n) / n)) * np.clip(.6 + .5 * cs(n, .3, r), .05, 2); y += .013 * ins
    bee = np.zeros(N(2.6)); m = len(bee); f = 185 * (1 + .05 * slow(m, 2, r)); bee = lp(saw(f, r), 1500) * np.sin(np.pi * np.linspace(0, 1, m)) ** 3; add_circ(y, bee, 13.2, .07); return y


@loop("amb_forest", 22, -23, .5)
def _(n, r):
    w, g = wind(n, r, 220, 800, .10); lv = bed(n, [(500, -14), (2200, -2), (5000, 0), (10000, -8)], r) * np.clip(g / 1.6, .2, 2) ** 1.6 * (1 + .25 * cs(n, 9, r)); y = .6 * w + .06 * lv
    sprinkle(y, r, ["thrush", "tit", "warbler", "finch"], 12, .22, (.35, 1)); sprinkle(y, r, ["dove", "cuckoo"], 3, .13, (.7, 1))
    k = N(.03); wp = np.zeros(N(1.0))
    for i in range(15): add(wp, wood(N(.08), rng_for("wp"), 620, .035, 6), .052 * i * (1 - .006 * i), .4 + .6 * np.sin(np.pi * i / 15))
    add_circ(y, far(wp, .7, r), 8.3, .16); add_circ(y, far(creak(r, 1.6, [(0, 22), (.8, 40), (1.6, 16)], r.uniform(220, 1100, 9), .06), .5, r) * 1.0, 15.4, .09); return y


@loop("amb_snow", 20, -22, .55, "ambience", "48k", 12000)
def _(n, r):
    w, g = wind(n, r, 170, 900, .13); x = bed(n, [(100, 0), (8000, -4)], r); y = .8 * w
    for f0, a in ((430, .16), (690, .12), (1180, .06)): c = f0 * np.exp(.16 * cs(n, .22, r) + .02 * cs(n, 3, r)); y += a * norm(csvf(x, c, 28) * np.clip(g - .7, 0, None) ** 1.3)   # whistling through rock
    return y + .02 * bed(n, [(2500, -12), (7000, 0), (12000, -5)], r) * np.clip(g, .3, 2.2) * (1 + .18 * cs(n, 7, r))


@loop("amb_desert", 20, -23, .5, "ambience", "48k", 12000)
def _(n, r):
    w, g = wind(n, r, 120, 480, .10); w = w * np.clip(g, .3, 9) ** -.45; y = .9 * w + .045 * bed(n, [(1500, -16), (4500, 0), (9000, -4)], r) * np.clip(g, .3, 2) * (1 + .15 * cs(n, 12, r))
    T = n / SR; cic = bed(n, [(3500, -40), (5200, 0), (6500, -8), (9000, -36)], r) * (.5 + .5 * np.sin(2 * np.pi * np.round(58 * T) * np.arange(n) / n)) * np.clip(.4 + .7 * cs(n, .12, r), 0, 2); y += .02 * cic; sprinkle(y, r, ["hawk"], 2, .10, (.8, 1)); return y


@loop("amb_blight", 24, -21, .55, "ambience", "48k", 12000)
def _(n, r):
    T = n / SR; t = tt(n); y = np.zeros(n); q = lambda f: np.round(f * T) / T   # whole cycles per loop
    for f, a in ((49, 1), (49.35, .9), (73.6, .5), (98.4, .45), (103.9, .5), (147.2, .22), (155.4, .25), (220.6, .1), (233.5, .11)): y += a * np.sin(2 * np.pi * q(f) * t + r.uniform(0, 6)) * np.clip(1 + .55 * cs(n, .11, r), .05, 3)
    y = norm(sat(y / 3, 1.6)) * .34; w, g = wind(n, r, 110, 420, .1); y += .4 * w
    for k in range(5): d = r.uniform(2.2, 3.6); v = "uoOa@"; add_circ(y, far(breath(d, [(0, "u"), (d * .4, v[r.integers(5)]), (d * .7, v[r.integers(5)]), (d, "u")], [(0, 0), (d * .4, 1), (d, 0)], r, r.uniform(.85, 1.1), .9), .8, r), (k + r.random() * .6) * T / 5, .16)
    for k in range(3): m = N(4.); f = np.exp(r.uniform(np.log(130), np.log(900), 9)); ex = shaped_noise(m, [(60, 0), (2000, -6)], r) * env([(0, 0), (1.6, 1), (4, 0)], m, "cos") * (1 + .8 * slow(m, 14, r)); add_circ(y, norm(resonate(ex * .02, f, np.full(9, .9), r.normal(size=9), N(5.))) * env([(0, 1), (4, 1), (5, 0)], N(5.)), 3 + k * T / 3, .2)
    for k in range(4): add_circ(y, far(undead("moan", r), 1, r), r.uniform(0, T), .05)
    return y


@loop("amb_night", 22, -25, .5, "ambience", "48k", 12000)
def _(n, r):
    w, g = wind(n, r, 140, 420, .09); y = .5 * w
    for f, rt, a, p in ((4350, 2.1, .055, 3), (4620, 1.7, .035, 4), (3950, 2.6, .025, 3), (5100, 3.1, .016, 2)): y += a * cricket(n, r, f, rt, p)
    y += .004 * bed(n, [(5500, -40), (7200, 0), (8000, -4), (10000, -40)], r) * (1 + .6 * np.sin(2 * np.pi * np.round(41 * n / SR) * np.arange(n) / n)); add_circ(y, far(norm(bird(r, "owl")), .8, r), 5.1, .22); add_circ(y, far(norm(bird(r, "owl")), 1, r), 15.9, .13)
    for k in range(5): d = .22; f = voice(d, [(0, 95), (d, 120)], [(0, (650, 1250, 2300, 3300)), (d, (500, 1100, 2300, 3300))], [(0, 0), (.04, 1), (d, 0)], r, 1.3, jit=.02, shim=.2, asp=.3); add_circ(y, far(f, 1, r), 10.5 + .55 * k, .03)
    return y


@loop("rain_loop", 14, -20, .55)
def _(n, r):
    y = .5 * norm(bed(n, [(100, -16), (700, -7), (3000, -2), (7000, 0), (13000, -5)], r) * (1 + .10 * cs(n, 1.0, r))); d = np.zeros(n); T = n / SR
    for k in range(int(62 * T)):   # nearby drops: tick then tiny resonant bubble
        m = N(.03); f = r.uniform(900, 4200); u = tt(m); s = np.exp(-u / .0012) * r.normal(size=m) * .6 + np.sin(2 * np.pi * f * (1 + 4 * u) * u) * np.exp(-u / r.uniform(.002, .007)); add_circ(d, s, r.uniform(0, T), np.exp(.8 * r.normal()) * .1)
    return y + .8 * d / 1.5


@loop("fire_loop", 10, -19, .6)
def _(n, r):
    T = n / SR; y = .5 * norm(bed(n, [(40, -4), (120, 0), (400, -6), (1500, -18), (6000, -30)], r) * np.exp(.35 * cs(n, 5, r))) + .10 * norm(bed(n, [(800, -10), (3500, 0), (9000, -6)], r) * np.clip(1 + .6 * cs(n, 3, r), .1, 3))
    for k in range(int(26 * T)): m = N(.05); d = r.uniform(.001, .012); s = lp(r.normal(size=m), r.uniform(1800, 9000), 1) * np.exp(-tt(m) / d); add_circ(y, s, r.uniform(0, T), np.exp(1.0 * r.normal()) * .10)
    for k in range(9): add_circ(y, wood(N(.12), r, r.uniform(500, 1100), .03) + .5 * norm(grains(N(.12), np.full(N(.12), 300.), r, 1500, 7000, (.001, .005))), r.uniform(0, T), r.uniform(.15, .4))
    return y


@loop("hoof_gallop", 2.12, -13, .6, "move", "96k")
def _(n, r):
    y = np.zeros(n); S = n / SR / 4   # four strides; 4-beat gallop with a suspension gap
    for s in range(4):
        for t, g in ((0, .7), (.13, .85), (.27, 1.0), (.43, .8)): add_circ(y, hoof(r, r.uniform(.5, 1.1)), (s + t + r.normal() * .008) * S, g * r.uniform(.8, 1.1))
        add_circ(y, jingle(r, .2, 40, 2500, 7000, 2), (s + .30) * S, .07); b = snort(r, .2) if s % 2 else snort(r, .16); add_circ(y, lp(b, 2500), (s + .45) * S, .10)
    return y + .02 * bed(n, [(200, 0), (2000, -8)], r)


@loop("crowd_battle", 12, -16, .8, "crowd", "72k")
def _(n, r):
    T = n / SR; y = np.zeros(n); pool = [human(k, rng_for(f"cb{k}{i}"), female=i % 9 == 8, dwarf=i % 5 == 4) for k in ("shout", "pain", "death", "charge") for i in range(6)] + [ork(k, rng_for(f"cbo{k}{i}")) for k in ("shout", "pain", "death", "charge") for i in range(4)]
    hits = [render(k, i) for k in ("sword_clash", "sword_shield", "hit_armor", "hit_flesh") for i in range(4)] + [render("sword_clash", i) for i in range(4)]
    near, mid = np.zeros(n), np.zeros(n)
    for k in range(int(26 * T)): x = varispeed(pool[r.integers(len(pool))], r.uniform(.82, 1.2)); d = r.random(); add_circ(near if d < .10 else mid, fade(x, .01, .04), r.uniform(0, T), np.exp(.4 * r.normal()) * (.55 if d < .10 else .35))
    for k in range(int(17 * T)): x = varispeed(hits[r.integers(len(hits))], r.uniform(.8, 1.2)); d = r.random(); add_circ(near if d < .16 else mid, x, r.uniform(0, T), np.exp(.5 * r.normal()) * (.6 if d < .16 else .42))
    rum = bed(n, [(40, 0), (120, -2), (400, -10), (1200, -20)], r) * np.exp(.3 * cs(n, .8, r)); murm = bed(n, [(120, -10), (500, 0), (1000, -3), (2500, -14), (7000, -30)], r) * np.exp(.25 * cs(n, 1.4, r))
    y = lp(near, 6500, 1) + lp(mid, 2600, 2) + .10 * rum + .22 * murm; outdoor(np.zeros(10), big=True); y = cconv(y, _IR["big"], .7); e = np.sqrt(np.maximum(csm(y ** 2, .4), 1e-9)); return y * (e / e.mean()) ** -.45


def csm(x, s): w = N(s); k = np.zeros(len(x)); k[:w] = 1 / w; return irfft(rfft(x) * rfft(k), len(x))


PRE = .35
def render_loop(name):
    """returns (audio with pre/post roll, loopStart, loopEnd)"""
    s = LOOPS[name]; n = round(N(s["dur"]) / 1152) * 1152;   # whole MP3 frames, so both ends encode alike
    r = rng_for(name); y = s["fn"](n, r); X = rfft(y); f = np.fft.rfftfreq(n, 1 / SR); y = irfft(X / (1 + (45 / np.maximum(f, .1)) ** 4) ** .5, n)
    y = y * db(s["target"] - lufs(np.concatenate([y, y[: N(.4)]]))[0]); k = N(PRE); z = limiter(np.concatenate([y[-2 * k:], y, y[: 2 * k]]), .82, .004, .1)[k:-k]
    return fade(z, .01, .01), PRE, PRE + n / SR
