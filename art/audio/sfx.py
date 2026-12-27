"""All one-shot sound effects. @sfx(name, variations, target loudness (100 ms LUFS), mix gain, category)."""
from voice import *

REG = {}
def sfx(name, n=1, target=-9, gain=1.0, cat="combat", pitch=.05, dist=1.0, fout=.03, trim=True):
    def d(f):
        REG[name] = dict(fn=f, n=n, target=target, gain=gain, cat=cat, pitch=pitch, dist=dist, fout=fout, trim=trim); return f
    return d


def render(name, i):
    s = REG[name]; r = rng_for(f"{name}_{i+1}"); x = s["fn"](r, i); return finish(x, target=s["target"], fout=s["fout"], trim=s["trim"])


def norm(x, p=1.0): return x * (p / (np.abs(x).max() + 1e-12))
def nz(n, pts, r): return shaped_noise(n, pts, r)


# ============================================================== metal
def blade_ring(n, r, f0, t60, chat=3, spread=.03):
    a = metal(n, f0, r, 13, t60, .42, 1.05, exc=contact(r, .00018, chat, spread))
    b = metal(n, f0 * r.uniform(1.12, 1.45), r, 12, t60 * .8, .45, 1.0, exc=contact(r, .00018, chat, spread))
    return norm(a) + .85 * norm(b)


@sfx("sword_clash", 6, -9, .9, dist=1.3)
def _(r, i):
    n = N(1.0); y = np.zeros(n)
    y += blade_ring(n, r, r.uniform(330, 560), r.uniform(.45, .85), int(r.integers(2, 5)), r.uniform(.012, .05))
    # inharmonic "shing" cluster from the edges: dense short partials
    m = 46; f = np.exp(r.uniform(np.log(1800), np.log(11000), m)); y += .75 * norm(resonate(contact(r, .00012, 3, .02), f, r.uniform(.03, .3, m) * (3000 / f) ** .3, r.normal(size=m), n))
    c = nz(n, [(300, -20), (2000, -4), (5000, 0), (12000, -3), (18000, -14)], r); y += .55 * norm(c * decay(n, .035, .0002))
    if i % 2: # blades slide off one another
        d = r.uniform(.12, .22); s = nz(N(d), [(500, -30), (2500, -6), (6000, 0), (14000, -8)], r) * env([(0, 0), (d * .3, 1), (d, 0)], N(d), "cos") * (1 + .6 * slow(N(d), 90, r)); add(y, s, .025, .10)
        y += .5 * norm(resonate(.02 * s, f[:20], np.full(20, .18), r.normal(size=20), n))
    y += .35 * thud(n, 330, 170, .01, .07)      # hands and body behind the blades
    y = shelf(y, 9000, -3); return outdoor(sat(y / 2.2, 1.3), .22)


def wood(n, r, f0, t60=.10, k=11, exc=None):
    f = f0 * np.sort(np.concatenate([[1], r.uniform(1.3, 9.5, k)])); d = t60 * (f / f0) ** -.55 * r.uniform(.7, 1.3, k + 1)
    return norm(resonate(contact(r, .0012, 2, .008) if exc is None else exc, f, d, r.uniform(.4, 1, k + 1) * r.choice([-1, 1], k + 1) * (f / f0) ** -.35, n))


@sfx("sword_shield", 5, -8, .9, dist=1.2)
def _(r, i):
    n = N(.7); y = wood(n, r, r.uniform(120, 175), .17) + .55 * wood(n, r, r.uniform(330, 480), .08)
    y += .42 * norm(metal(n, r.uniform(420, 640), r, 12, .30, .5, .2, exc=contact(r, .0003, 2, .015)))      # rim and boss
    y += .30 * norm(blade_ring(n, r, r.uniform(400, 560), .32))
    y += .5 * norm(nz(n, [(200, -8), (1200, 0), (4000, -4), (12000, -16)], r) * decay(n, .03, .0003)); y += .8 * thud(n, 190, 85, .018, .13)
    add(y, grains(N(.15), env([(0, 260), (.15, 0)], N(.15)), r, 1200, 6000, (.002, .008)), .004, .12)       # splinters
    return outdoor(sat(y / 2, 1.5), .2)


@sfx("shield_wood_arrow", 3, -9, .75)
def _(r, i):
    n = N(.45); y = wood(n, r, r.uniform(170, 240), .10) + .7 * wood(n, r, r.uniform(600, 900), .05) + .5 * thud(n, 260, 120, .01, .07)
    y += .5 * norm(nz(n, [(500, -10), (2500, 0), (9000, -8)], r) * decay(n, .014, .0002))
    f = r.uniform(62, 88); t = tt(n); y += .10 * np.sin(2 * np.pi * f * t) * (1 + .5 * np.sin(2 * np.pi * f * 3.1 * t)) * decay(n, .30, .01) * 1.0   # shaft quiver
    y += .26 * norm(nz(n, [(300, -4), (900, 0), (3000, -8)], r) * (.5 + .5 * np.sin(2 * np.pi * f * t)) ** 3 * decay(n, .25, .01)); return outdoor(sat(y / 1.6, 1.4), .18)


@sfx("hit_armor", 5, -8, .9, dist=1.2)
def _(r, i):
    n = N(.6); f0 = r.uniform(230, 420); y = norm(metal(n, f0, r, 14, r.uniform(.16, .30), .35, .15, exc=contact(r, .0003, 3, .02)))
    m = 40; f = np.exp(r.uniform(np.log(500), np.log(7500), m)); y += .9 * norm(resonate(contact(r, .00025, 2, .012), f, r.uniform(.02, .14, m), r.normal(size=m) * (f / 1500) ** -.3, n))
    y += .55 * thud(n, 180, 85, .02, .12, drive=2) + .6 * norm(nz(n, [(200, -6), (900, 0), (5000, -3), (14000, -14)], r) * decay(n, .028, .0002))
    add(y, jingle(r, .3, 90), .02, .22); return outdoor(sat(y / 2, 1.8), .2)


def jingle(r, d, rate, lo=2600, hi=9500, soft=1.0):
    """Mail / buckle jingle: many tiny ring contacts."""
    n = N(d); e = env([(0, 0), (d * .15, 1), (d * .5, .45), (d, 0)], n, "cos"); y = np.zeros(n + N(.12)); hits = np.nonzero(r.random(n) < rate * e / SR)[0]
    rings = np.exp(r.uniform(np.log(lo), np.log(hi), 16))
    for h in hits:
        k = r.integers(0, 16, 3); m = N(.1); add(y, resonate(contact(r, .0002 * soft), rings[k] * r.uniform(.985, 1.015, 3), r.uniform(.02, .085, 3), r.uniform(.3, 1, 3), m), h / SR, np.exp(.7 * r.normal()) * e[h])
    return norm(y)[:n]


@sfx("hit_flesh", 5, -8, .85)
def _(r, i):
    n = N(.42); y = .8 * thud(n, r.uniform(200, 260), r.uniform(78, 100), .018, .11, drive=2.6)
    y += .55 * norm(nz(n, [(150, -4), (500, 0), (1600, -4), (5000, -14), (12000, -28)], r) * decay(n, .055, .0006))      # slap
    # wet part: noise through quickly moving resonances, gated by irregular bubbles
    w = N(.24); g = np.clip(slow(w, 45, r), 0, None) * env([(0, .2), (.03, 1), (.24, 0)], w, "cos"); fc = np.exp(np.interp(tt(w), [0, .05, .12, .24], np.log(r.uniform(500, 2600, 4))))
    s = svf(nz(w, [(200, -3), (1500, 0), (6000, -6)], r) * g, fc * (1 + .25 * slow(w, 35, r)).clip(.4), 3.5, "bp"); add(y, norm(s), .012, .6)
    add(y, grains(N(.12), np.full(N(.12), 180.), r, 900, 4200, (.003, .010)), .01, .10)
    y += .25 * norm(nz(n, [(1500, -20), (3500, 0), (9000, -4)], r) * decay(n, .018, .0003)); return outdoor(sat(y / 1.5, 1.7), .12)


@sfx("hit_bone", 3, -9, .8)
def _(r, i):
    n = N(.4); y = .7 * thud(n, 230, 110, .012, .09, drive=1.6)
    for k in range(3): add(y, bone_hit(r, r.uniform(.7, 1.3)), k * r.uniform(.006, .022), [1, .7, .5][k])
    add(y, grains(N(.09), env([(0, 900), (.09, 0)], N(.09)), r, 1200, 7500, (.001, .006)), .002, .35)   # crack
    y += .5 * norm(nz(n, [(400, -8), (2200, 0), (8000, -8)], r) * decay(n, .02, .0002)); return outdoor(sat(y / 1.6, 1.6), .14)


# ============================================================== swings, bows, guns
def whoosh(r, d, f0, f1, q=1.3, pk=.45, tone=.25, flut=0):
    n = N(d); e = env([(0, 0), (d * pk * .55, .25), (d * pk, 1), (d * (pk + .18), .4), (d, 0)], n, "cos"); fc = f0 + (f1 - f0) * e
    x = nz(n, [(60, 0), (800, 0), (8000, -10), (18000, -26)], r); y = norm(svf(x, fc, q, "bp")) + .55 * norm(svf(x, fc * 2.7, 1.1, "bp") * e) + tone * norm(svf(x, fc * 1.02, 9, "bp"))
    if flut: y = y * (1 + flut * slow(n, 38, r))
    return y * e ** 1.25


@sfx("swing_light", 4, -13, .55, pitch=.08)
def _(r, i): return whoosh(r, r.uniform(.24, .32), r.uniform(380, 520), r.uniform(1500, 2300), 1.5)
@sfx("swing_heavy", 4, -11, .7, pitch=.08)
def _(r, i): return whoosh(r, r.uniform(.42, .56), r.uniform(130, 190), r.uniform(620, 900), 1.2, flut=.2) + .0


def creak(r, d, rate, f, t60, irregular=.12):
    """Stick-slip: pulse train of varying rate exciting wood resonances."""
    n = N(d); rt = env(rate, n) * np.exp(irregular * slow(n, 9, r)); ph = np.cumsum(rt) / SR; k = np.nonzero(np.diff(np.floor(ph)) > 0)[0]; x = np.zeros(n)
    x[k] = np.exp(.55 * r.normal(size=len(k))); x = lp(x, 5000, 1); f = np.asarray(f); return norm(resonate(x, f, np.full(len(f), t60) * r.uniform(.6, 1.4, len(f)), r.uniform(.4, 1, len(f)), n))


@sfx("bow_draw", 2, -16, .5)
def _(r, i):
    d = r.uniform(.75, .95); n = N(d); y = creak(r, d, [(0, 26), (d * .6, 60), (d, 95)], r.uniform(380, 3000, 9), .022) * env([(0, 0), (.08, .7), (d * .8, 1), (d, 0)], n)
    s = nz(n, [(300, -14), (1800, 0), (6000, -8)], r) * env([(0, 0), (.1, .5), (d * .7, .3), (d, 0)], n) * (1 + .4 * slow(n, 20, r)); return y + .10 * s


@sfx("bow_release", 4, -10, .7, dist=1.1)
def _(r, i):
    n = N(.5); f = r.uniform(92, 135); s = np.zeros(n)
    for k in (1, 1.006): s += ks(f * k, n, r, .22, .55, .5, 3200)
    y = norm(s) + .7 * wood(n, r, r.uniform(150, 210), .06) + .5 * thud(n, 260, 95, .014, .07) + .5 * norm(nz(n, [(400, -8), (1800, 0), (7000, -9)], r) * decay(n, .02, .0003))
    add(y, whoosh(r, .22, 700, 2600, 1.6, .3), .008, .35); return outdoor(sat(y / 1.7, 1.4), .15)


@sfx("arrow_whiz", 3, -13, .6, pitch=.1)
def _(r, i):
    d = .55; n = N(d); t = tt(n); t0 = r.uniform(.22, .3); v = 55.; b = r.uniform(1.0, 1.8); dist = np.sqrt((v * (t - t0)) ** 2 + b * b); vr = v * v * (t - t0) / dist; dop = 1 / (1 + vr / 340); a = b / dist
    f = r.uniform(2100, 2900) * dop; x = nz(n, [(200, -6), (2000, 0), (9000, -6)], r); y = norm(svf(x, f, 5, "bp") * a) + .6 * norm(svf(x, f * 1.9, 2, "bp") * a) + .4 * norm(svf(x, f * .33, 1.5, "bp") * a)
    fl = r.uniform(95, 140) * dop; y *= 1 + .55 * np.sin(2 * np.pi * np.cumsum(fl) / SR); return y * env([(0, 0), (.06, 1), (d - .08, 1), (d, 0)], n)


@sfx("crossbow", 3, -9, .75, dist=1.2)
def _(r, i):
    n = N(.55); y = .6 * norm(metal(n, r.uniform(700, 1000), r, 8, .07, .3, .1)); m = np.zeros(n)
    s = norm(ks(r.uniform(150, 190), n, r, .12, .6, .5, 3500)); add(m, s, .008); add(m, wood(n, r, r.uniform(140, 180), .10), .009, 1.1); add(m, thud(n, 240, 80, .014, .10, drive=2), .008, .9)
    add(m, norm(nz(n, [(300, -5), (1500, 0), (8000, -8)], r) * decay(n, .03, .0002)), .008, .8); add(m, whoosh(r, .2, 900, 2800, 1.6, .25), .015, .35); return outdoor(sat((y + m) / 2, 1.7), .2)


@sfx("handgun", 3, -6, 1.0, dist=2.5, fout=.15)
def _(r, i):
    n = N(1.25); t = tt(n); x = np.zeros(n)
    # flash-pan hiss, then muzzle blast (Friedlander-like pulse + turbulent gas), then valley echoes
    add(x, norm(nz(N(.05), [(1000, -20), (4000, 0), (12000, 0)], r) * env([(0, 0), (.02, 1), (.05, .3)], N(.05))), 0, .10)
    b = np.zeros(n - N(.035)); m = len(b); tb = tt(m); b += (1 - tb / .0035) * np.exp(-tb / .0025) * 1.5
    b += norm(nz(m, [(30, 0), (150, 0), (700, -4), (3000, -9), (12000, -20)], r)) * (decay(m, .10, .0002) + .35 * decay(m, .4, .002))
    b += norm(nz(m, [(300, -8), (1500, 0), (7000, -2)], r)) * (decay(m, .05, .0001) + .18 * decay(m, .22, .001)) * 1.5; b += .8 * thud(m, 150, 52, .03, .22, drive=2.5)
    add(x, sat(b, 2.6), .035); return outdoor(x, .4, big=True, tail=.45)


@sfx("arrow_ground", 3, -11, .5)
def _(r, i):
    n = N(.42); t = tt(n); y = thud(n, 210, 90, .012, .07) + .7 * norm(nz(n, [(200, -4), (900, 0), (4000, -10)], r) * decay(n, .03, .0004)); f = r.uniform(58, 80)
    y += .35 * norm(nz(n, [(300, 0), (1200, -3), (4000, -14)], r) * np.clip(np.sin(2 * np.pi * f * t), 0, 1) ** 2 * decay(n, .28, .006)); add(y, grains(N(.12), np.full(N(.12), 220.), r, 1500, 7000, (.001, .005)), .01, .12); return y


# ============================================================== movement
def step(r, thump, surf, d=.24, gap=.07, ht=(1, .7)):
    """Heel then ball of foot; surf(n) gives surface texture."""
    n = N(d + .06); y = np.zeros(n)
    for k in (0, 1):
        t = k * gap * r.uniform(.8, 1.25); add(y, thud(N(.12), thump * 1.9, thump, .012, .06), t, ht[k] * .36); add(y, surf(k), t, ht[k])
    return y


@sfx("footstep_grass", 5, -15, .4, "move", .1)
def _(r, i):
    def s(k):
        m = N(.15); g = norm(nz(m, [(200, -8), (900, -3), (3500, 0), (9000, -7), (16000, -20)], r) * env([(0, 0), (.012, 1), (.05, .35), (.15, 0)], m) * (1 + .5 * slow(m, 60, r)))
        return .55 * g + .5 * norm(grains(m, env([(0, 700), (.15, 60)], m), r, 1800, 8000, (.001, .007)))
    return step(r, r.uniform(70, 95), s)


@sfx("footstep_dirt", 4, -14, .45, "move", .1)
def _(r, i):
    def s(k):
        m = N(.13); g = norm(nz(m, [(150, -3), (600, 0), (2000, -5), (8000, -16)], r) * env([(0, 0), (.004, 1), (.035, .25), (.13, 0)], m)); return .7 * g + .4 * norm(grains(m, env([(0, 520), (.13, 40)], m), r, 1200, 6500, (.001, .006)))
    return step(r, r.uniform(80, 110), s) * 1.0


@sfx("footstep_snow", 4, -15, .45, "move", .08)
def _(r, i):
    d = r.uniform(.24, .32); n = N(d); e = env([(0, 0), (.02, .9), (d * .45, .6), (d * .6, .95), (d, 0)], n, "cos")
    c = creak(r, d, [(0, 190), (d * .5, 120), (d, 230)], np.exp(r.uniform(np.log(900), np.log(4200), 14)), .008, .35) * e        # packed-crystal squeak
    g = grains(n, 1500 * e, r, 1200, 6000, (.0008, .004)); b = nz(n, [(200, -5), (700, 0), (2500, -4), (9000, -18)], r) * e * (1 + .5 * slow(n, 80, r))
    return .55 * c + .7 * norm(g) + .5 * norm(b) + .5 * thud(n, 130, 65, .02, .1)


@sfx("step_armor", 4, -16, .35, "move", .1)
def _(r, i):
    n = N(.32); y = jingle(r, .30, 120) + .0; y = np.pad(y, (0, n - len(y))) if len(y) < n else y[:n]
    add(y, norm(metal(N(.2), r.uniform(380, 700), r, 9, .07, .3, -.1, exc=contact(r, .0008, 2, .02))), r.uniform(.01, .06), .4); return y


def hoof(r, hard=.8):
    n = N(.24); f0 = r.uniform(300, 420); y = .75 * thud(n, 190, r.uniform(72, 92), .016, .09, drive=2)
    y += hard * wood(n, r, f0, .045, 7) + .5 * norm(nz(n, [(150, 0), (700, -2), (2500, -8), (9000, -18)], r) * decay(n, .05, .0008))
    add(y, grains(N(.14), env([(0, 420), (.14, 0)], N(.14)), r, 900, 5500, (.001, .007)), .008, .16); return y


@sfx("hoof", 4, -12, .55, "move", .08, 1.3)
def _(r, i): return outdoor(hoof(r), .1)


# ============================================================== creatures
@sfx("horse_neigh", 3, -10, .8, "creature", .06, 1.5)
def _(r, i):
    d = r.uniform(1.45, 1.75); b = r.uniform(.9, 1.1); f = [(0, 520 * b), (.10, 900 * b), (.28, 1350 * b), (d * .4, 1180 * b), (d * .7, 760 * b), (d, 380 * b)]
    y = voice(d, f, [(0, "e"), (.2, (900, 1750, 2900, 3900)), (d * .6, (800, 1500, 2700, 3700)), (d, (450, 1200, 2300, 3300))], [(0, 0), (.06, .7), (.25, 1), (d * .5, .8), (d * .8, .45), (d, 0)], r, 1.0, oq=.5, ta=.10, asp=[(0, .15), (d, .5)], jit=.018, shim=.12, sub=.10,
              rough=[(0, .2), (d * .5, .25), (d, .75)], trem=.42, trem_rate=r.uniform(8.5, 11.5), drift=.02, drive=1.6, bw=1.3, hpf=200, presence=2)
    y = np.pad(y, (0, N(.4))); add(y, snort(r, .42), d - .03, .32); return outdoor(y, .2)


def snort(r, d):
    n = N(d); t = tt(n); fr = 24 + 8 * t / d; ph = np.cumsum(fr * (1 + .1 * slow(n, 8, r))) / SR; fl = (.5 + .5 * np.cos(2 * np.pi * ph)) ** 2
    x = nz(n, [(80, 0), (500, 0), (1500, -3), (5000, -8), (14000, -18)], r); e = env([(0, 0), (.025, 1), (d * .35, .6), (d, 0)], n, "cos"); x = x * e * (.2 + fl * np.interp(t, [0, d * .3, d], [.4, 1, 1]))
    return norm(tract(x, [(0, (420, 1150, 2300, 3300)), (d, (330, 900, 2000, 3000))], .8, 2.2) + .4 * norm(x))


@sfx("horse_snort", 2, -11, .6, "creature")
def _(r, i): return outdoor(snort(r, r.uniform(.55, .75)), .12)


@sfx("wolf_growl", 2, -11, .7, "creature")
def _(r, i):
    d = r.uniform(1.1, 1.35); f = r.uniform(46, 58)
    y = voice(d, [(0, f), (d * .5, f * 1.3), (d * .8, f * 1.7), (d, f * 1.1)], [(0, (300, 950, 2100, 3400)), (d * .7, (520, 1300, 2500, 3700)), (d, (380, 1000, 2200, 3400))], [(0, 0), (.12, .6), (d * .7, 1), (d, 0)], r, 1.1, oq=.4, ta=.16, asp=.75, jit=.09, shim=.35, sub=.2, rough=.55, drive=2.2, bw=1.3, hpf=70, presence=4, drift=.05)
    return outdoor(y, .1)


@sfx("wolf_howl", 1, -11, .7, "creature", dist=4, fout=.4)
def _(r, i):
    d = 3.0; f = [(0, 260), (.25, 400), (.55, 585), (1.5, 600), (2.2, 560), (2.7, 440), (d, 340)]
    y = voice(d, f, [(0, "u"), (.5, "o"), (2.2, "o"), (d, "u")], [(0, 0), (.3, .6), (.7, 1), (2.1, .85), (d, 0)], r, 1.15, oq=.68, ta=.5, asp=.12, jit=.004, shim=.03, rough=.03, drift=.008, trem=.05, trem_rate=5, drive=1.1, hpf=180, presence=0)
    return outdoor(y, .6, big=True, tail=.9)


@sfx("boar_grunt", 3, -10, .7, "creature")
def _(r, i):
    y = np.zeros(N(.95)); t = 0
    for k in range(int(r.integers(2, 4))):
        d = r.uniform(.14, .24); f = r.uniform(62, 88); g = voice(d, [(0, f), (d * .4, f * 1.45), (d, f * .9)], [(0, (320, 800, 1900, 2900)), (d * .5, (520, 1250, 2300, 3200)), (d, (300, 800, 1900, 2900))], [(0, 0), (.02, 1), (d * .6, .7), (d, 0)], r, .85, oq=.45, ta=.2, asp=.9, jit=.07, shim=.4, sub=.4, rough=.4, drive=2.4, bw=1.5, hpf=60)
        add(y, g, t, r.uniform(.7, 1)); t += d + r.uniform(.03, .09)
    if i == 1: d = .42; add(y, voice(d, [(0, 520), (.1, 980), (d, 640)], [(0, "i"), (d, "ae")], [(0, 0), (.04, 1), (d, 0)], r, .95, oq=.4, ta=.08, jit=.04, shim=.3, sub=.3, rough=.5, asp=.3, drive=2), min(t, .5), .6)
    return outdoor(y, .1)


@sfx("stag_bellow", 1, -9, .85, "creature", dist=3, fout=.2)
def _(r, i):
    d = 1.9; y = voice(d, [(0, 90), (.25, 128), (1.2, 118), (d, 78)], [(0, (420, 1050, 2100, 3000)), (.3, (560, 1250, 2250, 3150)), (d, (330, 820, 1800, 2600))], [(0, 0), (.15, .8), (.5, 1), (1.3, .85), (d, 0)], r, .72, oq=.45, ta=.12, asp=.25, jit=.025, shim=.18, sub=.25, rough=[(0, .4), (d, .7)], drive=2.0, hpf=55, trem=.08)
    return outdoor(y, .4, big=True, tail=.5)


@sfx("troll_roar", 3, -7, 1.0, "creature", .05, 2.5, fout=.2)
def _(r, i):
    d = r.uniform(1.4, 1.8); b = r.uniform(58, 74); p = [(0, "u"), (.15, "O"), (.35, "A"), (d * .7, "a"), (d, "gr")]; a = [(0, 0), (.1, .6), (.3, 1), (d * .65, .9), (d, 0)]; k = dict(jit=.05, shim=.3, sub=.4, drive=3.2, hpf=35, presence=4)
    f = [(0, b), (.3, b * 1.9), (d * .6, b * 1.7), (d, b * .75)]
    y = voice(d, f, p, a, r, .60, oq=.42, ta=.09, asp=.35, rough=[(0, .8), (.3, .5), (d, .9)], **k) + .55 * voice(d, [(t, v * 1.52) for t, v in f], p, a, r, .72, oq=.45, ta=.07, asp=.5, rough=.8, **k)
    s = nz(N(d), [(40, 0), (120, 0), (300, -8), (1000, -20)], r) * env(a, N(d)); return outdoor(sat(y / 1.5 + .25 * norm(s), 1.8), .4, big=True, tail=.45)


def debris(r, d, rate, lo=300, hi=2600, size=1.0):
    """Tumbling stones: modal clacks with a decaying rate."""
    n = N(d + .15); y = np.zeros(n); t = 0.0
    while t < d:
        u = t / d; f = np.exp(r.uniform(np.log(lo), np.log(hi))) / size; k = 6; m = N(.12); fm = f * np.sort(np.concatenate([[1], r.uniform(1.3, 5.5, k)])); g = np.exp(r.normal() * .8) * (1 - .75 * u) * (lo / f) ** .35
        s = resonate(contact(r, .0008, 2, .006), fm, r.uniform(.012, .05, k + 1), r.uniform(.3, 1, k + 1), m); s = norm(s) + .5 * norm(nz(m, [(300, 0), (2000, -4), (9000, -16)], r) * decay(m, .03)); add(y, s, t, g); t += r.exponential(1 / (rate * (1 - .85 * u)))
    return norm(y)


@sfx("giant_step", 3, -7, .9, "creature", .06, 2, fout=.1)
def _(r, i):
    n = N(.9); y = 1.0 * thud(n, 110, r.uniform(42, 50), .05, .34, drive=3) + .9 * norm(nz(n, [(30, 0), (160, 0), (500, -5), (2000, -16), (9000, -32)], r) * decay(n, .4, .006)) + .6 * norm(nz(n, [(200, -4), (900, 0), (4000, -10)], r) * decay(n, .09, .002))
    add(y, debris(r, .45, 42, 500, 3500), .04, .28); return outdoor(sat(y / 1.5, 1.6), .2)


@sfx("ground_slam", 2, -6, 1.0, "combat", .05, 2.2, fout=.2)
def _(r, i):
    n = N(1.5); y = 1.1 * thud(n, 150, 40, .06, .5, drive=3) + 1.0 * norm(nz(n, [(30, 0), (150, 0), (700, -2), (3000, -11), (12000, -26)], r) * (decay(n, .3, .001) + .25 * decay(n, 1.0, .02))) + .6 * norm(nz(n, [(300, -6), (1800, 0), (8000, -8)], r) * decay(n, .05, .0004))
    add(y, debris(r, 1.0, 55, 260, 2600), .05, .5); return outdoor(sat(y / 1.6, 2.0), .35, big=True, tail=.3)


# ============================================================== voices
def _voices():
    H = dict(shout=5, pain=5, death=4, charge=3); O = dict(shout=5, pain=4, death=3, charge=3); E = dict(shout=3, pain=3, death=2); D = dict(shout=4, pain=3, death=3)
    G = dict(shout=.8, pain=.7, death=.75, charge=.95); T = dict(shout=-9, pain=-10, death=-10, charge=-8)
    def reg(race, k, c, f): sfx(f"{race}_{k}", c, T.get(k, -11), G.get(k, .6), "voice", .07, 1.4)(lambda r, i: outdoor(f(r, i), .16))
    for k, c in H.items(): reg("human", k, c, lambda r, i, k=k: human(k, r))
    for k, c in O.items(): reg("ork", k, c, lambda r, i, k=k: ork(k, r))
    for k, c in E.items(): reg("elf", k, c, lambda r, i, k=k: human(k, r, female=(i % 2 == 0), elf=True))
    for k, c in D.items(): reg("dwarf", k, c, lambda r, i, k=k: human(k, r, dwarf=True))
    for k, c in dict(rattle=4, moan=4, death=3).items(): reg("undead", k, c, lambda r, i, k=k: undead(k, r))
    for k, c in dict(shout=4, pain=3, death=3).items(): reg("beast", k, c, lambda r, i, k=k: beast(k, r))
_voices()


def crowd(race, r, d=4.0, people=170):
    pool = []
    for j in range(16):
        q = rng_for(f"crowd{race}{j}")
        pool.append({"human": lambda: human(["charge", "shout"][j % 2], q), "ork": lambda: ork(["charge", "shout"][j % 2], q), "elf": lambda: human(["charge", "shout"][j % 2], q, female=j % 3 == 0, elf=True), "dwarf": lambda: human(["charge", "shout"][j % 2], q, dwarf=True),
                     "undead": lambda: undead(["moan", "moan", "death", "rattle"][j % 4], q), "beast": lambda: beast(["shout", "death"][j % 4 == 3], q)}[race]())
    n = N(d); near, far = np.zeros(n + N(2.5)), np.zeros(n + N(2.5))
    for k in range(people):
        x = varispeed(pool[r.integers(0, 16)], r.uniform(.84, 1.18)); L = len(x) / SR; u = r.beta(1.5, 2.2) * (d - .5 - .6 * L); a = np.exp(.5 * r.normal()) * (1 - .45 * u / d)
        x = fade(x, .02, .05); add(near if k % 6 == 0 else far, x, max(0, u), a * (1.0 if k % 6 == 0 else .5))
    y = near[:n] + lp(far[:n], 3400, 1) * .9; rw = nz(n, [(80, 0), (500, 0), (1100, -4), (3000, -14), (9000, -28)], r); y = y / y.std() + .35 * rw * env([(0, 0), (.6, 1), (d * .7, .7), (d, 0)], n)
    y *= env([(0, 0), (.18, .7), (.9, 1), (d * .62, .85), (d - .2, .12), (d, 0)], n, "cos"); return outdoor(compress(y / 4, -14, 2.5, .01, .2), .5, big=True, tail=.2)


for _k in ("human", "ork", "elf", "dwarf", "undead", "beast"): sfx(f"crowd_charge_{_k}", 1, -8, 1.0, "crowd", .03, 5, fout=.35)(lambda r, i, k=_k: crowd(k, r))


# ============================================================== siege
@sfx("gate_hit", 3, -7, 1.0, "siege", .05, 2.5, fout=.12)
def _(r, i):
    n = N(1.0); y = 1.0 * wood(n, r, r.uniform(66, 84), .36, 14) + 1.1 * wood(n, r, r.uniform(190, 260), .18, 12) + .8 * thud(n, 130, 55, .03, .28, drive=2.8) + .6 * norm(nz(n, [(100, 0), (800, -3), (4000, -12)], r) * decay(n, .06, .0008))
    add(y, norm(metal(N(.5), r.uniform(190, 260), r, 12, .22, .4, 0, exc=contact(r, .0008, 6, .12))), .012, .35); add(y, jingle(r, .4, 45, 900, 3800, 3), .03, .15); return outdoor(sat(y / 2, 1.8), .4, big=True, tail=.35)


def splinter(r, d, rate): 
    n = N(d); return norm(grains(n, env([(0, rate), (d * .3, rate * .4), (d, 5)], n), r, 700, 6000, (.002, .02), 1.0) + .6 * creak(r, d, [(0, 140), (d, 30)], r.uniform(300, 2600, 10), .02, .5) * env([(0, 1), (d, 0)], n))


@sfx("gate_break", 1, -6, 1.0, "siege", .03, 3, fout=.3)
def _(r, i):
    n = N(2.7); y = np.zeros(n)
    for t, g in ((0, 1), (.13, .6), (.55, .75), (.95, .55), (1.35, .4)):
        m = N(1.0); add(y, wood(m, r, r.uniform(55, 100), .35, 14) + .8 * wood(m, r, r.uniform(200, 380), .14) + thud(m, 130, 42, .035, .4, drive=2.5), t, g)
    add(y, splinter(r, .9, 900), .0, .9); add(y, splinter(r, .8, 500), .5, .5); add(y, debris(r, 1.6, 26, 180, 900), .5, .55); add(y, norm(metal(N(1.), 210, r, 12, .35, .4, 0, exc=contact(r, .0008, 9, .5))), .1, .35)
    y += .5 * norm(nz(n, [(50, 0), (300, 0), (1500, -8), (8000, -22)], r) * env([(0, 1), (.4, .35), (1.4, .15), (2.7, 0)], n)); return outdoor(sat(y / 2.2, 1.8), .4, big=True, tail=.3)


@sfx("rubble", 1, -8, .9, "siege", .05, 2, fout=.3)
def _(r, i):
    d = 2.3; n = N(d + .15); y = debris(r, d, 75, 160, 2400) + .5 * debris(r, d, 30, 90, 500, 1.2); y = y + .45 * norm(nz(n, [(40, 0), (180, 0), (800, -9), (4000, -20)], r) * env([(0, 0), (.06, 1), (.7, .4), (d + .15, 0)], n))
    add(y, grains(N(d), env([(0, 500), (d, 20)], N(d)), r, 1200, 6000, (.001, .006)), 0, .12); return outdoor(sat(y / 1.5, 1.5), .3, big=True, tail=.2)


@sfx("trebuchet_throw", 1, -8, 1.0, "siege", .04, 3, fout=.2)
def _(r, i):
    n = N(2.5); y = np.zeros(n); add(y, norm(metal(N(.4), 420, r, 9, .12, .3)) + wood(N(.4), r, 150, .1), 0, .5)
    c = creak(r, 1.15, [(0, 18), (.6, 48), (1.15, 90)], np.concatenate([r.uniform(140, 700, 8), r.uniform(800, 2400, 6)]), .05, .2) * env([(0, 0), (.15, 1), (.9, .8), (1.15, 0)], N(1.15)); add(y, c, .05, .8)
    add(y, whoosh(r, 1.1, 60, 420, 1.1, .6, .2, .2), .45, 1.0); m = N(1.1); add(y, wood(m, r, 64, .4, 14) + 1.1 * thud(m, 100, 42, .04, .5, drive=2.2) + .3 * jingle(r, 1.1, 25, 700, 2600, 3), 1.12, 1.0); add(y, creak(r, .8, [(0, 60), (.8, 14)], r.uniform(160, 1500, 9), .05) * env([(0, 1), (.8, 0)], N(.8)), 1.35, .3)
    return outdoor(sat(y / 1.5, 1.4), .3, big=True, tail=.2)


@sfx("thunder", 3, -8, .9, "ambient", .06, 9, fout=.6)
def _(r, i):
    d = [3.6, 3.2, 4.0][i]; n = N(d); close = [1.0, .35, .6][i]; imp = np.zeros(n); k = 420
    # tortuous channel: many N-wave arrivals clustered into a few strokes, later arrivals duller
    cl = np.sort(r.uniform(0, d * .55, 5)); cl[0] = .02; ts = np.concatenate([cl[r.integers(0, 5, k)] + r.exponential(.10, k), r.uniform(0, d * .8, 160)]); y = np.zeros(n)
    for b, (fc, sel) in enumerate(((2600, .25), (900, .6), (260, 1.2))):
        x = np.zeros(n); s = ts[b::3] ; s = s[s < d - .05]; x[(s * SR).astype(int)] += r.normal(size=len(s)) * np.exp(-s / (sel * d * .35)); y += norm(lp(lp(x, fc, 2), fc * 2, 1)) * (close if b == 0 else 1) * [.7, .8, 1][b]
    y = norm(y) + .8 * norm(nz(n, [(25, 0), (70, 0), (200, -9), (900, -24)], r) * env([(0, 0), (.08, 1), (d * .4, .5), (d, 0)], n) * (1 + .5 * slow(n, 3, r)).clip(0)); y *= env([(0, 1), (d * .6, .6), (d, 0)], n); return outdoor(sat(y, 1.8), .4, big=True, tail=.1)


# ============================================================== magic, ui, orders, horns
def sparkle(r, d, notes, rate, t60=.5, rise=True):
    n = N(d); y = np.zeros(n + N(.6)); t = 0
    while t < d * .9:
        u = t / d; f = notes[int(np.clip((u if rise else 1 - u) * len(notes) + r.normal() * 1.5, 0, len(notes) - 1))] * r.choice([1, 2]) * (1 + .002 * r.normal()); m = N(.6)
        add(y, resonate(contact(r, .0002), [f, f * 2.76, f * 5.4], [t60, t60 * .5, t60 * .2], [1, .4, .2], m), t, np.exp(.5 * r.normal()) * (.4 + u)); t += r.exponential(1 / rate)
    return norm(y)


@sfx("magic_cast", 1, -11, .8, "magic", fout=.1)
def _(r, i):
    d = 1.2; n = N(d + .6); y = .6 * sparkle(r, d, 587.33 * 2 ** (np.array([0, 3, 7, 10, 12, 15, 19, 22, 24]) / 12), 34, .4)[:n]; m = N(d); t = tt(m); e = env([(0, 0), (d * .85, 1), (d, .0)], m, "cos") ** 1.5
    w = sum(np.sin(2 * np.pi * np.cumsum(146.8 * h * (1 + .5 * (t / d) ** 2) * (1 + .004 * slow(m, 5, r))) / SR) / h ** .8 for h in (1, 1.5, 2, 3, 4.02, 6)); add(y, norm(w * e), 0, .5)
    add(y, norm(svf(nz(m, [(100, 0), (8000, -6)], r), np.geomspace(300, 5200, m), 4, "bp") * e), 0, .6); add(y, breath(d, [(0, "u"), (d * .6, "a"), (d, "i")], [(0, 0), (d * .8, 1), (d, 0)], r, 1.1), 0, .18); return outdoor(y, .35, big=True, tail=.1)


@sfx("magic_bolt", 1, -9, .85, "magic", dist=1.5, fout=.08)
def _(r, i):
    d = .75; n = N(d); t = tt(n); f = 90 + 900 * np.exp(-t / .12); ph = 2 * np.pi * np.cumsum(f) / SR; e = env([(0, 0), (.008, 1), (.2, .5), (d, 0)], n); y = np.sin(ph + 2.4 * np.sin(ph * 1.414) * e) * e
    y += .9 * norm(whoosh(r, d, 300, 2600, 1.4, .18)) + .5 * norm(grains(n, 900 * e, r, 1500, 9000, (.0008, .006))) * 1.0; y += .5 * thud(n, 300, 70, .03, .25, drive=2); y *= env([(0, 1), (.35, 1), (d, .1)], n); return outdoor(sat(y / 2, 1.6), .25)


@sfx("magic_impact", 1, -7, .95, "magic", dist=2, fout=.15)
def _(r, i):
    n = N(1.3); y = .8 * thud(n, 240, 55, .05, .4, drive=3) + 1.4 * norm(nz(n, [(40, -4), (500, 0), (2500, -2), (12000, -14)], r) * (decay(n, .18, .0005) + .15 * decay(n, .9, .01))); m = 30
    y += .5 * norm(resonate(contact(r, .0002, 3, .02), np.exp(r.uniform(np.log(700), np.log(8000), m)), r.uniform(.1, .7, m), r.normal(size=m), n)); y += .3 * norm(grains(n, env([(0, 700), (1.3, 0)], n), r, 1500, 9000, (.001, .01))); return outdoor(sat(y / 1.8, 1.7), .35, big=True, tail=.1)


@sfx("magic_heal", 1, -12, .75, "magic", fout=.25)
def _(r, i):
    d = 1.6; n = N(d); t = tt(n); y = np.zeros(n)
    for k, s in enumerate((0, 4, 7, 11, 14, 19)): f = 293.66 * 2 ** (s / 12); m = n - N(.09 * k); q = resonate(contact(r, .0008), [f, f * 1.003, f * 2, f * 3.01, f * 4.1], [1.3, 1.2, .8, .4, .25], [1, .7, .35, .15, .08], m); add(y, norm(q), .09 * k, .6)
    pad = sum(voice(d, 293.66 * 2 ** (s / 12), [(0, "u"), (d * .5, "a"), (d, "o")], [(0, 0), (d * .45, 1), (d, 0)], r, 1.12, oq=.65, ta=.6, asp=.25, jit=.004, shim=.03, drive=1.05, presence=0, trem=.04, trem_rate=5.5) for s in (0, 7, 12, 16)); y += .14 * pad
    y += .12 * sparkle(r, d, 1174.7 * 2 ** (np.array([0, 4, 7, 12]) / 12), 16, .5)[:n] + .07 * norm(nz(n, [(2000, -20), (6000, 0), (12000, -4)], r) * env([(0, 0), (d * .4, 1), (d, 0)], n, "cos")); return outdoor(y, .5, big=True, tail=.3)


@sfx("drum_order", 2, -8, .9, "order", .02, 3, fout=.15)
def _(r, i):
    from inst import taiko
    y = np.zeros(N(1.3)); pat = [(0, 1), (.20, .7), (.40, 1)] if i == 0 else [(0, .9), (.16, .55), (.32, .75), (.48, 1)]
    for t, g in pat: add(y, taiko(r, .85, r.uniform(.98, 1.02) * 74, g), t, g)
    return outdoor(y, .3, big=True, tail=.2)


@sfx("ui_move", 1, -20, .35, "ui", 0)
def _(r, i): n = N(.09); return wood(n, r, 720, .03, 5) + .3 * thud(n, 420, 260, .01, .03)
@sfx("ui_select", 1, -14, .5, "ui", 0)
def _(r, i):
    n = N(.42); y = .7 * thud(n, 330, 175, .02, .11) + .6 * wood(n, r, 520, .05, 6); return y + .3 * norm(resonate(contact(r, .0003), [1174.7, 1177, 2790, 4710, 6900], [.3, .28, .2, .12, .07], [1, .8, .5, .3, .2], n))
@sfx("ui_back", 1, -16, .45, "ui", 0)
def _(r, i): n = N(.22); return .7 * thud(n, 240, 125, .02, .10) + .7 * wood(n, r, 350, .05, 6) + .25 * norm(nz(n, [(200, 0), (900, -3), (4000, -14)], r) * decay(n, .05, .003))
@sfx("ui_open", 1, -15, .5, "ui", 0)
def _(r, i):   # parchment unrolling onto a table
    d = .42; n = N(d); e = env([(0, 0), (.05, .8), (.16, .4), (.26, 1), (.32, .2), (d, 0)], n, "cos"); y = .6 * norm(nz(n, [(300, -14), (1500, -3), (4500, 0), (11000, -6)], r) * e * (1 + .7 * slow(n, 45, r)).clip(0)) + .5 * norm(grains(n, 900 * e, r, 1800, 8500, (.001, .006)))
    add(y, thud(N(.12), 170, 90, .015, .08) + .5 * wood(N(.12), r, 310, .04, 5), .28, .8); return y
@sfx("ui_error", 1, -15, .5, "ui", 0)
def _(r, i):
    y = np.zeros(N(.42))
    for t, f in ((0, 165), (.13, 147)): m = N(.26); add(y, thud(m, f * 1.25, f, .02, .16, drive=2.5) + .35 * norm(resonate(contact(r, .001), [f * 2, f * 2.12, f * 5.1], [.12, .12, .05], [1, .9, .4], m)), t)
    return y
def coin(r, f):
    n = N(.5); m = f * np.array([1, 1.006, 1.72, 2.31, 2.33, 3.05, 3.9]); return norm(resonate(contact(r, .00012), m, r.uniform(.12, .4, 7) * np.array([1, 1, .8, .7, .7, .5, .35]), [1, .9, .7, .6, .6, .4, .3], n))
@sfx("ui_coin", 1, -14, .5, "ui", 0)
def _(r, i):
    y = np.zeros(N(.95))
    for t, f, g in ((0, 3400, .8), (.055, 3900, .6), (.12, 3150, 1), (.19, 4300, .5), (.25, 3620, .6), (.33, 3300, .4)): add(y, coin(r, f * r.uniform(.98, 1.02)), t + r.uniform(0, .01), g)
    return y + .0


@sfx("ui_levelup", 1, -10, .8, "ui", 0, fout=.4)
def _(r, i):
    import inst; d = 2.2; y = np.zeros(N(d))
    for k, m in enumerate((62, 69, 74, 78, 81, 86)): f = 440 * 2 ** ((m - 69) / 12); add(y, norm(ks(f, N(1.6), r, 1.6, .35, .3, 5000)), .055 * k, .42)
    for m in (50, 57, 62, 66): add(y, inst.brass_note(m, 1.35, .8, r, attack=.10).mean(1), .33, .42)
    add(y, sparkle(r, .6, 1174.7 * 2 ** (np.array([0, 4, 7, 12]) / 12), 22, .6), .35, .12); return outdoor(y, .4, big=True, tail=.3)


@sfx("order_confirm", 1, -11, .6, "order", .02)
def _(r, i):
    import inst; y = np.zeros(N(.62)); add(y, inst.brass_note(57, .12, .8, r, attack=.02).mean(1), 0, .7); add(y, inst.brass_note(62, .26, .95, r, attack=.02).mean(1), .13, 1); add(y, thud(N(.3), 160, 80, .02, .16), 0, .5); return outdoor(y, .25)


# (midi, start, dur) phrases; w: instrument colour
HORNS = {"human": ([(57, 0, .5), (62, .5, 1.5), (69, 1.6, 1.5)], dict(kind="trumpet", players=3)), "ork": ([(38, 0, 1.2), (39, 1.2, .35), (38, 1.55, 1.7)], dict(kind="bone", players=3)), "elf": ([(69, 0, .7), (76, .7, .5), (74, 1.2, 1.9)], dict(kind="horn", players=3)),
         "dwarf": ([(45, 0, .6), (45, .68, .3), (52, 1.05, 2.0)], dict(kind="trombone", players=4)), "undead": ([(41, 0, 1.6), (40, 1.5, 1.8)], dict(kind="carnyx", players=2)), "beast": ([(43, 0, .45), (50, .42, .35), (43, .8, 2.2)], dict(kind="bone", players=2))}
def _horns():
    for k, (ph, kw) in HORNS.items():
        def f(r, i, ph=ph, kw=kw):
            import inst; y = inst.brass_line(ph, r, **kw).mean(1); return outdoor(y, .6, big=True, tail=.7)
        sfx(f"horn_{k}", 1, -9, .9, "horn", .02, 6, fout=.5)(f)
_horns()
