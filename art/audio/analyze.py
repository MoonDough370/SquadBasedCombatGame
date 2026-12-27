"""Contact sheets (waveform + log-frequency spectrogram, no matplotlib) and metrics, for checking sounds by eye."""
import sys, numpy as np
from PIL import Image, ImageDraw
from dsp import *

_lut = np.array([[0, 0, 0], [28, 12, 70], [110, 25, 110], [190, 50, 80], [240, 120, 30], [252, 200, 60], [255, 255, 230]], float)


def spec_img(x, w, h, fmin=40, fmax=18000, span=75, nfft=2048):
    if x.ndim == 2: x = x.mean(1)
    hop = max(1, len(x) / w); win = np.hanning(nfft); p = np.pad(x, nfft); X = np.empty((nfft // 2 + 1, w))
    for i in range(w):
        a = int(nfft / 2 + (i + .5) * hop); X[:, i] = np.abs(np.fft.rfft(p[a:a + nfft] * win))
    f = np.geomspace(fmax, fmin, h) * nfft / SR; lo = np.floor(f).astype(int); fr = (f - lo)[:, None]
    S = 20 * np.log10(X[lo] * (1 - fr) + X[np.minimum(lo + 1, nfft // 2)] * fr + 1e-9) + (3 * np.log2(np.geomspace(fmax, fmin, h) / 1000))[:, None]
    u = np.clip((S - S.max()) / span + 1, 0, 1) * (len(_lut) - 1); i = np.minimum(u.astype(int), len(_lut) - 2); fr = (u - i)[..., None]
    return (_lut[i] * (1 - fr) + _lut[i + 1] * fr).astype(np.uint8)


def bands(x):
    """Octave-band levels (dB re loudest), 63 Hz .. 16 kHz"""
    x = x if x.ndim == 1 else x.mean(1); X = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(len(x), 1 / SR); c = 62.5 * 2.0 ** np.arange(9)
    L = 10 * np.log10([X[(f > k / 1.414) & (f < k * 1.414)].sum() + 1e-12 for k in c]); return (L - L.max()).round().astype(int)


def panel(name, x, w=300, h=170, extra=""):
    im = Image.new("RGB", (w, h + 62), (16, 16, 20)); d = ImageDraw.Draw(im); m = x if x.ndim == 1 else x.mean(1)
    I, M = lufs(x, .1, .02); X = np.abs(np.fft.rfft(m)) ** 2; f = np.fft.rfftfreq(len(m), 1 / SR); cen = (X * f).sum() / X.sum()
    d.text((3, 1), f"{name} {len(m)/SR:.2f}s pk{20*np.log10(np.abs(x).max()+1e-9):.1f} M{M:.0f} c{cen:.0f} {extra}", fill=(230, 230, 230))
    d.text((3, 50), " ".join(map(str, bands(m))), fill=(150, 220, 150))
    k = np.linspace(0, len(m), w + 1).astype(int)
    for i in range(w):
        s = m[k[i]:max(k[i] + 1, k[i + 1])]; d.line([(i, 32 - s.max() * 17), (i, 32 - s.min() * 17)], fill=(120, 190, 255))
    im.paste(Image.fromarray(spec_img(m, w, h)), (0, 62))
    for hz in (100, 300, 1000, 3000, 10000):
        y = 62 + h * np.log(18000 / hz) / np.log(18000 / 40); d.line([(0, y), (5, y)], fill=(255, 255, 255)); d.text((7, y - 5), str(hz), fill=(170, 170, 170))
    return im


def sheet(items, path, cols=5, w=300, h=170):
    ps = [panel(n, x, w, h) for n, x in items]; rows = -(-len(ps) // cols); im = Image.new("RGB", (cols * (w + 6), rows * (h + 68)))
    for i, p in enumerate(ps): im.paste(p, ((i % cols) * (w + 6), (i // cols) * (h + 68)))
    im.save(path, quality=88)
