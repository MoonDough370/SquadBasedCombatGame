"""perspective views (75 deg) out of each equirect: towards the sun, side-on, away. usage: preview_sky.py [dir out.jpg]"""
import sys, os, json, numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")); A = R + "/game/assets/nature/sky/"
d = sys.argv[1] if len(sys.argv) > 1 else A; out = sys.argv[2] if len(sys.argv) > 2 else R + "/docs/previews/nature/skies.jpg"
only = sys.argv[3:]; J = json.load(open(A + "sky.json"))["skies"]; names = only or list(J); W, H = (560, 300) if not only else (900, 500); im = Image.new("RGB", (W * (3 if not only else 2), H * len(names)))
for r, n in enumerate(names):
    e = np.asarray(Image.open(os.path.join(d, n + ".jpg"))).astype(np.float32); h, w = e.shape[:2]
    for c, off in enumerate((0, 100, 200) if not only else (0, 150)):
        az = np.radians(J[n]["sunAzimuthDeg"] + off); pit = np.radians(20); f = np.array([np.cos(az) * np.cos(pit), np.sin(pit), np.sin(az) * np.cos(pit)]); rt = np.cross(f, [0, 1, 0]); rt /= np.linalg.norm(rt); up = np.cross(rt, f)
        X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) / (W / 2) * .77, -(np.arange(H) + .5 - H / 2) / (W / 2) * .77); v = f + X[..., None] * rt + Y[..., None] * up; v /= np.linalg.norm(v, axis=-1, keepdims=True)
        u = (np.arctan2(v[..., 2], v[..., 0]) / 2 / np.pi + .5) * w - .5; q = (.5 - np.arcsin(v[..., 1]) / np.pi) * h - .5
        o = np.stack([map_coordinates(e[..., i], [q, u], order=1, mode="grid-wrap") for i in range(3)], -1); t = Image.fromarray(o.clip(0, 255).astype(np.uint8)); ImageDraw.Draw(t).text((8, 6), n + (" - sunward" if c == 0 else ""), fill=(255, 255, 255)); im.paste(t, (c * W, r * H))
q = 86; im.save(out, quality=q)
while os.path.getsize(out) > 300e3 and q > 40: q -= 4; im.save(out, quality=q)
