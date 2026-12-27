"""lit contact sheet of the terrain sets (numpy shading; sun from upper left at 40 deg)"""
import sys, os, numpy as np
from PIL import Image, ImageDraw
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
G = R + "/game/assets/nature/ground/"
def lit(name, sun=(-.55, .45, .70)):
    ev = .55 if name == "snow" else .8 if name == "sand" else 1.
    c = np.asarray(Image.open(G + name + "_c.jpg")).astype(np.float32) / 255; c = c ** 2.2
    n = np.asarray(Image.open(G + name + "_n.jpg")).astype(np.float32) / 127.5 - 1; n /= np.linalg.norm(n, axis=-1, keepdims=True)
    s = np.array(sun) / np.linalg.norm(sun); d = np.clip(n @ s, 0, 1)[..., None] * np.array([1.0, .93, .8]) * 2.3 + (.5 + .5 * n[..., 2:3]) * np.array([.42, .5, .62]) * .8
    x = c * d * ev; x = x * (1 + x * .12) / (1 + x * .35)
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
if __name__ == "__main__":
    mode = sys.argv[1]; names = sys.argv[2:]
    if mode == "sheet":
        names = names or "meadow drygrass forest mud rock snow sand ash cobble".split(); W = 560
        o = Image.new("RGB", (W * 3, W * ((len(names) + 2) // 3)))
        for i, k in enumerate(names):
            a = lit(k); a = Image.fromarray(np.tile(a, (2, 2, 1))).resize((W * 2, W * 2), 3).crop((W // 3, W // 3, W // 3 + W, W // 3 + W))
            ImageDraw.Draw(a).text((8, 6), k, fill=(255, 255, 255)); o.paste(a, (i % 3 * W, i // 3 * W))
        p = R + "/docs/previews/nature/ground.jpg"; os.makedirs(os.path.dirname(p), exist_ok=True)
        q = 84; o.save(p, quality=q)
        while os.path.getsize(p) > 300e3: q -= 4; o.save(p, quality=q)
    else:   # crop: 1:1 crop left, 3x3 tiled right
        rows = []
        for k in names:
            a = lit(k); b = np.asarray(Image.fromarray(np.tile(a, (3, 3, 1))).resize((700, 700), 3)); rows.append(np.concatenate([a[100:800, 100:800], b], 1))
        Image.fromarray(np.concatenate(rows)).save(mode, quality=88)
