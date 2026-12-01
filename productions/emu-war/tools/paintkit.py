"""Code-painted B6 brush kit for the Emu War short.

All story art is drawn here from code: pressure-varying irregular ink, matte
pigment fills with local texture, soft painted light and pale contact shadows.
No bundled reference/test/example raster is read by this module.
"""
from __future__ import annotations

import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter

INK = (46, 31, 33)
SKIN = (251, 247, 241)


def rng(seed):
    return np.random.default_rng(abs(hash(str(seed))) % (2**32))


def value_noise(w, h, cell, seed, octaves=3):
    """Smooth multi-octave value noise in 0..1, shape (h, w)."""
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    total = 0.0
    r = rng(seed)
    for o in range(octaves):
        c = max(2, int(cell / (2 ** o)))
        gw, gh = w // c + 3, h // c + 3
        small = (r.random((gh, gw)) * 255).astype(np.uint8)
        big = np.asarray(Image.fromarray(small).resize((gw * c, gh * c), Image.BICUBIC), np.float32)[:h, :w] / 255.0
        out += big * amp
        total += amp
        amp *= 0.5
    return out / total


def catmull(points, closed=False, samples=10):
    p = np.asarray(points, float)
    if len(p) < 3:
        return p
    if closed:
        p = np.vstack([p[-1], p, p[0], p[1]])
    else:
        p = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0, 1, samples, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(p[-2])
    return np.array(out)


def resample(path, step):
    path = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    d = np.r_[0, np.cumsum(seg)]
    if d[-1] < 1e-6:
        return path
    n = max(2, int(d[-1] / step))
    s = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(s, d, path[:, 0]), np.interp(s, d, path[:, 1])])


def wobble(path, amp, seed, closed=False, freq=0.06):
    """Hand-drawn irregularity: low-frequency offset along the normal."""
    path = np.asarray(path, float)
    if len(path) < 3 or amp <= 0:
        return path
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    d = np.r_[0, np.cumsum(seg)]
    r = rng(seed)
    phases = r.random(3) * 6.28
    off = (np.sin(d * freq + phases[0]) * 0.6 + np.sin(d * freq * 2.3 + phases[1]) * 0.3 + np.sin(d * freq * 5.1 + phases[2]) * 0.1) * amp
    if closed:
        off = off - (off[-1] - off[0]) * (d / max(d[-1], 1e-6))
    tan = np.gradient(path, axis=0)
    nrm = np.column_stack([-tan[:, 1], tan[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    return path + nrm * off[:, None]


def _roi(size, pts, pad):
    pts = np.asarray(pts, float)
    x0 = int(max(0, math.floor(pts[:, 0].min() - pad)))
    y0 = int(max(0, math.floor(pts[:, 1].min() - pad)))
    x1 = int(min(size[0], math.ceil(pts[:, 0].max() + pad) + 1))
    y1 = int(min(size[1], math.ceil(pts[:, 1].max() + pad) + 1))
    return x0, y0, x1, y1


def mask_from(size, path):
    m = Image.new('L', size, 0)
    ImageDraw.Draw(m).polygon([tuple(map(float, q)) for q in path], fill=255)
    return m


def shaded_fill(size, mask, color, seed, light=(-0.6, -0.8), strength=0.16, tex=0.06, rim=0.22, rim_px=10, cell=60):
    """Matte painted fill: base pigment, directional soft light, pigment grain
    and a darker painted rim inside the shape edge."""
    w, h = size
    m = np.asarray(mask, np.float32) / 255.0
    if m.max() <= 0:
        return Image.new('RGBA', size, (0, 0, 0, 0))
    ys, xs = np.nonzero(m > 0.01)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    gx = (np.arange(w, dtype=np.float32) - (x0 + x1) / 2) / max(1, (x1 - x0) / 2)
    gy = (np.arange(h, dtype=np.float32) - (y0 + y1) / 2) / max(1, (y1 - y0) / 2)
    grad = -(gx[None, :] * light[0] + gy[:, None] * light[1])
    grad = np.clip(grad, -1.4, 1.4) / 1.4
    n = value_noise(w, h, cell, seed) - 0.5
    n2 = value_noise(w, h, max(3, cell // 8), str(seed) + 'g', 2) - 0.5
    # directional brush streaks: noise stretched along the light direction
    sw, sh = max(2, w // 2), max(2, h // 14)
    streak = np.asarray(Image.fromarray((rng(str(seed) + 'st').random((sh, sw)) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255 - 0.5
    dist = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    rimf = np.clip(1 - dist / max(1, rim_px), 0, 1) ** 1.6
    base = np.asarray(color, np.float32)
    # painted two-tone light: warm lit side, cool violet shadow side, soft core
    lit = np.clip(base * 1.07 + np.array([10, 7, -2]), 0, 255)
    shadow = np.clip(base * 0.80 + np.array([-6, -6, 10]), 0, 255)
    u = np.clip(0.5 + grad * (0.5 + strength * 2.2), 0, 1)
    u = u * u * (3 - 2 * u)
    tone = min(1.0, strength * 4.5)
    two = shadow[None, None, :] * (1 - u[:, :, None]) + lit[None, None, :] * u[:, :, None]
    flat = base[None, None, :] * (1 + grad * strength)[:, :, None]
    rgb = flat * (1 - tone) + two * tone
    mod = 1 + n * tex * 2 + n2 * tex + streak * tex * 0.9 - rimf * rim
    rgb = np.clip(rgb * mod[:, :, None], 0, 255)
    out = np.dstack([rgb, m * 255]).astype(np.uint8)
    return Image.fromarray(out, 'RGBA')


def ink_line(img, path, width, seed, color=INK, closed=False, taper=True, pressure=0.35, alpha=255):
    """Pressure-varying brush stroke stamped along a path."""
    path = np.asarray(path, float)
    if closed:
        path = np.vstack([path, path[:1]])
    path = resample(path, max(1.0, width * 0.35))
    n = len(path)
    if n < 2:
        return img
    r = rng(seed)
    t = np.linspace(0, 1, n)
    ph = r.random(2) * 6.28
    press = 1 + pressure * (0.6 * np.sin(t * 7.0 + ph[0]) + 0.4 * np.sin(t * 17.0 + ph[1]))
    if taper and not closed:
        press *= np.clip(np.minimum(t, 1 - t) * 8 + 0.35, 0.35, 1)
    x0, y0, x1, y1 = _roi(img.size, path, width * 2 + 4)
    if x1 <= x0 or y1 <= y0:
        return img
    path = path - [x0, y0]
    layer = Image.new('L', (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(layer)
    for i in range(n - 1):
        wv = max(1.0, width * press[i])
        d.line([tuple(path[i]), tuple(path[i + 1])], fill=255, width=int(round(wv)))
        rr = wv / 2
        d.ellipse([path[i][0] - rr, path[i][1] - rr, path[i][0] + rr, path[i][1] + rr], fill=255)
    rr = max(1.0, width * press[-1]) / 2
    d.ellipse([path[-1][0] - rr, path[-1][1] - rr, path[-1][0] + rr, path[-1][1] + rr], fill=255)
    a = np.asarray(layer, np.float32) / 255 * (alpha / 255)
    col = Image.new('RGBA', layer.size, tuple(color) + (0,))
    col.putalpha(Image.fromarray((a * 255).astype(np.uint8)))
    img.alpha_composite(col, dest=(x0, y0))
    return img


def blob(img, center, radii, color, blur=0, alpha=255, angle=0):
    rx, ry = radii
    pad = max(rx, ry) + blur * 3 + 2
    x0, y0, x1, y1 = _roi(img.size, [center], pad)
    if x1 <= x0 or y1 <= y0:
        return img
    size = (x1 - x0, y1 - y0)
    layer = Image.new('RGBA', size, (0, 0, 0, 0))
    m = Image.new('L', size, 0)
    cx, cy = center[0] - x0, center[1] - y0
    if angle:
        pts = [(cx + rx * math.cos(a) * math.cos(angle) - ry * math.sin(a) * math.sin(angle),
                cy + rx * math.cos(a) * math.sin(angle) + ry * math.sin(a) * math.cos(angle)) for a in np.linspace(0, 6.283, 48)]
        ImageDraw.Draw(m).polygon(pts, fill=alpha)
    else:
        ImageDraw.Draw(m).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=alpha)
    if blur:
        m = m.filter(ImageFilter.GaussianBlur(blur))
    layer.paste(Image.new('RGBA', size, tuple(color) + (255,)), (0, 0), m)
    img.alpha_composite(layer, dest=(x0, y0))
    return img


def fill_roi(img, path, color, seed, light, strength, tex, rim, rim_px, cell):
    x0, y0, x1, y1 = _roi(img.size, path, 2)
    if x1 <= x0 or y1 <= y0:
        return None
    local = np.asarray(path, float) - [x0, y0]
    m = mask_from((x1 - x0, y1 - y0), local)
    img.alpha_composite(shaded_fill((x1 - x0, y1 - y0), m, color, seed, light, strength, tex, rim, rim_px, cell), dest=(x0, y0))
    return m


def painted_shape(img, points, color, seed, ink_w, closed=True, samples=8, wob=1.0, light=(-0.6, -0.8), strength=0.16, tex=0.06, rim=0.2, rim_px=None, outline=True, cell=60, ink_color=INK):
    """Fill + outline a smooth closed shape defined by control points."""
    path = catmull(points, closed=closed, samples=samples)
    path = wobble(resample(path, 2.0), wob * ink_w * 0.35, str(seed) + 'w', closed=True)
    m = fill_roi(img, path, color, seed, light, strength, tex, rim, rim_px or ink_w * 3, cell)
    if outline:
        ink_line(img, path, ink_w, str(seed) + 'o', color=ink_color, closed=True, taper=False, pressure=0.3)
    return path, m


def poly_shape(img, points, color, seed, ink_w, wob=1.0, **kw):
    """Straighter-edged shape (garments with corners): resample polygon."""
    pts = np.asarray(points, float)
    path = resample(np.vstack([pts, pts[:1]]), 2.0)
    path = wobble(path, wob * ink_w * 0.3, str(seed) + 'w', closed=True)
    light = kw.get('light', (-0.6, -0.8))
    m = fill_roi(img, path, color, seed, light, kw.get('strength', 0.16), kw.get('tex', 0.06), kw.get('rim', 0.2), kw.get('rim_px', ink_w * 3), kw.get('cell', 60))
    if kw.get('outline', True):
        ink_line(img, path, ink_w, str(seed) + 'o', color=kw.get('ink_color', INK), closed=True, taper=False, pressure=0.3)
    return path, m


def stroke(img, points, width, seed, color=INK, smooth=True, taper=True, pressure=0.35, alpha=255):
    path = catmull(points, samples=12) if smooth and len(points) > 2 else np.asarray(points, float)
    return ink_line(img, wobble(resample(path, 2), width * 0.2, str(seed) + 's'), width, seed, color, taper=taper, pressure=pressure, alpha=alpha)


def soft_glow(img, center, radius, color, alpha=90):
    return blob(img, center, (radius, radius), color, blur=radius * 0.5, alpha=alpha)


def downsample(img, factor):
    if factor == 1:
        return img
    return img.resize((img.width // factor, img.height // factor), Image.LANCZOS)


def mix(a, b, u):
    return tuple(int(round(a[i] * (1 - u) + b[i] * u)) for i in range(3))
