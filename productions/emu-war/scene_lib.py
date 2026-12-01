"""Shared drawing/camera helpers for the Emu War scene (project-local).

Premultiplied float canvases, cached mip sprites, parallax layers, a
world-anchored emu walk/run rig and simple painted effects. Character limbs
are never drawn here: every person goes through the trusted puppet runtime.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
NW, NH = 720, 1280
_CACHE = {}


def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def ease_out(u):
    u = min(1.0, max(0.0, u))
    return 1 - (1 - u) ** 3


def ease_in(u):
    u = min(1.0, max(0.0, u))
    return u ** 3


def lerp(a, b, u):
    return a + (b - a) * u


def keys(t, pts, fn=ease):
    """Piecewise eased interpolation over [(t, value), ...]."""
    if t <= pts[0][0]:
        return np.asarray(pts[0][1], float)
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t <= t1:
            return np.asarray(v0, float) + (np.asarray(v1, float) - np.asarray(v0, float)) * fn((t - t0) / max(1e-9, t1 - t0))
    return np.asarray(pts[-1][1], float)


def overshoot(u, k=1.7):
    u = min(1.0, max(0.0, u))
    return 1 + (k + 1) * (u - 1) ** 3 + k * (u - 1) ** 2


# ------------------------------------------------------------ assets

def premult(arr):
    a = arr.astype(np.float32) / 255.0
    a[:, :, :3] *= a[:, :, 3:4]
    return a


def image(rel):
    key = ('img', rel)
    if key not in _CACHE:
        with Image.open(BASE / rel) as im:
            _CACHE[key] = premult(np.asarray(im.convert('RGBA')))
    return _CACHE[key]


def mip(rel, scale):
    """Pick a pre-filtered level so heavy downscales do not alias."""
    level = 0
    while scale < 0.5 and level < 5:
        scale *= 2
        level += 1
    key = ('mip', rel, level)
    if key not in _CACHE:
        src = image(rel)
        f = 2 ** level
        _CACHE[key] = src if level == 0 else cv2.resize(src, (max(1, src.shape[1] // f), max(1, src.shape[0] // f)), interpolation=cv2.INTER_AREA)
    return _CACHE[key], 2 ** level


def meta(name):
    key = ('meta', name)
    if key not in _CACHE:
        _CACHE[key] = json.loads((BASE / name).read_text())
    return _CACHE[key]


# ------------------------------------------------------------ compositing

def canvas(size, color=(0, 0, 0, 0)):
    c = np.zeros((size[1], size[0], 4), np.float32)
    if color[3]:
        c[:] = [color[0] / 255, color[1] / 255, color[2] / 255, 1]
    return c


def over(dst, src):
    dst *= (1 - src[:, :, 3:4])
    dst += src


def blit(dst, src, M, opacity=1.0):
    """Composite premultiplied src through 2x3 affine M (src px -> dst px)."""
    h, w = src.shape[:2]
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
    pts = corners @ M[:, :2].T + M[:, 2]
    x0 = max(0, int(math.floor(pts[:, 0].min())) - 1)
    y0 = max(0, int(math.floor(pts[:, 1].min())) - 1)
    x1 = min(dst.shape[1], int(math.ceil(pts[:, 0].max())) + 2)
    y1 = min(dst.shape[0], int(math.ceil(pts[:, 1].max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    Mr = np.array(M, np.float64).copy()
    Mr[:, 2] -= [x0, y0]
    patch = cv2.warpAffine(src, Mr, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if opacity != 1.0:
        patch *= opacity
    over(dst[y0:y1, x0:x1], patch)


def sprite(dst, rel, box_meta, x, y, scale, K, rot=0.0, flip=False, opacity=1.0, anchor=(0, 0)):
    """Place a prop sprite so its prop-unit point `anchor` lands at native (x, y)."""
    d = box_meta['density']
    bx, by = box_meta['box'][0], box_meta['box'][1]
    src, f = mip(rel, scale * K[0, 0] / d)
    # src px -> prop units
    A = np.array([[f / d, 0, bx], [0, f / d, by], [0, 0, 1]], float)
    T = np.array([[1, 0, -anchor[0]], [0, 1, -anchor[1]], [0, 0, 1]], float)
    c, s = math.cos(rot), math.sin(rot)
    sx = -scale if flip else scale
    R = np.array([[sx * c, -scale * s, x], [sx * s, scale * c, y], [0, 0, 1]], float)
    M = K @ R @ T @ A
    blit(dst, src, M[:2], opacity)


def prop_point(box_meta_anchor, x, y, scale, rot=0.0, flip=False, anchor=(0, 0)):
    px, py = box_meta_anchor[0] - anchor[0], box_meta_anchor[1] - anchor[1]
    if flip:
        px = -px
    c, s = math.cos(rot), math.sin(rot)
    return np.array([x + scale * (px * c - py * s), y + scale * (px * s + py * c)])


def layer(dst, rel, density, cam, K, parallax=1.0, ref=None, xshift=0.0, tile_w=None):
    """Draw a world layer for camera (cx, cy, z) with parallax about ref."""
    cx, cy, z = cam
    if ref is None:
        ref = (cx, cy)
    zl = 1 + (z - 1) * parallax
    lcx = cx * parallax + ref[0] * (1 - parallax) + xshift
    lcy = cy * parallax + ref[1] * (1 - parallax)
    src, f = mip(rel, zl * K[0, 0] / density)
    S = np.array([[zl * f / density, 0, NW / 2 - zl * lcx], [0, zl * f / density, NH / 2 - zl * lcy], [0, 0, 1]], float)
    if tile_w:
        span = tile_w * zl
        base = (K @ S)[:2]
        # draw enough tiles to cover the frame
        left = (0 - base[0, 2]) / (span * K[0, 0])
        for k in range(int(math.floor(left)) - 1, int(math.floor(left)) + 3):
            M = base.copy()
            M[0, 2] += k * span * K[0, 0]
            blit(dst, src, M)
    else:
        blit(dst, src, (K @ S)[:2])


def world_to_screen(cam, p, parallax=1.0, ref=None):
    cx, cy, z = cam
    return np.array([NW / 2 + z * (p[0] - cx), NH / 2 + z * (p[1] - cy)])


# ------------------------------------------------------------ strokes

def strokes(dst, polylines, width, color, K, alpha=1.0, outline=None):
    """Anti-aliased painted strokes (native coords) into a premult canvas."""
    allp = np.vstack([np.asarray(p, float) for p in polylines]) @ K[:2, :2].T + K[:2, 2]
    wk = width * K[0, 0]
    ow = (outline[0] * K[0, 0]) if outline else 0
    pad = wk + ow + 4
    x0 = max(0, int(allp[:, 0].min() - pad))
    y0 = max(0, int(allp[:, 1].min() - pad))
    x1 = min(dst.shape[1], int(allp[:, 0].max() + pad) + 1)
    y1 = min(dst.shape[0], int(allp[:, 1].max() + pad) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    ss = 3
    layers = []
    if outline:
        layers.append((wk + ow * 2, outline[1]))
    layers.append((wk, color))
    for wpx, col in layers:
        m = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
        for p in polylines:
            q = (np.asarray(p, float) @ K[:2, :2].T + K[:2, 2] - [x0, y0]) * ss
            cv2.polylines(m, [np.rint(q).astype(np.int32)], False, 255, max(1, int(round(wpx * ss))), cv2.LINE_AA)
            for pt in q[[0, -1]]:
                cv2.circle(m, tuple(np.rint(pt).astype(int)), max(1, int(round(wpx * ss / 2))), 255, -1, cv2.LINE_AA)
        a = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32)[:, :, None] / 255 * alpha
        src = np.concatenate([a * (np.asarray(col[:3], np.float32) / 255), a], axis=2)
        over(dst[y0:y1, x0:x1], src)


def ellipse(dst, c, r, color, K, alpha=1.0, blur=0):
    c = np.asarray(c, float) @ K[:2, :2].T + K[:2, 2]
    rx, ry = r[0] * K[0, 0], r[1] * K[0, 0]
    pad = max(rx, ry) + blur * 3 + 3
    x0, y0 = max(0, int(c[0] - pad)), max(0, int(c[1] - pad))
    x1, y1 = min(dst.shape[1], int(c[0] + pad) + 1), min(dst.shape[0], int(c[1] + pad) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    ss = 3
    m = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    cv2.ellipse(m, (int((c[0] - x0) * ss), int((c[1] - y0) * ss)), (max(1, int(rx * ss)), max(1, int(ry * ss))), 0, 0, 360, 255, -1, cv2.LINE_AA)
    a = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32)
    if blur:
        a = cv2.GaussianBlur(a, (0, 0), blur * K[0, 0])
    a = a[:, :, None] / 255 * alpha
    src = np.concatenate([a * (np.asarray(color[:3], np.float32) / 255), a], axis=2)
    over(dst[y0:y1, x0:x1], src)


# ------------------------------------------------------------ emus
EMU_LEG = (118, 108, 104)
EMU_INK = (52, 36, 38)
L1, L2 = 108.0, 108.0
HIP = np.array([0.0, -205.0])


def _knee(hip, foot, facing):
    d = foot - hip
    dist = max(1e-3, min(np.linalg.norm(d), L1 + L2 - 1e-3))
    u = d / np.linalg.norm(d)
    along = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(0.0, L1 * L1 - along * along))
    n = np.array([-u[1], u[0]])
    k1 = hip + u * along + n * h
    k2 = hip + u * along - n * h
    # emu "knee" (ankle joint) points backwards
    return k1 if (k1[0] - hip[0]) * facing < (k2[0] - hip[0]) * facing else k2


def emu_gait(phase, gait):
    """Local foot positions/body bob for the two legs (facing +x)."""
    if gait == 'stand':
        return [np.array([-14.0, 0.0]), np.array([20.0, 0.0])], 0.0, 0.0
    A, H = (52.0, 34.0) if gait == 'walk' else (92.0, 70.0)
    feet = []
    for off in (0.0, math.pi):
        ph = phase + off
        x = A * math.cos(ph) + 10
        y = -H * max(0.0, -math.sin(ph))
        feet.append(np.array([x, y]))
    bob = (-6 if gait == 'walk' else -16) * abs(math.cos(phase))
    return feet, bob, (0.0 if gait == 'walk' else math.radians(-4) * math.sin(phase * 2))


def gait_speed(gait, omega):
    """World travel speed (local units/s) that keeps stance feet planted."""
    if gait == 'stand':
        return 0.0
    A = 52.0 if gait == 'walk' else 92.0
    return 2 * A * omega / math.pi


def draw_emu(dst, x, y, s, K, facing=1, pose='stand', expr='smug', phase=0.0, gait='stand', tilt=0.0, sprite_tilt=0.0, legs=True, dust=None):
    """Emu with ground contact at native (x, y), local scale s."""
    name = f'art/emu-{pose}-{expr}.png'
    bm = meta('art/props.json')[f'emu-{pose}-{expr}']
    feet, bob, roll = emu_gait(phase, gait)
    hip = HIP + np.array([0, bob])
    tot = sprite_tilt + roll
    if legs and pose != 'sit':
        for i, foot in enumerate(feet):
            kn = _knee(hip, foot, 1)
            toe = foot + np.array([22.0, 0.0])
            pts = [hip, kn, foot]
            P = lambda q: np.array([x + facing * q[0] * s, y + q[1] * s])
            line = [P(q) for q in pts]
            toes = [[P(foot), P(foot + np.array([24.0, 1.0]))], [P(foot), P(foot + np.array([16.0, 6.0]))], [P(foot), P(foot + np.array([-10.0, 2.0]))]]
            shade = EMU_LEG if i == 0 else tuple(int(c * 0.82) for c in EMU_LEG)
            strokes(dst, [line] + toes, 6.5 * s, shade, K, outline=(2.2 * s, EMU_INK))
    # body sprite: rotate about hip
    hx, hy = x, y + (bob) * s
    c, sn = math.cos(tot), math.sin(tot)
    # anchor the sprite's hip point at the leg hip
    sprite(dst, name, bm, x + facing * 0 * s, hy - 205 * s, s, K, rot=tot * facing, flip=facing < 0, anchor=(0, -205))


# ------------------------------------------------------------ misc fx

def muzzle_flash(dst, p, s, K, u, rot=0.0):
    if u <= 0 or u >= 1:
        return
    a = 1 - u
    c = np.asarray(p, float)
    for r, col, al in ((46, (255, 214, 120), 0.55), (28, (255, 246, 200), 0.9)):
        ellipse(dst, c, (r * s * (1 + u), r * 0.6 * s * (1 + u)), col, K, alpha=al * a, blur=4)
    for k in range(5):
        ang = rot + (k - 2) * 0.32
        e = c + np.array([math.cos(ang), math.sin(ang)]) * 70 * s * (0.6 + u)
        strokes(dst, [[c, e]], 7 * s * a, (255, 236, 170), K, alpha=a)


def speed_lines(dst, t, K, y0, y1, n=14, seed=0, color=(255, 250, 240), alpha=0.6, speed=2400):
    r = np.random.default_rng(seed)
    for i in range(n):
        y = r.uniform(y0, y1)
        ln = r.uniform(80, 220)
        x = (r.uniform(0, NW + 400) - (t * speed) % (NW + 400)) % (NW + 400) - 200
        strokes(dst, [[(x, y), (x + ln, y)]], r.uniform(2, 4.5), color, K, alpha=alpha)


def to_rgba8(c):
    a = np.clip(c[:, :, 3:4], 0, 1)
    rgb = np.where(a > 1e-6, c[:, :, :3] / np.maximum(a, 1e-6), 0)
    return np.uint8(np.clip(np.concatenate([rgb, a], axis=2), 0, 1) * 255 + 0.5)


def bloom(c, K, amount=0.22, threshold=0.72):
    """Soft restrained glow from the brightest painted areas (sun, clouds, walls)."""
    rgb = c[:, :, :3]
    lum = rgb.max(axis=2, keepdims=True)
    hi = rgb * np.clip((lum - threshold) / (1 - threshold), 0, 1)
    small = cv2.resize(hi, (max(1, rgb.shape[1] // 4), max(1, rgb.shape[0] // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 6)
    glow = cv2.resize(small, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    c[:, :, :3] = 1 - (1 - rgb) * (1 - glow * amount)


def vignette(c, K, strength=0.18):
    h, w = c.shape[:2]
    key = ('vig', w, h, strength)
    if key not in _CACHE:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xx - w / 2) / (w * 0.75)) ** 2 + ((yy - h / 2) / (h * 0.75)) ** 2)
        _CACHE[key] = (1 - strength * np.clip(d - 0.35, 0, 1) ** 1.5)[:, :, None]
    c[:, :, :3] *= _CACHE[key]
