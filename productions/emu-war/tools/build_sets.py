#!/usr/bin/env python3
"""Paint the Western Australia 1932 sets as layered worlds from code.

World units equal output pixels at camera zoom 1; images are painted at
density D image-px per world unit so pushes stay crisp.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paintkit as pk  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
ART = BASE / 'art'
ART.mkdir(exist_ok=True)
D = 1.5
W_INK = 2.4 * D


class Layer:
    def __init__(self, w, h, d=D):
        self.w, self.h, self.d = w, h, d
        self.img = Image.new('RGBA', (int(w * d), int(h * d)), (0, 0, 0, 0))

    def P(self, pts):
        return [(x * self.d, y * self.d) for x, y in pts]

    def shape(self, pts, color, seed, w=1.0, smooth=True, **kw):
        f = pk.painted_shape if smooth else pk.poly_shape
        return f(self.img, self.P(pts), color, seed, W_INK * w, **kw)

    def line(self, pts, w, seed, color=pk.INK, **kw):
        return pk.stroke(self.img, self.P(pts), w * self.d, seed, color=color, **kw)

    def blob(self, c, r, color, **kw):
        return pk.blob(self.img, (c[0] * self.d, c[1] * self.d), (r[0] * self.d, r[1] * self.d), color, **kw)

    def gradient(self, y0, y1, c0, c1, x0=0, x1=None):
        x1 = self.w if x1 is None else x1
        arr = np.asarray(self.img).copy()
        Y0, Y1 = int(y0 * self.d), int(y1 * self.d)
        t = np.linspace(0, 1, max(1, Y1 - Y0))[:, None]
        col = np.asarray(c0, float) * (1 - t) + np.asarray(c1, float) * t
        arr[Y0:Y1, int(x0 * self.d):int(x1 * self.d), :3] = col[:, None, :].astype(np.uint8)
        arr[Y0:Y1, int(x0 * self.d):int(x1 * self.d), 3] = 255
        self.img = Image.fromarray(arr, 'RGBA')

    def region(self, pts, color, seed, **kw):
        """Large painted area without heavy outline (ground planes)."""
        m = pk.mask_from(self.img.size, self.P(pts))
        self.img.alpha_composite(pk.shaded_fill(self.img.size, m, color, seed, kw.get('light', (-0.3, -1)), kw.get('strength', 0.08), kw.get('tex', 0.05), kw.get('rim', 0.0), 4, kw.get('cell', 160)))

    def save(self, name):
        self.img.save(ART / f'{name}.png')
        return {'world_size': [self.w, self.h], 'density': self.d}


def cloud(L, cx, cy, s, seed, tint=(255, 252, 246)):
    r = pk.rng(seed)
    puffs = [(-60, 0, 46), (-14, -26, 56), (40, -12, 50), (78, 8, 36), (0, 10, 50), (-96, 14, 28)]
    for i, (x, y, rr) in enumerate(puffs):
        rr *= s * r.uniform(0.9, 1.1)
        pts = [(cx + x * s + rr * math.cos(a), cy + y * s + rr * 0.8 * math.sin(a)) for a in np.linspace(0, 6.28, 12, endpoint=False)]
        L.shape(pts, tint, seed + str(i), w=0.7, strength=0.18, rim=0.05, ink_color=(196, 186, 200), light=(-0.3, -1))
    L.blob((cx, cy + 26 * s), (110 * s, 16 * s), (214, 206, 226), blur=8, alpha=90)


def gum_tree(L, x, y, s, seed, trunk=(232, 226, 214), leaf=(118, 140, 104)):
    r = pk.rng(seed)
    # trunk + branches
    L.shape([(x - 10 * s, y), (x - 6 * s, y - 110 * s), (x - 20 * s, y - 180 * s), (x - 10 * s, y - 184 * s), (x + 2 * s, y - 130 * s), (x + 22 * s, y - 190 * s), (x + 30 * s, y - 186 * s), (x + 10 * s, y - 110 * s), (x + 12 * s, y)], trunk, seed + 't', w=0.9, smooth=False, strength=0.2)
    for i in range(7):
        cx = x + r.uniform(-70, 70) * s
        cy = y - r.uniform(170, 260) * s
        rr = r.uniform(34, 52) * s
        pts = [(cx + rr * math.cos(a) * (1 + r.uniform(-0.12, 0.12)), cy + rr * 0.7 * math.sin(a)) for a in np.linspace(0, 6.28, 12, endpoint=False)]
        L.shape(pts, pk.mix(leaf, (60, 80, 60), r.uniform(0, 0.3)), seed + 'l' + str(i), w=0.8, strength=0.25, cell=30, tex=0.1)


def bush(L, x, y, s, seed, color=(128, 142, 110)):
    r = pk.rng(seed)
    for i in range(4):
        cx = x + (i - 1.5) * 24 * s + r.uniform(-6, 6)
        rr = r.uniform(22, 32) * s
        pts = [(cx + rr * math.cos(a), y - rr * 0.6 + rr * 0.7 * math.sin(a)) for a in np.linspace(0, 6.28, 11, endpoint=False)]
        L.shape(pts, pk.mix(color, (90, 100, 80), r.uniform(0, 0.4)), seed + str(i), w=0.7, strength=0.25, cell=24, tex=0.1)
    L.blob((x, y + 2), (64 * s, 8 * s), (120, 60, 40), blur=4, alpha=70)


def tuft(L, x, y, s, seed, color=(176, 168, 96)):
    r = pk.rng(seed)
    for i in range(7):
        a = math.radians(-90 + (i - 3) * 16 + r.uniform(-6, 6))
        ln = r.uniform(20, 34) * s
        L.line([(x, y), (x + math.cos(a) * ln * 0.5, y + math.sin(a) * ln * 0.6), (x + math.cos(a) * ln, y + math.sin(a) * ln)], 2.0 * s, seed + str(i), color=pk.mix(color, (110, 100, 50), r.uniform(0, 0.5)), pressure=0.4)


def stones(L, x0, x1, y0, y1, n, seed, color=(160, 98, 66)):
    r = pk.rng(seed)
    for i in range(n):
        x, y = r.uniform(x0, x1), r.uniform(y0, y1)
        s = (y - y0) / max(1, y1 - y0) * 0.8 + 0.4
        rr = r.uniform(6, 12) * s
        L.shape([(x + rr * math.cos(a), y + rr * 0.6 * math.sin(a)) for a in np.linspace(0, 6.28, 8, endpoint=False)], pk.mix(color, (90, 60, 50), r.uniform(0, 0.4)), seed + str(i), w=0.6, strength=0.3)


def wheat(L, x0, x1, y0, y1, seed, density=1.0, base=(222, 180, 92)):
    """Golden wheat: a painted plane plus perspective stalk strokes."""
    L.region([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], base, seed + 'base', strength=0.06, tex=0.07, cell=90)
    r = pk.rng(seed)
    rows = int(30 * density)
    for k in range(rows):
        u = k / rows
        y = y0 + (y1 - y0) * (u ** 1.6)
        s = 0.35 + 1.3 * (u ** 1.4)
        step = 7 + 11 * s
        x = x0 + r.uniform(0, step)
        while x < x1:
            h = r.uniform(26, 40) * s
            lean = r.uniform(-6, 6) * s
            col = pk.mix(base, (150, 110, 50), r.uniform(0.1, 0.5)) if r.random() < 0.6 else pk.mix(base, (255, 236, 170), r.uniform(0.2, 0.6))
            L.line([(x, y), (x + lean * 0.5, y - h * 0.6), (x + lean, y - h)], max(1.0, 1.6 * s), seed + f'{k}_{int(x)}', color=col, pressure=0.3)
            L.blob((x + lean, y - h - 3 * s), (2.6 * s, 6 * s), pk.mix(col, (255, 230, 150), 0.3), angle=math.atan2(lean, h))
            x += step * r.uniform(0.6, 1.4)


def far_hills(L, y, color, seed, amp=40, w=None):
    r = pk.rng(seed)
    w = L.w if w is None else w
    xs = np.linspace(-20, w + 20, 14)
    pts = [(-20, y + 200)] + [(x, y - amp * (0.5 + 0.5 * math.sin(x / 260 + r.uniform(0, 1)) ) - r.uniform(0, amp * 0.4)) for x in xs] + [(w + 20, y + 200)]
    L.shape(pts, color, seed, w=0.6, strength=0.15, rim=0.05, ink_color=pk.mix(color, (40, 30, 50), 0.4), cell=120)


def farmhouse(L, x, y, s, seed):
    # water tank
    L.shape([(x - 180 * s, y), (x - 180 * s, y - 70 * s), (x - 120 * s, y - 76 * s), (x - 120 * s, y)], (170, 176, 176), seed + 'tank', smooth=False, strength=0.2)
    for k in range(5):
        L.line([(x - 180 * s, y - k * 14 * s - 6 * s), (x - 120 * s, y - k * 14 * s - 8 * s)], 1.0, seed + 'tk' + str(k), color=(120, 126, 128))
    # house body + verandah
    L.shape([(x - 110 * s, y), (x - 110 * s, y - 70 * s), (x + 110 * s, y - 70 * s), (x + 110 * s, y)], (236, 224, 196), seed + 'walls', smooth=False, strength=0.15)
    for k in range(6):
        L.line([(x - 108 * s, y - k * 11 * s - 4 * s), (x + 108 * s, y - k * 11 * s - 4 * s)], 0.8, seed + 'wb' + str(k), color=(190, 176, 150))
    L.shape([(x - 130 * s, y - 66 * s), (x - 70 * s, y - 120 * s), (x + 70 * s, y - 120 * s), (x + 130 * s, y - 66 * s)], (176, 76, 60), seed + 'roof', smooth=False, strength=0.2)
    for k in range(14):
        xx = x - 118 * s + k * 18 * s
        L.line([(xx, y - 68 * s), (xx + (x - xx) * 0.08, y - 116 * s)], 0.9, seed + 'cr' + str(k), color=(140, 56, 46))
    L.shape([(x - 20 * s, y), (x - 20 * s, y - 44 * s), (x + 4 * s, y - 44 * s), (x + 4 * s, y)], (120, 80, 56), seed + 'door', w=0.7, smooth=False)
    for wx in (-70, 50):
        L.shape([(x + wx * s, y - 50 * s), (x + (wx + 30) * s, y - 50 * s), (x + (wx + 30) * s, y - 24 * s), (x + wx * s, y - 24 * s)], (110, 140, 160), seed + 'win' + str(wx), w=0.7, smooth=False, strength=0.3)
    L.blob((x - 40 * s, y - 126 * s), (6 * s, 18 * s), (150, 140, 130))  # chimney smoke hint


def windmill(L, x, y, s, seed):
    top = (x, y - 230 * s)
    for dx in (-36, 36):
        L.line([(x + dx * s, y), top], 2.4 * s, seed + 'leg' + str(dx), color=(90, 86, 84))
    for k in range(5):
        yy = y - k * 44 * s
        w = 36 * s * (1 - k * 44 / 230)
        L.line([(x - w, yy), (x + w, yy - 44 * s)], 1.2 * s, seed + 'x' + str(k), color=(110, 106, 100))
        L.line([(x + w, yy), (x - w, yy - 44 * s)], 1.2 * s, seed + 'y' + str(k), color=(110, 106, 100))
    for i in range(14):
        a = i / 14 * 6.283
        L.line([top, (top[0] + math.cos(a) * 52 * s, top[1] + math.sin(a) * 52 * s)], 3.2 * s, seed + 'b' + str(i), color=(214, 210, 200), taper=False, pressure=0.1)
    L.blob(top, (8 * s, 8 * s), (80, 70, 66))
    L.shape([(top[0] + 6 * s, top[1] - 6 * s), (top[0] + 70 * s, top[1] - 22 * s), (top[0] + 72 * s, top[1] + 12 * s), (top[0] + 6 * s, top[1] + 4 * s)], (196, 60, 50), seed + 'vane', w=0.7, smooth=False)


def fence(L, x0, x1, y, s, seed, step=90):
    xs = np.arange(x0, x1, step * s)
    for i, x in enumerate(xs):
        L.shape([(x - 4 * s, y), (x - 4 * s, y - 56 * s), (x + 4 * s, y - 58 * s), (x + 4 * s, y)], (120, 86, 60), seed + str(i), w=0.6, smooth=False, strength=0.2)
    for k in (18, 38):
        L.line([(x0, y - k * s), (x1, y - k * s - 2)], 1.0 * s, seed + 'wire' + str(k), color=(80, 70, 66), taper=False, pressure=0.1)


def sky(L, y1, top=(118, 170, 214), horizon=(240, 222, 182)):
    L.gradient(0, y1, top, horizon)


# ------------------------------------------------------------------ sets

def haybale(L, x, y, s, seed):
    pts = [(x - 60 * s, y), (x - 66 * s, y - 40 * s), (x - 40 * s, y - 70 * s), (x + 40 * s, y - 72 * s), (x + 66 * s, y - 42 * s), (x + 62 * s, y)]
    L.shape(pts, (226, 186, 104), seed, strength=0.3, cell=24, tex=0.12)
    r = pk.rng(seed + 'st')
    for i in range(18):
        xx = x + r.uniform(-55, 55) * s
        yy = y - r.uniform(8, 62) * s
        L.line([(xx, yy), (xx + r.uniform(6, 14) * s, yy + r.uniform(-3, 3) * s)], 1.3 * s, seed + str(i), color=(176, 132, 64))
    L.blob((x, y + 3 * s), (72 * s, 9 * s), (110, 64, 40), blur=4, alpha=90)


def cart(L, x, y, s, seed):
    L.shape([(x - 90 * s, y - 40 * s), (x + 90 * s, y - 40 * s), (x + 84 * s, y - 92 * s), (x - 84 * s, y - 92 * s)], (156, 104, 64), seed + 'box', smooth=False, strength=0.3, cell=30)
    for k in range(3):
        yy = y - (52 + k * 14) * s
        L.line([(x - 84 * s, yy), (x + 84 * s, yy)], 1.4 * s, seed + 'pl' + str(k), color=(110, 70, 44))
    L.shape([(x + 86 * s, y - 50 * s), (x + 170 * s, y - 30 * s), (x + 172 * s, y - 24 * s), (x + 86 * s, y - 42 * s)], (130, 88, 54), seed + 'shaft', smooth=False)
    for wx in (-56, 56):
        L.shape([(x + wx * s + 34 * s * math.cos(a), y - 34 * s + 34 * s * math.sin(a)) for a in np.linspace(0, 6.28, 14, endpoint=False)], (120, 80, 50), seed + 'w' + str(wx), w=0.9, strength=0.25)
        L.shape([(x + wx * s + 26 * s * math.cos(a), y - 34 * s + 26 * s * math.sin(a)) for a in np.linspace(0, 6.28, 14, endpoint=False)], (196, 160, 112), seed + 'wi' + str(wx), w=0.6)
        for k in range(6):
            a = k * math.pi / 3
            L.line([(x + wx * s, y - 34 * s), (x + wx * s + 26 * s * math.cos(a), y - 34 * s + 26 * s * math.sin(a))], 1.6 * s, seed + 'sp' + str(wx) + str(k), color=(110, 70, 44))
    haybale(L, x - 20 * s, y - 88 * s, 0.75 * s, seed + 'load')
    L.blob((x, y + 2), (110 * s, 10 * s), (110, 64, 40), blur=4, alpha=90)


def flowers(L, x, y, s, seed, n=7):
    r = pk.rng(seed)
    cols = [(240, 214, 90), (236, 120, 110), (246, 240, 226), (200, 150, 220)]
    for i in range(n):
        fx, fy = x + r.uniform(-40, 40) * s, y + r.uniform(-10, 8) * s
        L.line([(fx, fy + 12 * s), (fx + r.uniform(-3, 3), fy)], 1.4 * s, seed + 'st' + str(i), color=(100, 130, 70))
        c = cols[r.integers(len(cols))]
        L.blob((fx, fy), (4.2 * s, 3.6 * s), c)
        L.blob((fx, fy), (1.4 * s, 1.4 * s), (150, 90, 40))


def big_farmhouse(L, x, y, s, seed):
    """Weatherboard homestead with veranda, flower boxes and corrugated roof."""
    # rainwater tank
    L.shape([(x - 250 * s, y), (x - 250 * s, y - 92 * s), (x - 176 * s, y - 98 * s), (x - 176 * s, y)], (176, 182, 182), seed + 'tank', smooth=False, strength=0.3)
    for k in range(7):
        L.line([(x - 250 * s, y - k * 13 * s - 6 * s), (x - 176 * s, y - k * 13 * s - 8 * s)], 1.0, seed + 'tk' + str(k), color=(120, 126, 128))
    L.shape([(x - 256 * s, y - 92 * s), (x - 213 * s, y - 112 * s), (x - 170 * s, y - 98 * s)], (150, 156, 158), seed + 'tkr', smooth=False)
    # walls
    L.shape([(x - 160 * s, y), (x - 160 * s, y - 104 * s), (x + 160 * s, y - 104 * s), (x + 160 * s, y)], (240, 228, 202), seed + 'walls', smooth=False, strength=0.25)
    for k in range(9):
        L.line([(x - 158 * s, y - k * 11.5 * s - 4 * s), (x + 158 * s, y - k * 11.5 * s - 4 * s)], 0.9, seed + 'wb' + str(k), color=(196, 180, 152))
    # roof with corrugation and gutter
    L.shape([(x - 186 * s, y - 100 * s), (x - 110 * s, y - 176 * s), (x + 110 * s, y - 176 * s), (x + 186 * s, y - 100 * s)], (176, 72, 58), seed + 'roof', smooth=False, strength=0.3)
    for k in range(22):
        xx = x - 176 * s + k * 16.5 * s
        L.line([(xx, y - 102 * s), (xx + (x - xx) * 0.1, y - 172 * s)], 1.0, seed + 'cr' + str(k), color=(140, 54, 44))
    L.shape([(x + 70 * s, y - 160 * s), (x + 70 * s, y - 206 * s), (x + 92 * s, y - 206 * s), (x + 92 * s, y - 160 * s)], (150, 96, 80), seed + 'chim', smooth=False)
    # veranda roof + posts
    L.shape([(x - 172 * s, y - 70 * s), (x + 172 * s, y - 70 * s), (x + 186 * s, y - 52 * s), (x - 186 * s, y - 52 * s)], (196, 108, 84), seed + 'ver', smooth=False, strength=0.25)
    for k in range(6):
        px = x - 160 * s + k * 64 * s
        L.shape([(px - 3 * s, y), (px - 3 * s, y - 54 * s), (px + 3 * s, y - 54 * s), (px + 3 * s, y)], (232, 222, 200), seed + 'post' + str(k), w=0.5, smooth=False)
    L.blob((x, y - 30 * s), (160 * s, 26 * s), (120, 90, 70), blur=6, alpha=70)  # veranda shade
    # door + windows with shutters and flower boxes
    L.shape([(x - 18 * s, y), (x - 18 * s, y - 50 * s), (x + 14 * s, y - 50 * s), (x + 14 * s, y)], (110, 74, 54), seed + 'door', w=0.7, smooth=False)
    L.blob((x + 8 * s, y - 24 * s), (2.5 * s, 2.5 * s), (220, 190, 100))
    for wx in (-110, 70):
        L.shape([(x + wx * s, y - 46 * s), (x + (wx + 36) * s, y - 46 * s), (x + (wx + 36) * s, y - 16 * s), (x + wx * s, y - 16 * s)], (120, 156, 174), seed + 'win' + str(wx), w=0.7, smooth=False, strength=0.35)
        L.line([(x + (wx + 18) * s, y - 46 * s), (x + (wx + 18) * s, y - 16 * s)], 1.2, seed + 'mul' + str(wx))
        for sh in (-12, 36):
            L.shape([(x + (wx + sh) * s, y - 48 * s), (x + (wx + sh + 12) * s, y - 48 * s), (x + (wx + sh + 12) * s, y - 14 * s), (x + (wx + sh) * s, y - 14 * s)], (70, 120, 110), seed + 'sh' + str(wx) + str(sh), w=0.6, smooth=False)
        L.shape([(x + (wx - 4) * s, y - 14 * s), (x + (wx + 40) * s, y - 14 * s), (x + (wx + 38) * s, y - 6 * s), (x + (wx - 2) * s, y - 6 * s)], (140, 96, 62), seed + 'fb' + str(wx), w=0.6, smooth=False)
        flowers(L, x + (wx + 18) * s, y - 16 * s, s * 0.7, seed + 'fl' + str(wx), n=6)
    # porch step + bucket
    L.shape([(x - 30 * s, y + 2), (x + 26 * s, y + 2), (x + 26 * s, y + 8 * s), (x - 30 * s, y + 8 * s)], (170, 130, 96), seed + 'step', w=0.6, smooth=False)


def sun(L, x, y, r):
    pk.soft_glow(L.img, (x * L.d, y * L.d), r * 3.2 * L.d, (255, 240, 200), alpha=90)
    pk.soft_glow(L.img, (x * L.d, y * L.d), r * 1.6 * L.d, (255, 246, 214), alpha=150)
    L.blob((x, y), (r, r), (255, 250, 230))


def haze(L, y, h, color=(250, 232, 210), alpha=110):
    arr = np.asarray(L.img).astype(np.float32)
    Y0, Y1 = int((y - h) * L.d), int((y + h) * L.d)
    t = np.abs(np.linspace(-1, 1, Y1 - Y0))[:, None]
    a = (1 - t) ** 1.5 * (alpha / 255)
    seg = arr[Y0:Y1]
    seg[:, :, :3] = seg[:, :, :3] * (1 - a[:, :, None]) + np.asarray(color, np.float32) * a[:, :, None]
    arr[Y0:Y1] = seg
    L.img = Image.fromarray(arr.astype(np.uint8), 'RGBA')


def field_set():
    W, H = 2000, 1800
    hz = 860
    S = Layer(W, H)
    sky(S, H, (112, 162, 212), (250, 228, 190))
    sun(S, 1640, 300, 54)
    for i, (x, y, s) in enumerate([(240, 220, 1.1), (760, 140, 0.9), (1240, 250, 1.25), (1820, 190, 0.9), (520, 440, 0.65), (1480, 470, 0.6), (980, 560, 0.45)]):
        cloud(S, x, y, s, f'fc{i}')
    far_hills(S, hz - 10, (150, 140, 182), 'fh1', amp=70)
    haze(S, hz - 40, 60, alpha=80)
    far_hills(S, hz + 30, (186, 142, 138), 'fh2', amp=34)
    meta = {'sky': S.save('field-sky')}
    L = Layer(W, H)
    L.region([(0, hz + 10), (W, hz + 10), (W, hz + 70), (0, hz + 70)], (210, 144, 100), 'plain', strength=0.05)
    for i, (x, sc) in enumerate([(80, 0.5), (300, 0.42), (1780, 0.48), (1930, 0.4)]):
        gum_tree(L, x, hz + 46, sc, f'ft{i}')
    big_farmhouse(L, 1120, hz + 78, 1.15, 'house')
    windmill(L, 1480, hz + 82, 1.25, 'wm')
    gum_tree(L, 640, hz + 70, 0.95, 'ftbig', leaf=(110, 138, 98))
    gum_tree(L, 1660, hz + 74, 0.8, 'ftbig2', leaf=(118, 142, 100))
    haze(L, hz + 30, 40, alpha=60)
    wheat(L, 0, W, hz + 80, 1360, 'wheat', density=1.35)
    haybale(L, 560, 1060, 1.0, 'hb1')
    haybale(L, 1560, 1110, 1.2, 'hb2')
    haybale(L, 1660, 1124, 0.9, 'hb3')
    fence(L, -20, W + 20, 1360, 1.25, 'fence', step=110)
    # dirt yard where the cast stands, a track running out to the gate
    L.region([(0, 1350), (W, 1350), (W, H), (0, H)], (202, 120, 78), 'dirt', strength=0.12, tex=0.09, cell=120)
    L.region([(0, 1350), (W, 1350), (W, 1392), (0, 1392)], (168, 96, 64), 'dirtedge', strength=0.05)
    L.region([(940, 1356), (1060, 1356), (1240, H), (760, H)], (208, 130, 86), 'track', strength=0.06, tex=0.07)
    for k in range(10):
        yy = 1400 + k * 42
        u = (yy - 1356) / (H - 1356)
        L.line([(960 - 200 * u, yy), (972 - 200 * u, yy + 20)], 2.0, f'rutl{k}', color=(184, 116, 78))
        L.line([(1040 + 220 * u, yy), (1052 + 220 * u, yy + 20)], 2.0, f'rutr{k}', color=(184, 116, 78))
    cart(L, 1380, 1372, 1.15, 'cart')
    tuft_r = pk.rng('ft')
    for i in range(46):
        x = tuft_r.uniform(0, W)
        y = tuft_r.uniform(1400, H - 10)
        if 780 < x < 1240 and y > 1420:
            continue
        tuft(L, x, y, 0.8 + (y - 1400) / 360, f'tu{i}')
    for i in range(14):
        x = tuft_r.uniform(0, W)
        flowers(L, x, 1372 + tuft_r.uniform(0, 14), 1.0, f'fw{i}', n=5)
    for i in range(8):
        x = tuft_r.uniform(0, W)
        y = tuft_r.uniform(1500, H - 20)
        flowers(L, x, y, 1.4, f'fwn{i}', n=4)
    stones(L, 0, W, 1400, H, 80, 'st')
    meta['land'] = L.save('field-land')
    meta['horizon'] = hz
    meta['stand_y'] = 1560
    return meta


def outback_set():
    W, H = 2400, 1800
    hz = 900
    S = Layer(W, H)
    sky(S, H, (110, 164, 214), (250, 222, 172))
    for i, (x, y, s) in enumerate([(200, 240, 0.9), (900, 160, 1.1), (1500, 300, 0.8), (2100, 200, 1.0), (2380, 240, 0.9), (-20, 240, 0.9)]):
        cloud(S, x, y, s, f'oc{i}')
    # mesa silhouettes, tileable: draw again shifted by W
    for off in (0, W):
        S.shape([(off - 40, hz + 10), (off + 120, hz - 90), (off + 360, hz - 96), (off + 420, hz - 40), (off + 620, hz - 30), (off + 700, hz + 10)], (168, 112, 110), f'mesa{off}', w=0.6, strength=0.15)
        S.shape([(off + 1300, hz + 10), (off + 1400, hz - 60), (off + 1620, hz - 70), (off + 1700, hz + 10)], (180, 126, 120), f'mesb{off}', w=0.6, strength=0.15)
    meta = {'sky': S.save('outback-sky')}
    M = Layer(W, H)
    M.region([(0, hz), (W, hz), (W, hz + 160), (0, hz + 160)], (212, 140, 92), 'oplain', strength=0.06)
    r = pk.rng('ob')
    for off in (0, W):
        for i in range(10):
            x = off + i * 240 + 60
            bush(M, x, hz + 120 + (i % 3) * 18, 0.8 + (i % 2) * 0.2, f'ob{i}')
        for i, x in enumerate([300, 1250, 2000]):
            gum_tree(M, off + x, hz + 110, 0.7, f'ogt{i}')
    meta['mid'] = M.save('outback-mid')
    G = Layer(W, H)
    G.region([(0, hz + 150), (W, hz + 150), (W, H), (0, H)], (204, 122, 78), 'oground', strength=0.08, tex=0.08, cell=120)
    # dirt track
    G.region([(0, 1440), (W, 1440), (W, 1620), (0, 1620)], (220, 156, 108), 'track', strength=0.05, tex=0.05)
    for off in (0, W):
        for k in range(18):
            x = off + k * 140
            G.line([(x, 1470), (x + 60, 1472)], 2.0, f'rut{off}{k}', color=(184, 118, 80))
            G.line([(x + 40, 1590), (x + 110, 1592)], 2.0, f'rut2{off}{k}', color=(184, 118, 80))
        for i in range(24):
            x = off + (i * 104) % W
            y = 1180 + (i * 53) % 230
            tuft(G, x, y, 0.8, f'otu{i}')
        for i in range(12):
            x = off + (i * 210 + 50) % W
            tuft(G, x, 1700 + (i % 3) * 30, 1.4, f'otv{i}')
    stones(G, 0, W, 1640, H, 40, 'ost')
    meta['ground'] = G.save('outback-ground')
    meta.update(horizon=hz, road_y=1540, tile_w=W)
    return meta


def dam_set():
    W, H = 1600, 1800
    hz = 820
    S = Layer(W, H)
    sky(S, H, (126, 170, 210), (244, 220, 180))
    for i, (x, y, s) in enumerate([(300, 220, 1.0), (1100, 160, 0.9), (760, 380, 0.6)]):
        cloud(S, x, y, s, f'dc{i}')
    far_hills(S, hz, (160, 150, 180), 'dh', amp=40)
    meta = {'sky': S.save('dam-sky')}
    L = Layer(W, H)
    L.region([(0, hz + 10), (W, hz + 10), (W, H), (0, H)], (196, 126, 84), 'dground', strength=0.08, cell=140)
    for i, x in enumerate([120, 420, 1250, 1500]):
        gum_tree(L, x, hz + 90, 0.75 if i % 2 else 0.6, f'dt{i}')
    # the dam / waterhole
    water = [(260, 1120), (520, 1060), (900, 1050), (1240, 1090), (1380, 1160), (1200, 1250), (800, 1270), (380, 1240)]
    L.shape([(x, y + 14) for x, y in water], (150, 98, 66), 'bank', w=0.8, strength=0.2)
    L.shape(water, (98, 138, 148), 'water', w=0.9, strength=0.25, cell=80)
    for k in range(9):
        y = 1090 + k * 18
        L.line([(420 + k * 30, y), (560 + k * 34, y + 1)], 1.6, f'rip{k}', color=(170, 200, 206), alpha=170)
    for i in range(16):
        x = 280 + i * 70
        tuft(L, x, 1130 + (i % 3) * 50 + (60 if 4 < i < 12 else 0), 1.0, f'reed{i}', color=(120, 140, 80))
    stones(L, 0, W, 1300, H, 50, 'dst')
    for i in range(20):
        r = pk.rng(f'dtu{i}')
        tuft(L, r.uniform(0, W), r.uniform(1320, H), 1.2, f'dtu{i}')
    meta['land'] = L.save('dam-land')
    # foreground hiding bush (left)
    F = Layer(W, H)
    for i, (x, y, s) in enumerate([(120, 1800, 2.6), (330, 1820, 2.2), (40, 1680, 1.8)]):
        bush(F, x, y, s, f'fb{i}', color=(116, 134, 96))
    meta['fg_bush'] = F.save('dam-fg')
    meta['horizon'] = hz
    return meta


def tent_set():
    W, H = 1200, 1600
    L = Layer(W, H)
    L.gradient(0, H, (196, 172, 128), (150, 122, 86))
    # canvas panels + seams + sag
    for i in range(7):
        x = i * 180 - 20
        L.region([(x, 0), (x + 176, 0), (x + 170, 1200), (x + 6, 1200)], pk.mix((214, 190, 140), (186, 160, 112), (i % 2) * 0.5), f'panel{i}', strength=0.18, tex=0.07, cell=80)
        L.line([(x + 2, 0), (x + 6, 1200)], 2.2, f'seam{i}', color=(150, 124, 86))
    L.region([(0, 1100), (W, 1100), (W, H), (0, H)], (126, 92, 62), 'floor', strength=0.12, tex=0.08)
    for k in range(8):
        L.line([(0, 1130 + k * 60), (W, 1130 + k * 60 + 4)], 1.6, f'board{k}', color=(96, 68, 46))
    # pinned map of WA with red X marks
    L.shape([(640, 260), (1000, 250), (1010, 560), (650, 572)], (236, 224, 190), 'map', smooth=False, strength=0.1)
    L.shape([(700, 330), (820, 296), (930, 330), (960, 430), (900, 520), (760, 520), (690, 430)], (196, 170, 120), 'mapland', w=0.6, strength=0.15)
    for x, y in [(760, 400), (820, 440), (880, 380), (900, 470)]:
        L.line([(x - 12, y - 12), (x + 12, y + 12)], 4, f'x{x}', color=(190, 48, 40), taper=False)
        L.line([(x + 12, y - 12), (x - 12, y + 12)], 4, f'y{x}', color=(190, 48, 40), taper=False)
    for x, y in [(650, 266), (996, 256), (1004, 552), (656, 562)]:
        L.blob((x, y), (6, 6), (200, 60, 50))
    # hanging lantern with warm glow
    L.line([(300, 0), (300, 240)], 2.0, 'cord', color=(80, 60, 50), taper=False)
    pk.soft_glow(L.img, (300 * D, 300 * D), 180 * D, (255, 220, 150), alpha=110)
    L.shape([(272, 250), (328, 250), (336, 330), (264, 330)], (250, 220, 140), 'lantern', smooth=False, strength=0.3)
    L.shape([(266, 236), (334, 236), (330, 252), (270, 252)], (70, 60, 52), 'lantern_top', smooth=False)
    # tent pole
    L.shape([(560, 0), (580, 0), (584, 1200), (556, 1200)], (120, 84, 56), 'pole', smooth=False, strength=0.25)
    meta = {'land': L.save('tent-land'), 'horizon': None}
    return meta


def battle_set():
    W, H = 1200, 1800
    S = Layer(W, H)
    S.gradient(0, H, (92, 70, 96), (236, 150, 90))
    r = pk.rng('smokecols')
    for i, (x, s) in enumerate([(180, 1.2), (520, 0.9), (930, 1.4), (1120, 0.8)]):
        for k in range(16):
            u = k / 16
            y = 1000 - u * 760 * s
            cx = x + math.sin(u * 4 + i) * 40 * s + r.uniform(-20, 20) * s
            rr = (40 + 60 * u) * s * r.uniform(0.85, 1.15)
            c = pk.mix((70, 62, 70), (176, 150, 150), u)
            pts = [(cx + rr * math.cos(a) * (1 + r.uniform(-0.12, 0.12)), y + rr * 0.8 * math.sin(a)) for a in np.linspace(0, 6.28, 11, endpoint=False)]
            S.shape(pts, c, f'smoke{i}_{k}', w=0.45, strength=0.2, ink_color=pk.mix(c, (40, 30, 40), 0.35), rim=0.08)
    pk.soft_glow(S.img, (860 * D, 860 * D), 260 * D, (255, 200, 120), alpha=120)
    meta = {'sky': S.save('battle-sky')}
    L = Layer(W, H)
    L.region([(0, 1000), (W, 980), (W, H), (0, H)], (120, 84, 64), 'bground', strength=0.12, tex=0.1, cell=100)
    for i, (x, y, s) in enumerate([(200, 1200, 1.0), (900, 1150, 0.8), (500, 1500, 1.4), (1050, 1620, 1.2)]):
        L.shape([(x + 90 * s * math.cos(a), y + 26 * s * math.sin(a)) for a in np.linspace(0, 6.28, 12, endpoint=False)], (86, 60, 48), f'crater{i}', w=0.7, strength=0.25)
        L.blob((x, y - 6 * s), (70 * s, 14 * s), (60, 42, 36), blur=4)
    for i in range(14):
        x = 60 + i * 84
        L.line([(x, 1010), (x + 6, 980)], 2.0, f'wire{i}', color=(60, 50, 46))
    L.line([(0, 990), (W, 996)], 1.4, 'barbwire', color=(70, 60, 54), taper=False)
    meta['land'] = L.save('battle-land')
    return meta


def sunset_set():
    W, H = 1200, 1800
    S = Layer(W, H)
    S.gradient(0, H, (96, 92, 150), (252, 170, 96))
    pk.soft_glow(S.img, (760 * D, 860 * D), 200 * D, (255, 214, 140), alpha=200)
    S.blob((760, 860), (90, 90), (255, 226, 150))
    for i, (x, y, s) in enumerate([(220, 300, 1.0), (900, 220, 0.8)]):
        cloud(S, x, y, s, f'sc{i}', tint=(252, 190, 160))
    meta = {'sky': S.save('sunset-sky')}
    L = Layer(W, H)
    L.region([(0, 900), (W, 900), (W, 960), (0, 960)], (150, 86, 70), 'sfar', strength=0.05)
    windmill(L, 220, 940, 0.9, 'swm')
    wheat(L, 0, W, 940, 1400, 'swheat', density=1.0, base=(232, 160, 86))
    L.region([(0, 1390), (W, 1390), (W, H), (0, H)], (176, 98, 70), 'sdirt', strength=0.1, tex=0.08)
    for i in range(16):
        r = pk.rng(f'stu{i}')
        tuft(L, r.uniform(0, W), r.uniform(1420, H), 1.2, f'stu{i}', color=(200, 150, 80))
    meta['land'] = L.save('sunset-land')
    return meta


def main():
    which = sys.argv[1:] or ['field', 'outback', 'dam', 'tent', 'battle', 'sunset']
    path = ART / 'sets.json'
    meta = json.loads(path.read_text()) if path.exists() else {}
    for name in which:
        meta[name] = globals()[name + '_set']()
        print('painted', name, flush=True)
    path.write_text(json.dumps(meta, indent=1) + '\n')


if __name__ == '__main__':
    main()
