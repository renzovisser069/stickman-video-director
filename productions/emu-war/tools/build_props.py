#!/usr/bin/env python3
"""Paint story props and the emu cast sprites from code.

Emus are animals, animated by scene code: painted body/neck/head sprites per
pose and expression, with legs drawn procedurally from a walk/run phase.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paintkit as pk  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
ART = BASE / 'art'
ART.mkdir(exist_ok=True)
D = 2  # image px per prop unit
INKW = 2.7 * D
FONT = str(BASE / 'fonts' / 'ArchivoBlack.ttf')


class Sprite:
    """Canvas in prop units with origin offset; records anchors."""

    def __init__(self, x0, y0, x1, y1, d=D):
        self.box = (x0, y0, x1, y1)
        self.d = d
        self.img = Image.new('RGBA', (int((x1 - x0) * d), int((y1 - y0) * d)), (0, 0, 0, 0))
        self.anchors = {}

    def P(self, pts):
        x0, y0 = self.box[:2]
        return [((p[0] - x0) * self.d, (p[1] - y0) * self.d) for p in pts]

    def p(self, pt):
        return self.P([pt])[0]

    def shape(self, pts, color, seed, w=1.0, smooth=True, **kw):
        if smooth:
            return pk.painted_shape(self.img, self.P(pts), color, seed, INKW * w * self.d / D, **kw)
        return pk.poly_shape(self.img, self.P(pts), color, seed, INKW * w * self.d / D, **kw)

    def line(self, pts, w, seed, color=pk.INK, smooth=True, **kw):
        pts = self.P(pts)
        if smooth:
            return pk.stroke(self.img, pts, w * self.d, seed, color=color, **kw)
        return pk.ink_line(self.img, np.asarray(pts), w * self.d, seed, color=color, **kw)

    def blob(self, c, r, color, **kw):
        return pk.blob(self.img, self.p(c), (r[0] * self.d, r[1] * self.d), color, **kw)

    def save(self, name, meta=None):
        self.img.save(ART / f'{name}.png')
        m = {'box': self.box, 'density': self.d, 'anchors': self.anchors}
        if meta:
            m.update(meta)
        return m


# ------------------------------------------------------------------ emu
EMU_BODY = (88, 74, 66)
EMU_DARK = (62, 50, 46)
EMU_SKIN = (128, 146, 176)
EMU_BEAK = (70, 58, 54)


def emu_eye(s, c, kind, seed, front=False, r=7.5):
    x, y = c
    if kind == 'shock':
        s.blob((x, y), (r * 1.6, r * 1.7), (255, 255, 255))
        ring = pk.catmull([(x + r * 1.6 * math.cos(a), y + r * 1.7 * math.sin(a)) for a in np.linspace(0, 6.28, 10, endpoint=False)], closed=True)
        pk.ink_line(s.img, np.asarray(s.P(ring)), INKW * 0.7, seed + 'r', closed=True, taper=False, pressure=0.2)
        s.blob((x + 1, y), (r * 0.5, r * 0.55), (24, 18, 20))
        return
    # emu eyes: orange-brown iris ring + pupil, meme heavy lid
    s.blob((x, y + 1), (r, r * 1.05), (196, 110, 52))
    s.blob((x + 0.8, y + 1.2), (r * 0.55, r * 0.6), (24, 18, 20))
    s.blob((x - 1.5, y - 1.0), (r * 0.22, r * 0.22), (255, 255, 255), alpha=210)
    lid = {'smug': -1.0, 'deadpan': 1.5, 'proud': -2.0}.get(kind, -1)
    tilt = math.radians(8 if kind != 'deadpan' else 0)
    L = r * 1.6
    a = np.array([x - L * math.cos(tilt), y + lid - L * math.sin(tilt)])
    b = np.array([x + L * math.cos(tilt), y + lid + L * math.sin(tilt)])
    n = np.array([math.sin(tilt), -math.cos(tilt)])
    m = pk.mask_from(s.img.size, s.P([a, b, b + n * 14, a + n * 14]))
    s.img.paste(Image.new('RGBA', s.img.size, EMU_SKIN + (255,)), (0, 0), m)
    s.line([a, (a + b) / 2 + n * 0.6, b], 3.3 * r / 7.5, seed + 'lid', pressure=0.2)


def emu_head(s, c, ang, expr, seed, front=False, scale=1.0, helmet=False):
    """Head centred at c, beak pointing along ang (deg, screen)."""
    cx, cy = c
    k = scale
    d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    n = np.array([-d[1], d[0]])
    if front:
        head = [(cx - 30 * k, cy), (cx - 24 * k, cy - 22 * k), (cx, cy - 30 * k), (cx + 24 * k, cy - 22 * k), (cx + 30 * k, cy), (cx + 20 * k, cy + 22 * k), (cx, cy + 27 * k), (cx - 20 * k, cy + 22 * k)]
        s.shape(head, EMU_SKIN, seed + 'hd', strength=0.18, cell=24)
        # fluffy crown feathers
        for i, ox in enumerate((-14, -4, 6, 15)):
            s.line([(cx + ox * k, cy - 26 * k), (cx + ox * k * 1.3, cy - 40 * k)], 3.0, seed + 'cr' + str(i), color=EMU_DARK)
        beak = [(cx - 10 * k, cy + 8 * k), (cx + 10 * k, cy + 8 * k), (cx + 4 * k, cy + 30 * k), (cx - 4 * k, cy + 30 * k)]
        s.shape(beak, EMU_BEAK, seed + 'bk', w=0.8, strength=0.15)
        s.line([(cx - 8 * k, cy + 16 * k), (cx + 8 * k, cy + 16 * k)], 1.6, seed + 'bl', pressure=0.2)
        emu_eye(s, (cx - 15 * k, cy - 4 * k), expr, seed + 'e1', r=7.5 * k)
        emu_eye(s, (cx + 15 * k, cy - 4 * k), expr, seed + 'e2', r=7.5 * k)
        if expr == 'smug':
            s.blob((cx - 22 * k, cy + 12 * k), (6 * k, 3.5 * k), (226, 150, 160), blur=3, alpha=150)
            s.blob((cx + 22 * k, cy + 12 * k), (6 * k, 3.5 * k), (226, 150, 160), blur=3, alpha=150)
    else:
        P = lambda u, v: tuple(np.array([cx, cy]) + d * u * k + n * v * k)
        head = [P(-26, 0), P(-18, -20), P(6, -22), P(22, -12), P(26, 4), P(10, 18), P(-14, 18)]
        s.shape(head, EMU_SKIN, seed + 'hd', strength=0.18, cell=24)
        beak = [P(18, -8), P(52, -2), P(54, 3), P(20, 9)]
        s.shape(beak, EMU_BEAK, seed + 'bk', w=0.8, strength=0.15)
        s.line([P(22, 1), P(50, 1)], 1.5, seed + 'bl', pressure=0.2)
        for i, ou in enumerate((-20, -12, -4)):
            s.line([P(ou, -18), P(ou - 10, -32)], 3.0, seed + 'cr' + str(i), color=EMU_DARK)
        emu_eye(s, P(0, -4), expr, seed + 'e', r=8 * k)
        if expr == 'smug':
            s.blob(P(-4, 10), (6 * k, 3.5 * k), (226, 150, 160), blur=3, alpha=140)
    if helmet:
        hc = np.array([cx, cy - 22 * k])
        dome = [(hc[0] - 38 * k, hc[1] + 8 * k), (hc[0] - 30 * k, hc[1] - 14 * k), (hc[0], hc[1] - 24 * k), (hc[0] + 30 * k, hc[1] - 14 * k), (hc[0] + 38 * k, hc[1] + 8 * k), (hc[0] + 46 * k, hc[1] + 14 * k), (hc[0] - 46 * k, hc[1] + 14 * k)]
        s.shape(dome, (96, 104, 70), seed + 'helm', strength=0.25, cell=24)


def feather_mass(s, center, rx, ry, rot, seed, color=EMU_BODY):
    """Shaggy painted feather body: lumpy silhouette plus hair strokes."""
    cx, cy = center
    r = pk.rng(seed)
    pts = []
    for a in np.linspace(0, 2 * math.pi, 22, endpoint=False):
        jitter = 1 + r.uniform(-0.06, 0.08)
        x = math.cos(a) * rx * jitter
        y = math.sin(a) * ry * jitter
        cr, sr = math.cos(rot), math.sin(rot)
        pts.append((cx + x * cr - y * sr, cy + x * sr + y * cr))
    path, m = s.shape(pts, color, seed + 'b', strength=0.22, cell=30, tex=0.08, wob=1.6)
    # feather hair strokes, darker and lighter
    for i in range(int(rx * ry / 260)):
        a = r.uniform(0, 2 * math.pi)
        rr = math.sqrt(r.uniform(0.05, 0.95))
        x = cx + math.cos(a) * rx * rr * 0.92
        y = cy + math.sin(a) * ry * rr * 0.9
        ln = r.uniform(10, 22)
        ang = math.radians(r.uniform(70, 120) + (rot * 57) * 0.5)
        col = EMU_DARK if r.random() < 0.6 else (124, 108, 96)
        s.line([(x, y), (x + math.cos(ang) * ln * 0.35, y + math.sin(ang) * ln * 0.5), (x + math.cos(ang) * ln * 0.2 + 3, y + math.sin(ang) * ln)], 2.2, seed + 'f' + str(i), color=col, pressure=0.4)
    return path


def emu_sprite(pose, expr, seed='emu'):
    s = Sprite(-170, -600, 260, 40)
    hip = (0, -205)
    if pose == 'sit':
        hip = (0, -120)
    if pose in ('stand', 'look', 'tankless'):
        body_c, rot = (-10, -268), math.radians(-8)
        neck = [(48, -300), (70, -360), (60, -410), (74, -446)]
        head_c, head_ang, front = (86, -486), 8, pose == 'look'
    elif pose == 'peck':
        body_c, rot = (-14, -262), math.radians(12)
        neck = [(56, -276), (100, -250), (128, -190), (140, -130)]
        head_c, head_ang, front = (150, -96), 70, False
    elif pose == 'run':
        body_c, rot = (-16, -262), math.radians(14)
        neck = [(60, -288), (104, -322), (130, -360), (142, -384)]
        head_c, head_ang, front = (162, -404), -6, False
    elif pose == 'sit':
        body_c, rot = (-10, -150), math.radians(-6)
        neck = [(46, -190), (62, -250), (56, -300), (68, -336)]
        head_c, head_ang, front = (74, -374), 8, True
    # tail fluff behind
    feather_mass(s, (body_c[0] - 80, body_c[1] + 6), 46, 52, rot - 0.4, seed + 'tail', color=EMU_DARK)
    # neck: skin tube with feathered collar
    path = pk.catmull(neck, samples=10)
    s.line(path, 26, seed + 'neckO', color=pk.INK, smooth=False, taper=False, pressure=0.05)
    s.line(path, 20.5, seed + 'neckF', color=EMU_SKIN, smooth=False, taper=False, pressure=0.05)
    s.line(path[: len(path) // 2], 9, seed + 'neckS', color=(110, 126, 158), smooth=False, taper=False, pressure=0.1)
    feather_mass(s, body_c, 104, 72, rot, seed + 'body')
    # collar of feathers where neck enters body
    nc = neck[0]
    for i in range(9):
        a = math.radians(-120 + i * 26)
        s.line([(nc[0] - 6 + math.cos(a) * 6, nc[1] + math.sin(a) * 6), (nc[0] - 6 + math.cos(a) * 26, nc[1] + 10 + math.sin(a) * 22)], 2.6, seed + 'col' + str(i), color=EMU_DARK, pressure=0.4)
    emu_head(s, head_c, head_ang, expr, seed + pose + expr, front=front, scale=1.65)
    s.anchors = {'hip': hip, 'head': head_c, 'ground': (0, 0)}
    return s


# ------------------------------------------------------------------ gun
def lewis_gun(name='lewis', mount='tripod'):
    s = Sprite(-260, -260, 280, 80)
    OL = (78, 82, 66)
    # tripod / bipod legs first
    if mount == 'tripod':
        for i, (a, b) in enumerate([((-10, -70), (-90, 60)), ((-6, -70), (40, 64)), ((-8, -70), (-24, 70))]):
            s.line([a, b], 5.5, f'leg{i}', color=(64, 60, 52), smooth=False, taper=False)
            s.blob(b, (7, 4), (54, 48, 44))
    elif mount == 'post':
        s.shape([(-14, -66), (6, -66), (10, 80), (-18, 80)], (82, 70, 58), 'post', smooth=False)
    elif mount == 'none':
        pass
    elif mount == 'bipod':
        for i, b in enumerate([(130, 40), (160, 36)]):
            s.line([(150, -96), b], 4.5, f'bp{i}', color=(64, 60, 52), smooth=False, taper=False)
    # stock (wood)
    s.shape([(-240, -96), (-120, -112), (-104, -92), (-120, -78), (-236, -60)], (150, 96, 58), 'stock', strength=0.25)
    s.line([(-220, -84), (-130, -96)], 1.4, 'grain', color=(110, 70, 44))
    # receiver + grip
    s.shape([(-130, -122), (-20, -126), (-14, -84), (-128, -80)], (70, 72, 62), 'recv', smooth=False, strength=0.2)
    s.shape([(-84, -84), (-60, -84), (-66, -40), (-92, -42)], (120, 80, 52), 'grip', strength=0.2)
    s.line([(-58, -84), (-50, -64), (-66, -62)], 2.2, 'guard')
    # cooling shroud (fat barrel) with fins
    s.shape([(-20, -132), (190, -122), (196, -100), (190, -78), (-20, -72)], OL, 'shroud', strength=0.22, cell=30)
    for x in range(-4, 186, 16):
        s.line([(x, -126 + x * 0.04), (x, -76 - x * 0.01)], 1.3, f'fin{x}', color=(56, 58, 48), smooth=False, taper=False, pressure=0.1)
    s.shape([(190, -108), (256, -104), (256, -94), (190, -92)], (60, 60, 54), 'muzzle', smooth=False)
    s.blob((258, -99), (5, 7), (36, 32, 30))
    # pan magazine on top
    s.shape([(-108, -146), (-20, -152), (-10, -136), (-20, -124), (-108, -122), (-118, -134)], (90, 92, 80), 'pan', strength=0.2)
    for x in range(-100, -20, 12):
        s.line([(x, -148), (x + 2, -126)], 1.2, f'pan{x}', color=(58, 60, 52), smooth=False, taper=False, pressure=0.1)
    s.blob((-64, -136), (9, 5), (130, 128, 110))
    s.anchors = {'grip': (-78, -64), 'stock': (-170, -88), 'barrel_mid': (80, -102), 'muzzle': (258, -99), 'mount': (-8, -70), 'pan': (-64, -136)}
    return s


def big_bush():
    s = Sprite(-300, -260, 300, 40)
    r = pk.rng('bigbush')
    for i in range(16):
        a = r.uniform(0, math.pi)
        cx = math.cos(a) * r.uniform(60, 240)
        cy = -math.sin(a) * r.uniform(20, 150) + 10
        rr = r.uniform(48, 80)
        col = pk.mix((112, 132, 92), (78, 96, 70), r.uniform(0, 0.6))
        s.shape([(cx + rr * math.cos(b) * (1 + r.uniform(-0.1, 0.1)), cy + rr * 0.75 * math.sin(b)) for b in np.linspace(0, 6.28, 12, endpoint=False)], col, f'bb{i}', strength=0.28, cell=30, tex=0.1)
    for i in range(30):
        x, y = r.uniform(-240, 240), r.uniform(-180, 0)
        s.line([(x, y), (x + r.uniform(-8, 8), y - r.uniform(10, 20))], 2.2, f'bl{i}', color=(66, 84, 60))
    return s


def crate(label='.303'):
    s = Sprite(-80, -100, 80, 4)
    s.shape([(-72, -92), (72, -92), (72, 0), (-72, 0)], (168, 120, 72), 'crate' + label, smooth=False, strength=0.2, cell=30, tex=0.08)
    for y in (-62, -31):
        s.line([(-70, y), (70, y + 1)], 1.6, f'pl{y}', color=(110, 74, 44), smooth=False, taper=False, pressure=0.2)
    for x in (-62, 62):
        s.shape([(x - 7, -90), (x + 7, -90), (x + 7, -2), (x - 7, -2)], (140, 96, 56), f'ba{x}', w=0.7, smooth=False)
    d = ImageDraw.Draw(s.img)
    f = ImageFont.truetype(FONT, int(26 * s.d))
    tw = d.textlength(label, font=f)
    d.text((s.p((0, -46))[0] - tw / 2, s.p((0, -64))[1]), label, font=f, fill=(58, 40, 30, 220))
    s.anchors = {'base': (0, 0)}
    return s


def truck():
    s = Sprite(-330, -250, 360, 30)
    RED = (150, 58, 46)
    # flatbed + rails
    s.shape([(-320, -96), (60, -96), (60, -68), (-320, -68)], (126, 86, 56), 'bed', smooth=False, strength=0.2)
    for x in range(-312, 60, 40):
        s.line([(x, -96), (x, -150)], 3.2, f'rail{x}', color=(110, 74, 46), smooth=False, taper=False)
    s.shape([(-320, -156), (56, -156), (56, -144), (-320, -144)], (140, 96, 60), 'toprail', w=0.8, smooth=False)
    # chassis
    s.shape([(-300, -70), (330, -70), (330, -54), (-300, -54)], (54, 46, 42), 'chassis', smooth=False)
    # cab
    s.shape([(60, -60), (60, -196), (80, -214), (164, -214), (186, -150), (190, -60)], RED, 'cab', strength=0.22)
    s.shape([(84, -196), (150, -196), (168, -150), (84, -150)], (88, 110, 120), 'win', w=0.8, smooth=False, strength=0.3)
    s.line([(92, -190), (110, -160)], 2.5, 'glint', color=(200, 220, 226), smooth=False, alpha=180)
    # hood + grille
    s.shape([(186, -150), (300, -140), (320, -124), (322, -64), (186, -62)], RED, 'hood', strength=0.22)
    for x in range(204, 296, 16):
        s.line([(x, -136), (x, -84)], 1.2, f'louv{x}', color=(110, 40, 34), smooth=False, taper=False, pressure=0.1)
    s.shape([(316, -130), (334, -128), (334, -64), (318, -64)], (90, 86, 80), 'grille', w=0.8, smooth=False)
    s.blob((326, -118), (12, 12), (236, 224, 170))
    # mudguards
    for cx in (-200, 250):
        s.shape([(cx - 66, -58), (cx - 50, -100), (cx, -112), (cx + 50, -100), (cx + 66, -58)], (60, 50, 46), f'guard{cx}', strength=0.2)
    s.anchors = {'wheel_back': (-200, -46), 'wheel_front': (250, -46), 'bed_top': (-130, -96), 'gun_post': (-60, -96), 'ground': (0, 0)}
    return s


def wheel():
    s = Sprite(-50, -50, 50, 50)
    s.shape([(46 * math.cos(a), 46 * math.sin(a)) for a in np.linspace(0, 6.28, 16, endpoint=False)], (40, 36, 36), 'tyre', strength=0.15)
    s.shape([(24 * math.cos(a), 24 * math.sin(a)) for a in np.linspace(0, 6.28, 12, endpoint=False)], (176, 160, 130), 'hub', w=0.8)
    for i in range(6):
        a = i * math.pi / 3
        s.line([(6 * math.cos(a), 6 * math.sin(a)), (22 * math.cos(a), 22 * math.sin(a))], 2.4, f'sp{i}', smooth=False, taper=False)
    s.blob((0, 0), (6, 6), (60, 50, 46))
    return s


def tank():
    s = Sprite(-280, -300, 300, 20)
    OL = (104, 110, 74)
    s.shape([(-260, -40), (-210, -170), (230, -170), (280, -40), (230, 0), (-210, 0)], (64, 58, 50), 'tracks', strength=0.2)
    for i in range(10):
        x = -200 + i * 46
        s.shape([(x + 20 * math.cos(a), -40 + 20 * math.sin(a)) for a in np.linspace(0, 6.28, 10, endpoint=False)], (96, 90, 78), f'rw{i}', w=0.7)
    for i in range(22):
        x = -246 + i * 24
        s.line([(x, -4), (x + 6, 2)], 2.5, f'tr{i}', smooth=False, taper=False)
    s.shape([(-200, -160), (220, -160), (240, -64), (-220, -64)], OL, 'hull', strength=0.24, cell=40)
    for x in range(-180, 220, 40):
        s.blob((x, -150), (4, 4), (60, 62, 44))
        s.blob((x, -74), (4, 4), (60, 62, 44))
    s.shape([(-80, -160), (-60, -224), (90, -224), (110, -160)], pk.mix(OL, (255, 255, 255), 0.06), 'turret', strength=0.24)
    s.shape([(100, -206), (250, -200), (250, -186), (104, -184)], (70, 74, 52), 'cannon', smooth=False)
    s.shape([(-30, -232), (40, -232), (40, -222), (-30, -222)], (60, 62, 44), 'hatch', smooth=False)
    # painted emu roundel on the hull
    s.blob((-110, -112), (26, 26), (232, 224, 200))
    s.blob((-110, -112), (16, 16), (196, 60, 50))
    s.anchors = {'hatch': (6, -232), 'muzzle': (252, -193), 'ground': (0, 0)}
    return s


def sacks():
    s = Sprite(-200, -230, 200, 8)
    r = pk.rng('sacks')
    rows = [(-150, 0), (-50, 0), (50, 0), (150, 0), (-100, -86), (0, -86), (100, -86), (-50, -170), (50, -170)]
    for i, (x, y) in enumerate(rows):
        pts = [(x - 52, y - 4), (x - 48, y - 70), (x - 28, y - 84), (x + 28, y - 84), (x + 48, y - 70), (x + 52, y - 4), (x, y + 2)]
        s.shape(pts, pk.mix((206, 176, 120), (180, 148, 96), r.random()), f'sack{i}', strength=0.22, cell=24, tex=0.1)
        s.line([(x - 30, y - 70), (x + 30, y - 72)], 1.6, f'tie{i}', color=(120, 92, 60))
    d = ImageDraw.Draw(s.img)
    f = ImageFont.truetype(FONT, int(15 * s.d))
    for x, y in [(-150, 0), (50, 0), (0, -86)]:
        tw = d.textlength('WHEAT', font=f)
        d.text((s.p((x, 0))[0] - tw / 2, s.p((0, y - 48))[1]), 'WHEAT', font=f, fill=(120, 70, 44, 200))
    s.anchors = {'top': (0, -254), 'ground': (0, 0)}
    return s


def desk():
    s = Sprite(-330, -250, 330, 230)
    s.shape([(-320, -120), (320, -120), (330, -86), (-330, -86)], (150, 100, 62), 'top', strength=0.2, smooth=False, cell=40)
    s.shape([(-320, -86), (320, -86), (312, 230), (-312, 230)], (122, 80, 50), 'front', strength=0.25, smooth=False, cell=40)
    for y in (-20, 60, 140):
        s.shape([(-280, y), (-120, y), (-120, y + 56), (-280, y + 56)], (136, 92, 58), f'dr{y}', w=0.8, smooth=False)
        s.blob((-200, y + 28), (8, 5), (210, 176, 90))
    s.line([(-30, -80), (-26, 220)], 2, 'seam', color=(92, 60, 38), smooth=False)
    # typewriter
    s.shape([(140, -120), (150, -178), (280, -178), (292, -120)], (52, 52, 54), 'tw', strength=0.25, smooth=False)
    s.shape([(166, -178), (264, -178), (258, -200), (172, -200)], (34, 34, 36), 'twr', smooth=False)
    s.shape([(184, -236), (246, -236), (246, -198), (184, -198)], (246, 240, 226), 'twp', w=0.7, smooth=False)
    for y in (-226, -216, -206):
        s.line([(192, y), (236, y)], 1.0, f'twl{y}', color=(80, 74, 70), smooth=False, taper=False)
    for i in range(3):
        for j in range(8):
            s.blob((160 + j * 15 + i * 4, -150 + i * 10), (4, 3), (230, 222, 200))
    # mug + papers
    s.shape([(-280, -120), (-180, -126), (-170, -116), (-270, -110)], (240, 236, 222), 'papers', w=0.7)
    s.shape([(-130, -120), (-128, -160), (-96, -160), (-94, -120)], (220, 222, 214), 'mug', w=0.8, smooth=False)
    s.anchors = {'write': (20, -126), 'paper': (20, -128)}
    return s


def report_paper():
    s = Sprite(-60, -40, 60, 40)
    s.shape([(-56, -36), (56, -34), (54, 36), (-54, 34)], (246, 240, 224), 'rep', w=0.8, smooth=False, strength=0.06)
    for i, y in enumerate((-22, -12, -2, 8, 18)):
        s.line([(-44, y), (40 - (i % 2) * 18, y)], 1.4, f'rl{i}', color=(90, 80, 84), smooth=False, taper=False, pressure=0.4)
    s.blob((30, 22), (12, 6), (196, 60, 50), alpha=170)
    return s


def sign_50():
    s = Sprite(-80, -300, 80, 8)
    s.shape([(-6, -200), (6, -200), (7, 4), (-7, 4)], (120, 90, 62), 'pole', smooth=False)
    s.shape([(64 * math.cos(a), -230 + 64 * math.sin(a)) for a in np.linspace(0, 6.28, 20, endpoint=False)], (196, 56, 48), 'ring')
    s.shape([(50 * math.cos(a), -230 + 50 * math.sin(a)) for a in np.linspace(0, 6.28, 20, endpoint=False)], (246, 242, 232), 'face', w=0.6, strength=0.05)
    d = ImageDraw.Draw(s.img)
    f = ImageFont.truetype(FONT, int(40 * s.d))
    f2 = ImageFont.truetype(FONT, int(14 * s.d))
    for txt, fo, y in (('50', f, -262), ('km/h', f2, -206)):
        tw = d.textlength(txt, font=fo)
        d.text((s.p((0, 0))[0] - tw / 2, s.p((0, y))[1]), txt, font=fo, fill=(40, 30, 30, 255))
    return s


def text_card(text, color=(250, 226, 120), name=None, size=46):
    s = Sprite(-170, -70, 170, 70)
    pts = []
    r = pk.rng(text)
    for i, a in enumerate(np.linspace(0, 6.28, 22, endpoint=False)):
        rr = (1.0 if i % 2 == 0 else 0.78) * (1 + r.uniform(-0.05, 0.05))
        pts.append((150 * rr * math.cos(a), 56 * rr * math.sin(a)))
    s.shape(pts, color, 'burst' + text, smooth=False, strength=0.15)
    d = ImageDraw.Draw(s.img)
    f = ImageFont.truetype(FONT, int(size * s.d))
    tw = d.textlength(text, font=f)
    bb = d.textbbox((0, 0), text, font=f)
    x, y = s.p((0, 0))
    d.text((x - tw / 2, y - (bb[3] + bb[1]) / 2), text, font=f, fill=(46, 32, 34, 255), stroke_width=0)
    return s


def feather():
    s = Sprite(-30, -60, 30, 60)
    s.shape([(0, -54), (14, -30), (12, 10), (0, 50), (-12, 10), (-14, -30)], (92, 78, 70), 'fe', w=0.6, strength=0.2)
    s.line([(0, -50), (0, 54)], 1.4, 'quill', color=(60, 48, 44))
    return s


def puff(name, color, seed):
    s = Sprite(-80, -80, 80, 80)
    r = pk.rng(seed)
    for i in range(6):
        a = i / 6 * 6.28
        c = (math.cos(a) * 30 + r.uniform(-6, 6), math.sin(a) * 24 + r.uniform(-6, 6))
        rr = r.uniform(26, 36)
        s.shape([(c[0] + rr * math.cos(b), c[1] + rr * math.sin(b)) for b in np.linspace(0, 6.28, 10, endpoint=False)], color, seed + str(i), w=0.6, strength=0.2, ink_color=pk.mix(color, (60, 40, 40), 0.45))
    return s


def main():
    meta = {}
    for pose in ('stand', 'look', 'peck', 'run', 'sit'):
        for expr in ('smug', 'deadpan', 'shock', 'proud'):
            if pose == 'look' and expr == 'shock':
                continue
            sp = emu_sprite(pose, expr)
            meta[f'emu-{pose}-{expr}'] = sp.save(f'emu-{pose}-{expr}')
    # tank emu: head + helmet poking out of hatch
    s = Sprite(-80, -120, 120, 40)
    path = pk.catmull([(0, 30), (8, -20), (20, -50)], samples=10)
    s.line(path, 22, 'tnk', smooth=False, taper=False, pressure=0.05)
    s.line(path, 16.5, 'tnkf', color=EMU_SKIN, smooth=False, taper=False, pressure=0.05)
    emu_head(s, (26, -66), 4, 'smug', 'tankemu', helmet=True)
    meta['emu-tank-head'] = s.save('emu-tank-head', {'anchors': {'neck_base': (0, 30)}})
    for nm, fn in [('lewis-plain', lambda: lewis_gun(mount='none')), ('bush-big', big_bush), ('lewis-tripod', lambda: lewis_gun(mount='tripod')), ('lewis-post', lambda: lewis_gun(mount='post')), ('lewis-bipod', lambda: lewis_gun(mount='bipod')),
                   ('crate', crate), ('truck', truck), ('wheel', wheel), ('tank', tank), ('sacks', sacks), ('desk', desk), ('report', report_paper),
                   ('sign-50', sign_50), ('feather', feather)]:
        sp = fn()
        meta[nm] = sp.save(nm)
    meta['card-click'] = text_card('CLICK').save('card-click')
    meta['card-10000'] = text_card('10,000', color=(246, 214, 110), size=50).save('card-10000')
    meta['card-1932'] = text_card('1932', color=(246, 214, 110), size=56).save('card-1932')
    meta['card-ping'] = text_card('PING!', color=(236, 236, 226), size=50).save('card-ping')
    meta['puff-dust'] = puff('puff-dust', (214, 168, 120), 'dust').save('puff-dust')
    meta['puff-smoke'] = puff('puff-smoke', (200, 196, 190), 'smoke').save('puff-smoke')
    (ART / 'props.json').write_text(json.dumps(meta, indent=1) + '\n')
    print('props', len(meta))


if __name__ == '__main__':
    main()
