#!/usr/bin/env python3
"""Paint and fit the Emu War cast as b6-puppet/1 binding-version-2 packages.

Every raster is drawn here from code (tools/paintkit.py). The sleeve outlets,
sockets, cuffs and neck mounts are derived from the same geometry used to
paint the garments, so fitting follows the actual painted art.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paintkit as pk  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
S = 3  # image pixels per local unit
HEAD_C = np.array([0.0, -298.0])
HEAD_R = (95.0, 80.0)
NECK = (0.0, -222.0)
INK_W_LOCAL = 3.3  # contour weight in local units (Sample 1 heavier irregular ink)
ARM_INK = 4.6
HAND_R = 9.0
LENGTHS = [60, 58]

HEAD_BOX = (-150, -455, 160, -205)   # local rect of head sprite
BODY_BOX = (-125, -265, 125, -92)    # local rect of body sprite


def to_img(box, p):
    return ((np.asarray(p, float) - [box[0], box[1]]) * S)


def img_to_local(box):
    return [[1 / S, 0, box[0]], [0, 1 / S, box[1]], [0, 0, 1]]


def canvas(box):
    return Image.new('RGBA', (int((box[2] - box[0]) * S), int((box[3] - box[1]) * S)), (0, 0, 0, 0))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unit(a):
    r = math.radians(a)
    return np.array([math.cos(r), math.sin(r)])


# ---------------------------------------------------------------- heads

def head_shape_points(view):
    cx, cy = HEAD_C
    rx, ry = HEAD_R
    pts = []
    for a in np.linspace(0, 2 * math.pi, 18, endpoint=False):
        x = math.cos(a) * rx
        y = math.sin(a) * ry
        # slightly fuller jaw on the lower half, flatter crown: Sample-1 egg
        if y > 0:
            x *= 1.02
            y *= 1.04
        else:
            y *= 0.97
        if view == 'three_quarter' and x > 0:
            x *= 1.04
        pts.append((cx + x, cy + y))
    return pts


def draw_eye(img, box, c, kind, look=(0, 0), small=1.0, lid_tilt=0.0, seed=0):
    cx, cy = c
    w = INK_W_LOCAL * S
    P = lambda x, y: tuple(to_img(box, (cx + x, cy + y)))
    if kind in ('shock', 'panic'):
        r = 15 * small
        pk.blob(img, P(0, 0), (r * S, r * 1.1 * S), (255, 255, 255))
        ring = pk.catmull([(cx + r * math.cos(a), cy + r * 1.1 * math.sin(a)) for a in np.linspace(0, 6.28, 12, endpoint=False)], closed=True)
        pk.ink_line(img, to_img(box, ring), w * 0.9, str(seed) + 'ring', closed=True, taper=False, pressure=0.2)
        pk.blob(img, P(look[0] * 4, look[1] * 4), (4.2 * small * S, 4.6 * small * S), (25, 18, 20))
        return
    r = 9.5 * small
    pk.blob(img, P(look[0] * 3, 2 + look[1] * 2), (r * S, r * 1.05 * S), (28, 20, 22))
    pk.blob(img, P(look[0] * 3 - 3, -1 + look[1] * 2), (2.2 * S, 2.2 * S), (255, 255, 255), alpha=200)
    # lid: cover the top of the pupil with face colour, then the heavy lid line
    lid_y = {'smug': -1.5, 'deadpan': 1.5, 'angry': -1, 'grin': -2, 'sleepy': 3}.get(kind, -1.5)
    ang = math.radians(lid_tilt)
    L = 17 * small
    a = np.array([cx - L * math.cos(ang), cy + lid_y - L * math.sin(ang)])
    b = np.array([cx + L * math.cos(ang), cy + lid_y + L * math.sin(ang)])
    nrm = np.array([math.sin(ang), -math.cos(ang)])
    cover = [a, b, b + nrm * 16, a + nrm * 16]
    m = pk.mask_from(img.size, [tuple(to_img(box, q)) for q in cover])
    face = Image.new('RGBA', img.size, pk.SKIN + (255,))
    img.paste(face, (0, 0), m)
    pk.stroke(img, to_img(box, [a, (a + b) / 2 + nrm * 1.2, b]), w * 1.25, str(seed) + 'lid', pressure=0.25)


def draw_brow(img, box, a, b, bend, seed, wmul=1.6):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mid = (a + b) / 2 + np.array([0, -bend])
    pk.stroke(img, to_img(box, [a, mid, b]), INK_W_LOCAL * S * wmul, seed, pressure=0.3)


def draw_mouth(img, box, c, kind, seed, wide=1.0):
    cx, cy = c
    w = INK_W_LOCAL * S
    if kind == 'smirk':
        pk.stroke(img, to_img(box, [(cx - 14 * wide, cy + 1), (cx + 2, cy + 3), (cx + 16 * wide, cy - 4)]), w, seed)
    elif kind == 'flat':
        pk.stroke(img, to_img(box, [(cx - 10 * wide, cy + 2), (cx + 10 * wide, cy + 1)]), w, seed, taper=True)
    elif kind == 'frown':
        pk.stroke(img, to_img(box, [(cx - 14 * wide, cy + 5), (cx, cy - 2), (cx + 14 * wide, cy + 5)]), w, seed)
    elif kind in ('grin', 'teeth'):
        top = [(cx - 22 * wide, cy - 4), (cx, cy - 1), (cx + 24 * wide, cy - 7)]
        bot = [(cx + 24 * wide, cy - 7), (cx + 10 * wide, cy + 9), (cx - 8 * wide, cy + 9), (cx - 22 * wide, cy - 4)]
        poly = pk.catmull(top + bot[1:], closed=True, samples=6)
        m = pk.mask_from(img.size, [tuple(to_img(box, q)) for q in poly])
        img.paste(Image.new('RGBA', img.size, (255, 255, 255, 255)), (0, 0), m)
        for x in (-8, 3, 13):
            pk.stroke(img, to_img(box, [(cx + x * wide, cy - 2), (cx + x * wide, cy + 3)]), w * 0.55, str(seed) + str(x), taper=False)
        pk.ink_line(img, to_img(box, poly), w, str(seed) + 'g', closed=True, taper=False, pressure=0.25)
    elif kind in ('open', 'scream'):
        rx, ry = (11, 14) if kind == 'open' else (17 * wide, 21)
        poly = [(cx + rx * math.cos(a), cy + 4 + ry * math.sin(a)) for a in np.linspace(0, 6.28, 14, endpoint=False)]
        path = pk.catmull(poly, closed=True)
        m = pk.mask_from(img.size, [tuple(to_img(box, q)) for q in path])
        img.paste(Image.new('RGBA', img.size, (70, 30, 34, 255)), (0, 0), m)
        pk.blob(img, tuple(to_img(box, (cx + 2, cy + 4 + ry * 0.55))), (rx * 0.6 * S, ry * 0.32 * S), (214, 98, 104))
        pk.ink_line(img, to_img(box, path), w, str(seed) + 'o', closed=True, taper=False, pressure=0.2)


def paint_head(spec, view, expr):
    box = HEAD_BOX
    img = canvas(box)
    seed = spec['id'] + view
    pts = head_shape_points(view)
    path = pk.wobble(pk.resample(pk.catmull(pts, closed=True, samples=8), 2), 0.8, seed, closed=True)
    ip = [tuple(to_img(box, q)) for q in path]
    m = pk.mask_from(img.size, ip)
    img.alpha_composite(pk.shaded_fill(img.size, m, pk.SKIN, seed + 'skin', light=(-0.5, -0.9), strength=0.05, tex=0.015, rim=0.04, rim_px=20, cell=90))
    # lavender underside / turned-away shadow, kept inside the head
    shadow = Image.new('RGBA', img.size, (0, 0, 0, 0))
    sx = 30 if view == 'front' else -10
    pk.blob(shadow, tuple(to_img(box, (HEAD_C[0] + sx, HEAD_C[1] + 84))), (110 * S, 34 * S), (212, 200, 230), blur=12 * S, alpha=150)
    sh = np.asarray(shadow).copy()
    sh[:, :, 3] = (sh[:, :, 3].astype(np.float32) * np.asarray(m, np.float32) / 255).astype(np.uint8)
    img.alpha_composite(Image.fromarray(sh, 'RGBA'))
    # hair under the hat / at the back
    hair = spec.get('hair')
    if hair:
        hp = spec['hair_pts'][view]
        _, hm = pk.painted_shape(img, [tuple(to_img(box, q)) for q in hp], hair, seed + 'hair', INK_W_LOCAL * S, cell=40, strength=0.3)
        # strand strokes and a glossy highlight
        c = np.mean(np.asarray(hp, float), axis=0)
        for j in range(4):
            a = np.asarray(hp[1], float) * (1 - j / 4) + np.asarray(hp[3], float) * (j / 4)
            pk.stroke(img, to_img(box, [a, (a + c) / 2 + [0, 6], c + [0, 18]]), INK_W_LOCAL * S * 0.4, seed + 'hs' + str(j), color=pk.mix(hair, (20, 10, 10), 0.45), pressure=0.4)
        pk.stroke(img, to_img(box, [np.asarray(hp[1], float) + [3, 6], c + [0, -2]]), INK_W_LOCAL * S * 0.6, seed + 'hg', color=pk.mix(hair, (255, 240, 220), 0.45), pressure=0.3, alpha=200)
    fx = 0 if view == 'front' else 30
    # blush
    blush = (238, 164, 170)
    cheeks = [(-58, -268, 15), (58, -268, 15)] if view == 'front' else [(76, -268, 12), (-10, -268, 14)]
    for x, y, r in cheeks:
        pk.blob(img, tuple(to_img(box, (x, y))), (r * S, r * 0.6 * S), blush, blur=5 * S, alpha=150)
        # Sample-style hatch marks inside the blush
        for j in range(3):
            hx = x - r * 0.45 + j * r * 0.42
            pk.stroke(img, to_img(box, [(hx, y + 3), (hx + 4, y - 4)]), INK_W_LOCAL * S * 0.32, seed + 'bh' + str(x) + str(j), color=(214, 112, 122), taper=True, pressure=0.2)
    # features
    if view == 'front':
        eyes = [(-34, -302), (34, -302)]
        mouth = (4, -252)
        smalls = [1, 1]
    else:
        eyes = [(6, -302), (62, -302)]
        mouth = (40, -252)
        smalls = [1.0, 0.86]
    E = spec['expr'][expr]
    eye_kind = E['eyes']
    look = E.get('look', (0.6, 0) if view == 'three_quarter' else (0, 0))
    tilts = E.get('tilt', (6, -6))
    for i, (c, sm) in enumerate(zip(eyes, smalls)):
        draw_eye(img, box, c, eye_kind, look=look, small=sm, lid_tilt=tilts[i] * (1 if i == 0 else 1), seed=seed + expr + str(i))
    brows = E.get('brows', 'smug')
    for i, c in enumerate(eyes):
        side = -1 if i == 0 else 1
        x, y = c
        if brows == 'smug':
            lift = 6 if i == 1 else 0
            draw_brow(img, box, (x - 15, y - 24 - lift), (x + 15, y - 27 - lift), 5, seed + 'b' + str(i))
        elif brows == 'flat':
            draw_brow(img, box, (x - 15, y - 22), (x + 15, y - 22), 1, seed + 'b' + str(i))
        elif brows == 'up':
            draw_brow(img, box, (x - 15, y - 34), (x + 15, y - 36), 9, seed + 'b' + str(i))
        elif brows == 'angry':
            inner = 1 if i == 0 else -1
            a = (x - 16, y - 30) if i == 0 else (x - 16, y - 18)
            b = (x + 16, y - 18) if i == 0 else (x + 16, y - 30)
            draw_brow(img, box, a, b, -2, seed + 'b' + str(i), 1.9)
        elif brows == 'worried':
            a = (x - 16, y - 24) if i == 0 else (x - 16, y - 33)
            b = (x + 16, y - 33) if i == 0 else (x + 16, y - 24)
            draw_brow(img, box, a, b, 3, seed + 'b' + str(i))
    draw_mouth(img, box, mouth, E['mouth'], seed + expr + 'm', E.get('wide', 1.0))
    if spec.get('moustache'):
        mx = mouth[0]
        for sgn in (-1, 1):
            pk.painted_shape(img, [tuple(to_img(box, q)) for q in [(mx, -266), (mx + sgn * 12, -270), (mx + sgn * 24, -264), (mx + sgn * 20, -259), (mx + sgn * 6, -261)]], spec['moustache'], seed + 'm' + str(sgn), INK_W_LOCAL * S * 0.8, wob=0.5, strength=0.1)
    if E.get('sweat'):
        x = 78 if view == 'front' else 88
        drop = [(x, -335), (x + 7, -318), (x, -311), (x - 7, -318)]
        pk.painted_shape(img, [tuple(to_img(box, q)) for q in drop], (170, 214, 238), seed + 'sw', INK_W_LOCAL * S * 0.7, strength=0.2)
    if spec.get('stubble'):
        r = pk.rng(seed + 'stub')
        for _ in range(28):
            x = mouth[0] + r.uniform(-34, 34)
            y = -242 + r.uniform(-8, 10)
            pk.blob(img, tuple(to_img(box, (x, y))), (1.1 * S, 1.1 * S), (120, 100, 98), alpha=150)
    # head contour drawn after features so its ink stays crisp on top
    pk.ink_line(img, np.array(ip), INK_W_LOCAL * S, seed + 'contour', closed=True, taper=False, pressure=0.32)
    hat = spec.get('hat')
    if hat:
        hat(img, box, view, seed)
    return img


def slouch_hat(color, band=(92, 70, 52), pinned=True):
    def draw(img, box, view, seed):
        off = 0 if view == 'front' else 16
        brim = [(-118 + off, -352), (-60 + off, -362), (0 + off, -364), (64 + off, -360), (122 + off, -350), (110 + off, -338), (40 + off, -344), (-40 + off, -344), (-110 + off, -338)]
        crown = [(-62 + off, -352), (-56 + off, -392), (-30 + off, -410), (0 + off, -404), (30 + off, -412), (58 + off, -392), (64 + off, -352)]
        if pinned:
            # brim turned up on the left side, the Australian slouch-hat signature
            up = [(-118 + off, -352), (-112 + off, -402), (-94 + off, -414), (-74 + off, -396), (-62 + off, -356)]
            pk.painted_shape(img, [tuple(to_img(box, q)) for q in up], pk.mix(color, (0, 0, 0), 0.12), seed + 'up', INK_W_LOCAL * S, strength=0.2)
            badge = [(-96 + off, -392), (-88 + off, -402), (-80 + off, -392), (-88 + off, -384)]
            pk.painted_shape(img, [tuple(to_img(box, q)) for q in badge], (226, 190, 98), seed + 'badge', INK_W_LOCAL * S * 0.7, strength=0.2, wob=0.3)
            brim = brim[2:]
            brim = [(-62 + off, -356)] + brim + [(-62 + off, -340)]
        pk.painted_shape(img, [tuple(to_img(box, q)) for q in crown], color, seed + 'crown', INK_W_LOCAL * S, strength=0.22, cell=40)
        pk.painted_shape(img, [tuple(to_img(box, q)) for q in brim], pk.mix(color, (255, 255, 255), 0.06), seed + 'brim', INK_W_LOCAL * S, strength=0.2, cell=40)
        bandp = [(-60 + off, -360), (62 + off, -360), (64 + off, -372), (-58 + off, -372)]
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in bandp], band, seed + 'band', INK_W_LOCAL * S * 0.7, wob=0.4)
        pk.stroke(img, to_img(box, [(-22 + off, -406), (-6 + off, -392), (4 + off, -404)]), INK_W_LOCAL * S * 0.8, seed + 'dent', pressure=0.2)
    return draw


def officer_cap(img, box, view, seed):
    off = 0 if view == 'front' else 16
    crown = [(-82 + off, -356), (-96 + off, -388), (-60 + off, -410), (0 + off, -414), (64 + off, -410), (100 + off, -388), (86 + off, -356)]
    pk.painted_shape(img, [tuple(to_img(box, q)) for q in crown], (150, 128, 82), seed + 'cap', INK_W_LOCAL * S, strength=0.22, cell=40)
    band = [(-84 + off, -372), (88 + off, -372), (86 + off, -352), (-82 + off, -352)]
    pk.poly_shape(img, [tuple(to_img(box, q)) for q in band], (122, 46, 40), seed + 'band', INK_W_LOCAL * S, wob=0.4)
    vx = 10 + off * 1.6
    visor = [(-62 + vx, -354), (62 + vx, -354), (70 + vx, -338), (0 + vx, -330), (-70 + vx, -338)]
    pk.painted_shape(img, [tuple(to_img(box, q)) for q in visor], (58, 40, 34), seed + 'visor', INK_W_LOCAL * S, strength=0.3)
    badge = [(0 + off * 1.3, -398), (9 + off * 1.3, -388), (0 + off * 1.3, -378), (-9 + off * 1.3, -388)]
    pk.painted_shape(img, [tuple(to_img(box, q)) for q in badge], (230, 196, 100), seed + 'badge', INK_W_LOCAL * S * 0.7, strength=0.2, wob=0.3)


def straw_hat(img, box, view, seed):
    off = 0 if view == 'front' else 16
    brim = [(-132 + off, -350), (-70 + off, -364), (0 + off, -368), (70 + off, -364), (132 + off, -350), (100 + off, -336), (0 + off, -332), (-100 + off, -336)]
    crown = [(-64 + off, -352), (-60 + off, -396), (0 + off, -406), (62 + off, -396), (66 + off, -352)]
    pk.painted_shape(img, [tuple(to_img(box, q)) for q in brim], (222, 186, 108), seed + 'brim', INK_W_LOCAL * S, strength=0.2, cell=30, tex=0.1)
    pk.painted_shape(img, [tuple(to_img(box, q)) for q in crown], (214, 176, 98), seed + 'crown', INK_W_LOCAL * S, strength=0.22, cell=30, tex=0.1)
    bandp = [(-62 + off, -358), (64 + off, -358), (64 + off, -372), (-62 + off, -372)]
    pk.poly_shape(img, [tuple(to_img(box, q)) for q in bandp], (160, 58, 46), seed + 'band', INK_W_LOCAL * S * 0.7, wob=0.4)
    r = pk.rng(seed + 'weave')
    for _ in range(26):
        x = r.uniform(-110, 110) + off
        y = -350 + r.uniform(-8, 10)
        pk.stroke(img, to_img(box, [(x, y), (x + 8, y + 1.5)]), S * 0.9, str(x), color=(170, 130, 70), taper=True)


# ---------------------------------------------------------------- bodies

def sleeve_geometry(shoulder, angle, length, w0, w1):
    d = unit(angle)
    n = np.array([-d[1], d[0]])
    sh = np.asarray(shoulder, float)
    o = sh + d * length
    poly = [sh + n * w0, o + n * w1, o + n * w1 * 0.4 + d * 2.5, o - n * w1 * 0.4 + d * 2.5, o - n * w1, sh - n * w0]
    return dict(d=d, n=n, opening=o, poly=poly, outlet=[o + n * w1 * 0.92, o - n * w1 * 0.92])


def paint_body(spec, view):
    box = BODY_BOX
    img = canvas(box)
    seed = spec['id'] + view + 'body'
    col = spec['coat']
    W = INK_W_LOCAL * S
    if view == 'front':
        torso = [(-22, -252), (-60, -246), (-66, -214), (-68, -150), (-70, -104), (-30, -100), (0, -102), (30, -100), (70, -104), (68, -150), (66, -214), (60, -246), (22, -252)]
        sleeves = {'left': sleeve_geometry((-56, -236), 116, 58, 16, 11.5), 'right': sleeve_geometry((56, -236), 64, 58, 16, 11.5)}
        front_x = 0
    else:
        torso = [(-8, -252), (-50, -246), (-56, -212), (-56, -150), (-58, -104), (-20, -100), (20, -102), (56, -104), (60, -150), (58, -212), (48, -246), (18, -252)]
        sleeves = {'left': sleeve_geometry((-44, -238), 95, 62, 17, 11.5), 'right': sleeve_geometry((46, -240), 70, 54, 14, 10.5)}
        front_x = 18
    # far sleeve (three-quarter right) painted before torso, near after
    order = ['right'] if view == 'three_quarter' else []
    for side in order:
        g = sleeves[side]
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in g['poly']], pk.mix(col, (0, 0, 0), 0.12), seed + side, W, wob=0.6)
    pk.poly_shape(img, [tuple(to_img(box, q)) for q in torso], col, seed + 'torso', W, wob=0.7, strength=0.18, cell=70)
    # garment detail
    detail = spec.get('detail')
    if detail:
        detail(img, box, view, seed, front_x)
    for side in ['left', 'right']:
        if side in order:
            continue
        g = sleeves[side]
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in g['poly']], pk.mix(col, (255, 255, 255), 0.03), seed + side, W, wob=0.6, strength=0.24)
        # folds along the sleeve and a turned-back cuff band at the opening
        a = g['poly'][0] * 0.5 + g['poly'][5] * 0.5 + g['d'] * 12
        pk.stroke(img, to_img(box, [a, a + g['d'] * 20 + g['n'] * 4]), W * 0.55, seed + side + 'fold', pressure=0.35)
        pk.stroke(img, to_img(box, [a + g['n'] * 6 + g['d'] * 8, a + g['d'] * 26 + g['n'] * 8]), W * 0.4, seed + side + 'fold2', pressure=0.35)
        o, d_, n_ = g['opening'], g['d'], g['n']
        band = [o + n_ * 11.5 - d_ * 1, o - n_ * 11.5 - d_ * 1, o - n_ * 12.5 - d_ * 9, o + n_ * 12.5 - d_ * 9]
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in band], pk.mix(col, (40, 30, 20), 0.18), seed + side + 'cuffband', W * 0.7, wob=0.3, strength=0.2)
    # garment light: soft warm highlight on the lit shoulder, painted shadow under the arms
    pk.blob(img, tuple(to_img(box, (-30 + front_x, -228))), (26 * S, 14 * S), (255, 236, 190), blur=9 * S, alpha=70)
    # epaulettes on both shoulders
    for sx_ in (-1, 1):
        ex = sx_ * (44 if view == 'front' else 36) + (front_x * 0.3 if view != 'front' else 0)
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(ex - 12, -250), (ex + 12, -249), (ex + 13, -242), (ex - 12, -241)]], pk.mix(col, (60, 44, 30), 0.12), seed + 'ep' + str(sx_), W * 0.6, wob=0.3, strength=0.2)
        pk.blob(img, tuple(to_img(box, (ex + sx_ * 6, -245.5))), (2.6 * S, 2.6 * S), (214, 182, 96))
    # hem stitching
    for k in range(12):
        x = -62 + k * 11 + front_x * 0.2
        pk.stroke(img, to_img(box, [(x, -110), (x + 5, -110)]), W * 0.35, seed + 'hem' + str(k), taper=False, pressure=0.1)
    # collar / neck: painted white neck stub so the head mount lies on body paint
    neck = [(-17 + front_x * 0.4, -262), (17 + front_x * 0.4, -262), (18 + front_x * 0.4, -238), (-18 + front_x * 0.4, -238)]
    pk.poly_shape(img, [tuple(to_img(box, q)) for q in neck], pk.SKIN, seed + 'neck', W * 0.8, wob=0.3, strength=0.03, tex=0.01, outline=False)
    collar = spec.get('collar')
    if collar:
        collar(img, box, view, seed, front_x)
    return img, sleeves


def soldier_detail(belt=(116, 76, 48), pockets=True, bandolier=False, tabs=None):
    def draw(img, box, view, seed, fx):
        W = INK_W_LOCAL * S
        # buttoned placket
        pk.stroke(img, to_img(box, [(fx, -236), (fx + 1, -170), (fx, -104)]), W * 0.7, seed + 'placket', pressure=0.2)
        for y in (-222, -196, -170, -140):
            pk.blob(img, tuple(to_img(box, (fx + 5, y))), (3.4 * S, 3.4 * S), (214, 182, 96))
            pk.ink_line(img, to_img(box, [(fx + 5 + 3.4 * math.cos(a), y + 3.4 * math.sin(a)) for a in np.linspace(0, 6.28, 10)]), W * 0.4, seed + str(y), closed=True, taper=False, pressure=0.1)
        if pockets:
            for px in (-30, 34):
                x = px + fx * 0.7
                pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(x - 14, -214), (x + 14, -214), (x + 13, -190), (x - 13, -190)]], (0, 0, 0), seed + 'pk' + str(px), W * 0.6, wob=0.4, strength=0, tex=0, rim=0, outline=True) if False else None
                pk.stroke(img, to_img(box, [(x - 14, -214), (x + 14, -214), (x + 13, -190), (x - 13, -190), (x - 14, -214)]), W * 0.6, seed + 'pk' + str(px), smooth=False, pressure=0.2)
                pk.stroke(img, to_img(box, [(x - 14, -207), (x, -202), (x + 14, -207)]), W * 0.55, seed + 'fl' + str(px), pressure=0.2)
        # belt
        bp = [(-69, -142), (69 + fx * 0.1, -142), (69, -128), (-69, -128)]
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in bp], belt, seed + 'belt', W * 0.8, wob=0.4)
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(fx - 7, -144), (fx + 7, -144), (fx + 7, -126), (fx - 7, -126)]], (204, 172, 90), seed + 'buckle', W * 0.6, wob=0.2)
        if bandolier:
            pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(-56, -244), (-40, -248), (62, -150), (48, -144)]], (120, 82, 50), seed + 'band', W * 0.7, wob=0.4)
            for k in range(5):
                u = 0.18 + k * 0.15
                p = np.array([-48, -246]) * (1 - u) + np.array([55, -147]) * u
                pk.blob(img, tuple(to_img(box, p)), (3.6 * S, 4.6 * S), (204, 170, 86))
        if tabs:
            for x in (-14, 14):
                pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(x + fx * 0.4 - 7, -246), (x + fx * 0.4 + 7, -246), (x + fx * 0.4 + 6, -232), (x + fx * 0.4 - 6, -232)]], tabs, seed + 'tab' + str(x), W * 0.5, wob=0.2)
    return draw


def officer_detail(img, box, view, seed, fx):
    soldier_detail(belt=(98, 58, 38), pockets=True, tabs=(170, 50, 44))(img, box, view, seed, fx)
    W = INK_W_LOCAL * S
    # Sam Browne cross strap
    pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(30 + fx * 0.3, -250), (44 + fx * 0.3, -246), (-58, -140), (-70, -142)]], (98, 58, 38), seed + 'strap', W * 0.7, wob=0.3)
    # ribbon bar
    for i, c in enumerate([(196, 60, 52), (230, 196, 92), (70, 96, 160)]):
        x = -40 + fx * 0.6 + i * 8
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(x, -226), (x + 8, -226), (x + 8, -219), (x, -219)]], c, seed + 'rib' + str(i), W * 0.35, wob=0.1, strength=0.05)


def farmer_detail(img, box, view, seed, fx):
    W = INK_W_LOCAL * S
    for sx in (-28, 28):
        x = sx + fx * 0.6
        pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(x - 6, -246), (x + 6, -246), (x + 8, -104), (x - 4, -104)]], (120, 74, 48), seed + 'sus' + str(sx), W * 0.6, wob=0.4)
        pk.blob(img, tuple(to_img(box, (x + 1, -150))), (4 * S, 4 * S), (214, 182, 96))
    # patched elbow / pocket
    pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(-56, -190), (-38, -190), (-38, -170), (-56, -170)]], (156, 118, 82), seed + 'patch', W * 0.5, wob=0.6)
    for y in (-224, -200, -176, -152, -128):
        pk.blob(img, tuple(to_img(box, (fx + 2, y))), (2.8 * S, 2.8 * S), (238, 230, 214))
    pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(-70, -112), (70, -112), (70, -100), (-70, -100)]], (110, 84, 60), seed + 'trouser', W * 0.6, wob=0.4)


def neckerchief(color):
    def draw(img, box, view, seed, fx):
        W = INK_W_LOCAL * S
        x = fx * 0.4
        pk.painted_shape(img, [tuple(to_img(box, q)) for q in [(x - 24, -252), (x + 24, -252), (x + 10, -226), (x, -214), (x - 10, -226)]], color, seed + 'kerch', W * 0.8, strength=0.2)
    return draw


def tunic_collar(color):
    def draw(img, box, view, seed, fx):
        W = INK_W_LOCAL * S
        x = fx * 0.4
        for sgn in (-1, 1):
            pk.poly_shape(img, [tuple(to_img(box, q)) for q in [(x, -238), (x + sgn * 20, -252), (x + sgn * 30, -246), (x + sgn * 10, -224)]], color, seed + 'col' + str(sgn), W * 0.8, wob=0.3)
    return draw


# ---------------------------------------------------------------- fitting

def arm_entry(view, side, g, cuff_rel, cuff_sha):
    d, o = g['d'], g['opening']
    socket = o - d * 5.0
    ang = math.degrees(math.atan2(d[1], d[0]))
    if view == 'front':
        if side == 'left':
            pole, rng_, poses = 1, [ang - 86, ang + 86], {'rest': [100, 6], 'reach': [165, 22], 'offer': [196, 14], 'receive': [76, 28], 'retract': [112, 40]}
        else:
            pole, rng_, poses = -1, [ang - 86, ang + 86], {'rest': [80, 6], 'reach': [15, 22], 'offer': [-16, 14], 'receive': [104, 28], 'retract': [68, 40]}
        layer, depth = 'front', 'near'
    else:
        if side == 'left':  # near arm of a figure facing screen-right
            pole, rng_, poses = 1, [ang - 86, ang + 86], {'rest': [96, 6], 'reach': [22, 12], 'offer': [16, 46], 'receive': [38, 48], 'retract': [70, 30]}
            layer, depth = 'front', 'near'
        else:
            pole, rng_, poses = 1, [ang - 86, ang + 86], {'rest': [84, 6], 'reach': [4, 12], 'offer': [2, 48], 'receive': [26, 48], 'retract': [60, 30]}
            layer, depth = 'back', 'far'
    return {
        'socket': socket.tolist(), 'exit_normal': d.tolist(), 'exit_center': o.tolist(),
        'outlet_segment': [p.tolist() for p in g['outlet']], 'cuff_depth': 5,
        'lengths': LENGTHS, 'pole': pole, 'upper_angle_range_deg': rng_, 'elbow_bend_range_deg': [3, 125],
        'max_ik_offset': 95, 'ink_width': ARM_INK, 'hand_radius': HAND_R, 'depth': depth, 'layer': layer,
        'ink_path': {'mode': 'continuous', 'sag': 5},
        'cuff': {'path': cuff_rel, 'sha256': cuff_sha, 'image_to_local': img_to_local(BODY_BOX)},
        'poses': poses,
    }


def cuff_mask(body_img, g):
    d, n, o = g['d'], g['n'], g['opening']
    poly = [o + n * 13 + d * 3, o - n * 13 + d * 3, o - n * 14 - d * 14, o + n * 14 - d * 14]
    m = np.asarray(pk.mask_from(body_img.size, [tuple(to_img(BODY_BOX, q)) for q in poly]), np.float32)
    a = np.asarray(body_img)[:, :, 3].astype(np.float32)
    c = np.minimum(m, a)
    c[c <= 40] = 0
    return Image.fromarray(c.astype(np.uint8), 'L')


def build(spec):
    out = BASE / 'characters' / spec['id']
    out.mkdir(parents=True, exist_ok=True)
    views = {}
    for view in spec['views']:
        vd = out / view
        vd.mkdir(exist_ok=True)
        body, sleeves = paint_body(spec, view)
        body = pk.downsample(body, 1)
        body.save(vd / 'body.png')
        heads = {}
        for expr in spec['expr']:
            im = paint_head(spec, view, expr)
            name = 'head.png' if expr == spec['default'] else f'head-{expr}.png'
            im.save(vd / name)
            heads[expr] = name
        arms = {}
        for side in ('left', 'right'):
            cm = cuff_mask(body, sleeves[side])
            cm.save(vd / f'cuff-{side}.png')
            rel = f'{view}/cuff-{side}.png'
            arms[side] = arm_entry(view, side, sleeves[side], rel, sha(vd / f'cuff-{side}.png'))
        hip = 18 if view == 'front' else 15
        legs = {
            'left': {'hip': [-hip, -104], 'ankle': [-hip - 2, -9], 'ink_width': ARM_INK, 'foot_size': [17, 8], 'foot_forward': 1, 'plant_y': 0},
            'right': {'hip': [hip, -104], 'ankle': [hip + 3, -9], 'ink_width': ARM_INK, 'foot_size': [17, 8], 'foot_forward': 1, 'plant_y': 0},
        }
        sprites = {
            'body': {'path': f'{view}/body.png', 'sha256': sha(vd / 'body.png'), 'image_to_local': img_to_local(BODY_BOX)},
            'head': {'path': f'{view}/head.png', 'sha256': sha(vd / 'head.png'), 'image_to_local': img_to_local(HEAD_BOX)},
            'heads': {e: {'path': f'{view}/{n}', 'sha256': sha(vd / n), 'image_to_local': img_to_local(HEAD_BOX)} for e, n in heads.items() if e != spec['default']},
        }
        fx = 0 if view == 'front' else 18 * 0.4
        views[view] = {
            'facing': 'forward' if view == 'front' else 'three_quarter_screen_right',
            'sprites': sprites, 'arms': arms, 'legs': legs, 'ink_color': '#3a2a2a',
            'arm_depth_order': ['left', 'right'] if view == 'front' else ['right', 'left'],
            'head_anchor': [fx, NECK[1]],
            'neck_attachment': {'mount_polygon': [[fx - 13, -244], [fx + 13, -244], [fx + 13, -232], [fx - 13, -232]], 'min_overlap_fraction': 0.8, 'min_overlap_thickness': 4.0},
            'metadata': {'head': {'head_center': HEAD_C.tolist(), 'head_width': HEAD_R[0] * 2}, 'limb_weight': {'arm_ink_local': ARM_INK, 'hand_radius_local': HAND_R, 'head_width_local': HEAD_R[0] * 2, 'ratio_ink_to_head': ARM_INK / (HEAD_R[0] * 2), 'sample1_measure': 'Sample 1 portrait t=1.0s: head ~245px wide, arm stroke ~6px, hand radius ~12px (ratio ~0.025 / 0.049)'}},
        }
    pkg = {
        'schema': 'b6-puppet/1', 'binding_version': 2, 'character_id': spec['id'], 'display_name': spec['name'],
        'coordinate_system': {'feet_origin': [0, 0], 'x': 'right', 'y': 'down', 'units': 'local painted stage pixels', 'body_origin': 'fixed pelvis with separately world-planted ankles'},
        'views': views,
        'style': {'reference': 'B6 Sample1 Eiffel V44 portrait', 'limbs': f'{ARM_INK} local continuous ink, {HAND_R} hand radius at {HEAD_R[0]*2:.0f} head width'},
        'provenance': {'method': 'Painted entirely from code in tools/build_characters.py with tools/paintkit.py; no bundled reference/test/example raster read', 'new_ai_image_calls': 0, 'paid_calls': 0},
        'required_views': spec['views'],
    }
    (out / 'package.json').write_text(json.dumps(pkg, indent=1) + '\n')
    return out


EXPR_BASE = {
    'smug': {'eyes': 'smug', 'brows': 'smug', 'mouth': 'smirk'},
    'deadpan': {'eyes': 'deadpan', 'brows': 'flat', 'mouth': 'flat', 'tilt': (0, 0)},
    'shock': {'eyes': 'shock', 'brows': 'up', 'mouth': 'open'},
    'grin': {'eyes': 'grin', 'brows': 'smug', 'mouth': 'grin', 'tilt': (8, -8)},
    'panic': {'eyes': 'panic', 'brows': 'worried', 'mouth': 'scream', 'sweat': True},
    'angry': {'eyes': 'angry', 'brows': 'angry', 'mouth': 'teeth', 'tilt': (-14, 14), 'wide': 0.9},
    'serious': {'eyes': 'deadpan', 'brows': 'angry', 'mouth': 'flat', 'tilt': (-6, 6)},
}

KHAKI = (168, 146, 98)
CAST = [
    dict(id='major', name='Major Meredith', views=['front', 'three_quarter'], coat=(150, 130, 86), detail=officer_detail,
         collar=tunic_collar((140, 120, 78)), hat=officer_cap, moustache=(96, 64, 46), default='smug',
         hair=(96, 64, 46), hair_pts={'front': [(-92, -320), (-86, -352), (-60, -360), (-70, -330), (-90, -300)], 'three_quarter': [(-90, -318), (-84, -352), (-50, -360), (-66, -326), (-88, -296)]},
         expr={k: EXPR_BASE[k] for k in ('smug', 'serious', 'shock', 'grin', 'deadpan')}),
    dict(id='gunner', name='Gunner (Lewis gun)', views=['front', 'three_quarter'], coat=KHAKI, detail=soldier_detail(bandolier=True),
         collar=tunic_collar((156, 134, 88)), hat=slouch_hat((150, 122, 82)), default='smug',
         hair=(70, 48, 38), hair_pts={'front': [(92, -322), (88, -352), (64, -360), (74, -330), (92, -300)], 'three_quarter': [(-90, -318), (-84, -352), (-50, -360), (-66, -326), (-88, -296)]},
         expr={k: EXPR_BASE[k] for k in ('smug', 'grin', 'shock', 'panic', 'deadpan')}),
    dict(id='loader', name='Loader (second soldier)', views=['front'], coat=(160, 140, 96), detail=soldier_detail(),
         collar=tunic_collar((150, 128, 86)), hat=slouch_hat((142, 118, 84), pinned=False), default='smug', stubble=False,
         hair=(196, 112, 56), hair_pts={'front': [(-92, -322), (-88, -352), (-64, -360), (-74, -330), (-92, -300)]},
         expr={k: EXPR_BASE[k] for k in ('smug', 'deadpan', 'shock')}),
    dict(id='farmer', name='Wheat farmer', views=['front'], coat=(86, 118, 158), detail=farmer_detail,
         collar=neckerchief((186, 60, 50)), hat=straw_hat, default='angry', stubble=True,
         hair=(120, 90, 64), hair_pts={'front': [(-92, -322), (-88, -352), (-64, -360), (-74, -330), (-92, -300)]},
         expr={k: EXPR_BASE[k] for k in ('angry', 'deadpan', 'smug')}),
]


def main():
    reg = []
    for spec in CAST:
        build(spec)
        reg.append({'id': spec['id'], 'package': f"characters/{spec['id']}", 'views': spec['views']})
    (BASE / 'characters.json').write_text(json.dumps({'schema': 'b6-character-registry/1', 'actors': reg, 'rigid_cast': []}, indent=2) + '\n')
    print('built', [s['id'] for s in CAST])


if __name__ == '__main__':
    main()
