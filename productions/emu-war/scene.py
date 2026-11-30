"""The Great Emu War (1932) — native 9:16 B6 scene.

Every person is a registered painted puppet rendered by the trusted runtime;
emus, vehicles, guns and sets are code-painted art composited here. The shot
table below matches formats/portrait.json. All screen math is authored at the
native 720x1280 and multiplied by the viewport factor for drafts.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('emu_scene_lib', _here / 'scene_lib.py')
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

NW, NH = 720, 1280
FPS = 30
PUP = {}
PROPS = 'art/props.json'
SETS = None


def sets():
    global SETS
    if SETS is None:
        SETS = L.meta('art/sets.json')
    return SETS


def pm(name):
    return L.meta(PROPS)[name]


def anchor(name, key):
    return pm(name)['anchors'][key]


# ------------------------------------------------------------ puppets

def place(x, y, s, rot=0.0, flip=False):
    c, sn = math.cos(rot), math.sin(rot)
    sx = -s if flip else s
    return np.array([[sx * c, -s * sn, x], [sx * sn, s * c, y], [0, 0, 1.0]])


def local_pt(M, p):
    return (M @ np.r_[p, 1.0])[:2]


def actor(ctx, aid, view, M, i, first, action='rest', phase=1.0, arms=None, targets=None, head=None, nod=0.0):
    rt = ctx.puppet_runtime
    p = PUP.get(aid)
    if p is None:
        p = rt.Puppet(ctx.character_packages[aid], view, aid)
        PUP[aid] = p
    if p.view_id != view:
        p.set_view(view, allow_cut=True)
    default = {'gunner': 'smug', 'major': 'smug', 'loader': 'smug', 'farmer': 'angry'}[aid]
    variant = None if head in (None, default) else head
    return p.pose(action=action, phase=float(min(1, max(0, phase))), placement=M, wrist_targets=targets or {},
                  arm_actions=arms or {}, head_variant=variant, head_angle_deg=float(nod), frame_index=i, allow_cut=first)


def fk_wrist(ctx, aid, view, side, action, phase=1.0):
    rt = ctx.puppet_runtime
    arm = ctx.character_packages[aid].views[view].arms[side]
    return rt.forward_kinematics(arm, rt.PoseLibrary.sample(arm, action, phase))[2]


def gun_from_hands(rear, front, name='lewis-plain'):
    """Similarity placing the gun's grip at `rear` and barrel at `front`."""
    g = np.asarray(anchor(name, 'grip'), float) + [2, -6]
    b = np.asarray(anchor(name, 'barrel_mid'), float) + [0, 14]
    v_p = b - g
    v_s = np.asarray(front, float) - np.asarray(rear, float)
    scale = np.linalg.norm(v_s) / np.linalg.norm(v_p)
    rot = math.atan2(v_s[1], v_s[0]) - math.atan2(v_p[1], v_p[0])
    return dict(x=rear[0], y=rear[1], scale=scale, rot=rot, anchor=tuple(g))


def draw_gun(dst, K, g, name='lewis-plain', recoil=0.0, opacity=1.0):
    dx = -recoil * math.cos(g['rot'])
    dy = -recoil * math.sin(g['rot'])
    L.sprite(dst, f'art/{name}.png', pm(name), g['x'] + dx, g['y'] + dy, g['scale'], K, rot=g['rot'], anchor=g['anchor'], opacity=opacity)


def gun_point(g, key, name='lewis-plain'):
    return L.prop_point(anchor(name, key), g['x'], g['y'], g['scale'], g['rot'], anchor=g['anchor'])


def card(dst, K, name, x, y, lt, t_in, s=1.0, t_out=None):
    if lt < t_in or (t_out is not None and lt > t_out + 0.15):
        return
    u = (lt - t_in) / 0.22
    k = L.overshoot(u) if u < 1 else 1.0
    if t_out is not None and lt > t_out:
        k *= max(0.0, 1 - (lt - t_out) / 0.15)
    if k <= 0.01:
        return
    wob = math.sin(lt * 9) * 0.03
    L.sprite(dst, f'art/{name}.png', pm(name), x, y, s * k, K, rot=wob)


def shake(lt, events, amp=7.0, dur=0.22):
    dx = dy = 0.0
    for te in events:
        u = (lt - te) / dur
        if 0 <= u < 1:
            a = amp * (1 - u) ** 2
            dx += a * math.sin(lt * 97 + te * 13)
            dy += a * math.cos(lt * 83 + te * 7)
    return dx, dy


def Kmat(k, zoom=1.0, pivot=(NW / 2, NH / 2), dx=0.0, dy=0.0):
    Z = np.array([[zoom, 0, (1 - zoom) * pivot[0] + dx], [0, zoom, (1 - zoom) * pivot[1] + dy], [0, 0, 1.0]])
    return np.diag([k, k, 1.0]) @ Z


def cam_layers(dst, K, setname, layers, cam, ref=None, xshift=0.0, tile=False):
    m = sets()[setname]
    for nm, par in layers:
        info = m[nm]
        L.layer(dst, f'art/{setname}-{nm}.png' if nm not in ('sky', 'land', 'mid', 'ground', 'fg') else f'art/{setname}-{nm}.png', info['density'], cam, K,
                parallax=par, ref=ref, xshift=xshift * par, tile_w=info['world_size'][0] if tile else None)


def W2S(cam, p):
    cx, cy, z = cam
    return np.array([NW / 2 + z * (p[0] - cx), NH / 2 + z * (p[1] - cy)])


# ------------------------------------------------------------ emu crowd helpers

def depth_scale(y, hz, yref, sref):
    return max(0.05, sref * (y - hz) / (yref - hz))


def emu_world(dst, K, cam, x, y, s_world, **kw):
    p = W2S(cam, (x, y))
    L.draw_emu(dst, p[0], p[1], s_world * cam[2], K, **kw)


def rnd(seed):
    return np.random.default_rng(seed)


# ============================================================ shots
# Each shot returns (bg, fg_or_None, actors). lt = time since shot start.

def s01_hook(ctx, t, lt, i, first, k):
    cam = tuple(L.keys(lt, [(0, (1000, 1160, 1.0)), (3.48, (1010, 1150, 1.08))]))
    sx, sy = shake(lt, [0.02], 5)
    K = Kmat(k, dx=sx, dy=sy)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'field', [('sky', 0.35), ('land', 1.0)], cam, ref=(1000, 1150))
    s = 1.55 * cam[2]
    feet = W2S(cam, (935, 1640))
    lean = math.radians(-2.0) * L.ease((lt - 1.4) / 0.4) + math.radians(1.2) * math.sin(lt * 2.4)
    M = place(feet[0], feet[1], s, rot=lean)
    # gun on tripod to his right; hand pats the pan magazine
    gs = 0.6 * s
    pan_local = np.array([150.0, -125.0])
    gx, gy = local_pt(place(feet[0], feet[1], s), pan_local)
    gun_origin = (gx + 64 * gs, feet[1] - 65 * gs)
    L.ellipse(bg, (feet[0] + 150 * s, feet[1] + 4), (190 * s, 16 * s), (120, 60, 40), K, alpha=0.25, blur=6)
    L.sprite(bg, 'art/lewis-tripod.png', pm('lewis-tripod'), gun_origin[0], gun_origin[1], gs, K)
    pan = L.prop_point(anchor('lewis-tripod', 'pan'), gun_origin[0], gun_origin[1], gs)
    reach = L.ease((lt - 0.9) / 0.45)
    pat = 0.0
    if lt > 1.5:
        pat = -abs(math.sin((lt - 1.5) * math.pi * 2.6)) * 10 * s / 1.28 if lt < 2.7 else 0.0
    tgt = {}
    arms = {'left': {'action': 'rest', 'phase': 1.0}}
    if lt >= 0.9:
        nominal = local_pt(M, fk_wrist(ctx, 'gunner', 'front', 'right', 'reach', reach))
        target = pan + np.array([0, -10 * s / 1.28 + pat])
        tgt['right'] = (K @ np.r_[nominal + (target - nominal) * reach, 1])[:2].tolist()
        arms['right'] = {'action': 'reach', 'phase': reach}
    else:
        arms['right'] = {'action': 'rest', 'phase': 1.0}
    nod = 4 * math.sin(max(0, lt - 1.5) * 5) * (1 if 1.5 < lt < 2.4 else 0)
    head = 'grin' if lt > 1.2 else 'smug'
    a = actor(ctx, 'gunner', 'front', K @ M, i, first, action='rest', arms=arms, targets=tgt, head=head, nod=nod)
    fg = L.canvas(bg.shape[1::-1])
    card(fg, K, 'card-1932', 200, 220, lt, 0.12, 0.85, t_out=3.2)
    L.vignette(bg, K)
    return bg, fg, [a]


def s02_birds(ctx, t, lt, i, first, k):
    cam = tuple(L.keys(lt, [(0, (1000, 978, 0.8)), (1.61, (1000, 975, 0.84))]))
    K = Kmat(k)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'field', [('sky', 0.35), ('land', 1.0)], cam, ref=(1000, 975))
    r = rnd(2)
    rows = [(1400, [540, 760, 980, 1200, 1440]), (1480, [650, 870, 1110, 1340]), (1600, [770, 1240])]
    for y, xs in rows:
        for x in xs:
            s = depth_scale(y, 860, 1600, 0.95) * r.uniform(0.92, 1.05)
            ph = r.uniform(0, 6)
            blink = (lt * 1.3 + ph) % 3.0 < 0.12
            expr = 'deadpan' if (blink or r.random() < 0.4) else 'smug'
            L.ellipse(bg, W2S(cam, (x, y)), (70 * s * cam[2], 10 * s * cam[2]), (110, 56, 40), K, alpha=0.25, blur=4)
            emu_world(bg, K, cam, x + r.uniform(-20, 20), y, s, facing=1 if r.random() < 0.5 else -1, pose='look', expr=expr,
                      sprite_tilt=0.03 * math.sin(lt * 2 + ph))
    # the leader in front, centre: deadpan stare, then a slow head tilt
    tilt = -0.12 * L.ease((lt - 0.5) / 0.4)
    L.ellipse(bg, W2S(cam, (1000, 1660)), (90 * cam[2], 12 * cam[2]), (110, 56, 40), K, alpha=0.3, blur=5)
    emu_world(bg, K, cam, 1000, 1660, 1.12, facing=-1, pose='look', expr='smug' if lt > 0.55 else 'deadpan', sprite_tilt=tilt)
    L.vignette(bg, K)
    return bg, None, []


def s03_lost(ctx, t, lt, i, first, k):
    cam = tuple(L.keys(lt, [(0, (1000, 1080, 1.0)), (1.17, (1000, 1074, 1.04))]))
    K = Kmat(k)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'field', [('sky', 0.35), ('land', 1.0)], cam, ref=(1000, 1080))
    # an emu strolls past far behind him, unbothered
    ex = 1320 - lt * 120
    emu_world(bg, K, cam, ex, 1300, 0.42, facing=-1, pose='stand', expr='smug', gait='walk', phase=lt * 10.0)
    feet = W2S(cam, (1000, 1560))
    s = 2.3 * cam[2]
    droop = 7 * L.ease((lt - 0.45) / 0.35)
    M = place(feet[0], feet[1], s, rot=math.radians(1.5) * L.ease((lt - 0.45) / 0.35))
    head = 'shock' if lt < 0.45 else 'deadpan'
    a = actor(ctx, 'gunner', 'front', K @ M, i, first, action='rest', head=head, nod=droop)
    fg = L.canvas(bg.shape[1::-1])
    fy = -60 + lt * 520
    if fy < 640:
        L.sprite(fg, 'art/feather.png', pm('feather'), 470 + 40 * math.sin(lt * 5), fy, 0.9, K, rot=0.5 * math.sin(lt * 4))
    L.vignette(bg, K)
    return bg, fg, [a]


def s04_wheat(ctx, t, lt, i, first, k):
    cam = tuple(L.keys(lt, [(0, (1480, 1130, 1.0)), (2.6, (760, 1135, 1.0)), (3.27, (740, 1135, 1.0))]))
    K = Kmat(k)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'field', [('sky', 0.35), ('land', 1.0)], cam, ref=(1100, 1130))
    r = rnd(4)
    spots = []
    for _ in range(22):
        x = r.uniform(250, 1950)
        y = r.uniform(1240, 1640)
        if x < 860 and y > 1420:
            continue
        spots.append((y, x))
    for y, x in sorted(spots):
        s = depth_scale(y, 860, 1600, 0.78)
        ph = r.uniform(0, 6.28)
        f = r.uniform(2.0, 3.2)
        pose = 'peck' if r.random() < 0.75 else 'stand'
        expr = 'smug' if r.random() < 0.5 else 'deadpan'
        tilt = 0.12 * max(0, math.sin(lt * f * 6.28 + ph)) if pose == 'peck' else 0.03 * math.sin(lt * 3 + ph)
        L.ellipse(bg, W2S(cam, (x, y)), (70 * s * cam[2], 9 * s * cam[2]), (110, 56, 40), K, alpha=0.22, blur=4)
        emu_world(bg, K, cam, x, y, s, facing=1 if r.random() < 0.5 else -1, pose=pose, expr=expr, sprite_tilt=tilt)
        # wheat chaff flicks up on a peck
        if pose == 'peck' and math.sin(lt * f * 6.28 + ph) > 0.95:
            p = W2S(cam, (x + 120 * s, y - 20 * s))
            for j in range(3):
                L.strokes(bg, [[p + [j * 6 - 6, 0], p + [j * 9 - 9, -14 * s]]], 2.0 * s, (238, 200, 110), K, alpha=0.9)
    feet = W2S(cam, (560, 1640))
    s = 1.5
    up = L.ease((lt - 1.5) / 0.3)
    shakey = math.sin(lt * 26) * 0.08 if lt > 1.8 else 0.0
    ph = min(1.0, up * (0.92 + shakey))
    M = place(feet[0], feet[1], s, rot=math.radians(2.0) * math.sin(lt * 13) * up)
    arms = {'left': {'action': 'offer', 'phase': ph}, 'right': {'action': 'offer', 'phase': ph}} if lt > 1.5 else {}
    a = actor(ctx, 'farmer', 'front', K @ M, i, first, action='rest', arms=arms, head='angry', nod=3 * math.sin(lt * 13) * up)
    L.vignette(bg, K)
    return bg, None, [a]


def s05_army(ctx, t, lt, i, first, k):
    cam = tuple(L.keys(lt, [(0, (1000, 1244, 1.75)), (1.55, (1000, 1238, 1.7)), (2.15, (1000, 1145, 0.98)), (2.92, (1000, 1143, 0.97))]))
    K = Kmat(k)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'field', [('sky', 0.35), ('land', 1.0)], cam, ref=(1000, 1150))
    actors = []
    for aid, wx, sc, head, view in (('gunner', 660, 1.28, 'grin', 'front'), ('loader', 1340, 1.28, 'smug', 'front'), ('major', 1000, 1.36, None, 'front')):
        feet = W2S(cam, (wx, 1600))
        L.ellipse(bg, feet, (90 * sc * cam[2], 10 * sc * cam[2]), (110, 56, 40), K, alpha=0.25, blur=5)
        if aid == 'major':
            proud = L.ease((lt - 0.55) / 0.35)
            M = place(feet[0], feet[1], sc * cam[2], rot=math.radians(-2.5) * proud)
            ph = L.ease((lt - 0.5) / 0.4) * 0.55
            arms = {'left': {'action': 'rest', 'phase': 1.0}, 'right': {'action': 'reach', 'phase': ph}}
            hd = 'grin' if lt > 0.55 else 'smug'
            actors.append(actor(ctx, aid, view, K @ M, i, first, arms=arms, head=hd, nod=-5 * proud))
        else:
            hop = -12 * max(0, math.sin((lt - 1.84) * 9)) if 1.84 < lt < 2.2 else 0
            M = place(feet[0], feet[1] + hop * cam[2], sc * cam[2])
            nod = -4 * L.ease((lt - 1.9) / 0.3)
            actors.append(actor(ctx, aid, view, K @ M, i, first, head=head, nod=nod))
    L.vignette(bg, K)
    return bg, None, actors


def s06_ammo(ctx, t, lt, i, first, k):
    gun_land = [0.17, 0.5]
    crate_t = [1.45 + 0.17 * j for j in range(10)]
    cam = tuple(L.keys(lt, [(0, (1000, 1300, 1.3)), (1.4, (1000, 1300, 1.3)), (3.4, (1000, 1238, 1.22))]))
    sx, sy = shake(lt, gun_land + crate_t[::3], 6)
    K = Kmat(k, dx=sx, dy=sy)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'field', [('sky', 0.35), ('land', 1.0)], cam, ref=(1000, 1300))
    z = cam[2]
    pile = [(790, 1560), (930, 1560), (1070, 1560), (1210, 1560), (860, 1475), (1000, 1475), (1140, 1475), (930, 1390), (1070, 1390), (1000, 1305)]
    cs = 0.86
    for j, (x, y) in enumerate(pile):
        te = crate_t[j]
        if lt < te - 0.3:
            continue
        u = (lt - (te - 0.3)) / 0.3
        yy = y - (1 - L.ease_in(u)) * 900 if u < 1 else y - 8 * max(0, math.sin((lt - te) * 20)) * math.exp(-(lt - te) * 8)
        p = W2S(cam, (x, yy))
        L.sprite(bg, 'art/crate.png', pm('crate'), p[0], p[1], cs * z, K, rot=0.02 * ((j % 3) - 1))
    for j, (x, y) in enumerate([(880, 1650), (1130, 1690)]):
        te = gun_land[j]
        u = (lt - (te - 0.25)) / 0.25
        if u < 0:
            continue
        yy = y - (1 - L.ease_in(u)) * 900 if u < 1 else y - 10 * max(0, math.sin((lt - te) * 18)) * math.exp(-(lt - te) * 7)
        p = W2S(cam, (x, yy))
        L.ellipse(bg, W2S(cam, (x, y)), (150 * z, 14 * z), (110, 56, 40), K, alpha=0.3 * min(1, max(0, u)), blur=5)
        L.sprite(bg, 'art/lewis-tripod.png', pm('lewis-tripod'), p[0], p[1] - 65 * 0.62 * z, 0.62 * z, K, flip=(j == 1))
    fg = L.canvas(bg.shape[1::-1])
    cp = W2S(cam, (1000, 1150))
    card(fg, K, 'card-10000', cp[0], cp[1], lt, 3.05, 1.05)
    L.vignette(bg, K)
    return bg, fg, []


def s07_first(ctx, t, lt, i, first, k):
    fire = [0.42 + 0.09 * j for j in range(5)]
    cam = tuple(L.keys(lt, [(0, (700, 1180, 1.0)), (4.39, (740, 1172, 1.08))]))
    sx, sy = shake(lt, fire, 4, 0.12)
    K = Kmat(k, dx=sx, dy=sy)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'outback', [('sky', 0.15), ('mid', 0.55), ('ground', 1.0)], cam, ref=(700, 1180))
    r = rnd(7)
    groups = [(-0.6, -0.55), (-0.15, -0.95), (0.35, -0.9), (0.9, -0.4), (1.1, 0.05)]
    for j in range(30):
        x0 = r.uniform(860, 1130)
        y0 = r.uniform(1050, 1150)
        g = groups[j % 5]
        start = 1.1 + r.uniform(0, 0.35)
        run = max(0.0, lt - start)
        acc = run * run * 0.5 * 600 if run < 0.5 else 75 + (run - 0.5) * 600
        x = x0 + g[0] * acc
        y = max(905, y0 + g[1] * acc * 0.25)
        s = depth_scale(y, 900, 1600, 0.9)
        if run <= 0:
            pose, gait, ph, facing = ('peck' if j % 3 else 'stand'), 'stand', 0.0, (1 if j % 2 else -1)
            tilt = 0.1 * max(0, math.sin(lt * 7 + j)) if pose == 'peck' else 0
            expr = 'deadpan'
        else:
            pose, gait, facing = 'run', 'run', (1 if g[0] >= 0 else -1)
            omega = 16.0
            ph = run * omega + j
            tilt = 0
            expr = 'shock' if run < 0.6 else 'proud'
        emu_world(bg, K, cam, x, y, s, facing=facing, pose=pose, expr=expr, gait=gait, phase=ph, sprite_tilt=tilt)
    # gunner behind the gun, which rests on an ammo crate
    feet = W2S(cam, (525, 1640))
    s = 1.4 * cam[2]
    recoil = sum(6 * max(0, 1 - (lt - f) / 0.08) for f in fire if lt >= f)
    M = place(feet[0] - recoil * 0.5, feet[1], s)
    near = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'left', 'receive'))
    far = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'right', 'receive'))
    g = gun_from_hands(near, far)
    bip = gun_point(g, 'barrel_mid') + np.array([30 * s, 80 * s])
    L.sprite(bg, 'art/crate.png', pm('crate'), bip[0], bip[1] + 2, 0.95 * s, K)
    L.strokes(bg, [[gun_point(g, 'barrel_mid') + [40 * s, 4 * s], bip + [10 * s, -70 * s]]], 3.5 * s, (64, 60, 52), K)
    draw_gun(bg, K, g, recoil=recoil)
    for f in fire:
        L.muzzle_flash(bg, gun_point(g, 'muzzle'), s * 0.9, K, (lt - f) / 0.07, rot=g['rot'])
    if lt > fire[0]:
        for j in range(3):
            u = (lt - fire[0] - j * 0.12) / 1.4
            if 0 < u < 1:
                p = gun_point(g, 'muzzle') + np.array([30 + u * 60, -u * 90 - j * 10]) * s
                L.sprite(bg, 'art/puff-smoke.png', pm('puff-smoke'), p[0], p[1], s * (0.3 + 0.4 * u), K, opacity=0.8 * (1 - u))
    targets = {'left': (K @ np.r_[near, 1])[:2].tolist(), 'right': (K @ np.r_[far, 1])[:2].tolist()}
    head = 'grin' if lt < 2.2 else 'deadpan'
    a = actor(ctx, 'gunner', 'three_quarter', K @ M, i, first, action='receive', targets=targets, head=head)
    L.vignette(bg, K)
    return bg, None, [a]


def _dam_column(bg, K, cam, lt, t_abs, look=False):
    path = np.array([(1420, 960), (1180, 1020), (1010, 1080), (900, 1125)], float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    omega = 2 * math.pi * 1.5
    for j in range(15):
        dist = (t_abs - 20.24) * 105 - j * 72 + 260
        dist = min(dist, cum[-1] - 10 - (14 - j) * 4)
        if dist < 0:
            continue
        kseg = min(len(seg) - 1, int(np.searchsorted(cum, dist) - 1))
        kseg = max(0, kseg)
        u = (dist - cum[kseg]) / seg[kseg]
        p = path[kseg] + (path[kseg + 1] - path[kseg]) * u
        s = depth_scale(p[1], 820, 1500, 0.9)
        walking = dist < cum[-1] - 10 - (14 - j) * 4 - 1
        expr = 'smug' if j % 3 else 'deadpan'
        if look:
            emu_world(bg, K, cam, p[0], p[1], s, facing=-1, pose='look', expr='deadpan', gait='stand')
        else:
            emu_world(bg, K, cam, p[0], p[1], s, facing=-1, pose='stand', expr=expr, gait='walk' if walking else 'stand', phase=(t_abs * omega + j * 1.3))


def s08_ambush(ctx, t, lt, i, first, k):
    cam = tuple(L.keys(lt, [(0, (820, 1120, 1.0)), (3.82, (870, 1112, 1.04))]))
    K = Kmat(k)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'dam', [('sky', 0.3), ('land', 1.0)], cam, ref=(820, 1120))
    _dam_column(bg, K, cam, lt, t)
    s = 2.1
    M = place(150, 1312, s)
    near = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'left', 'receive'))
    far = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'right', 'receive'))
    g = gun_from_hands(near, far)
    head = 'smug' if lt < 2.4 else 'grin'
    targets = {'left': (K @ np.r_[near, 1])[:2].tolist(), 'right': (K @ np.r_[far, 1])[:2].tolist()}
    draw_gun(bg, K, g)
    fg = L.canvas(bg.shape[1::-1])
    L.sprite(fg, 'art/bush-big.png', pm('bush-big'), 200, 1385, 1.4, K)
    a = actor(ctx, 'gunner', 'three_quarter', K @ M, i, first, action='receive', targets=targets, head=head, nod=-3 * math.sin(lt * 1.5))
    L.vignette(bg, K)
    return bg, fg, [a]


def s09_perfect(ctx, t, lt, i, first, k):
    cam = (900, 1100, 1.35)
    K = Kmat(k, zoom=1.0 + 0.04 * lt)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'dam', [('sky', 0.3), ('land', 1.0)], cam, ref=(900, 1100))
    _dam_column(bg, K, cam, lt, t)
    M = place(360, 1450, 2.8)
    nod = -6 * math.sin(min(1.0, lt / 0.5) * math.pi)
    a = actor(ctx, 'gunner', 'front', K @ M, i, first, head='grin', nod=nod)
    fg = L.canvas(bg.shape[1::-1])
    if 0.35 < lt < 0.75:
        u = (lt - 0.35) / 0.4
        c = local_pt(M, (14, -246))
        sz = 26 * math.sin(u * math.pi)
        L.strokes(fg, [[c + [-sz, 0], c + [sz, 0]], [c + [0, -sz], c + [0, sz]]], 4, (255, 255, 240), K)
    return bg, fg, [a]


def s10_jam(ctx, t, lt, i, first, k):
    fire = [0.06, 0.16, 0.26]
    clicks = [0.5, 0.72]
    cam = (900, 1100, 1.5)
    sx, sy = shake(lt, fire, 5, 0.1)
    K = Kmat(k, zoom=1.0 + 0.05 * lt, dx=sx, dy=sy)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'dam', [('sky', 0.3), ('land', 1.0)], cam, ref=(900, 1100))
    _dam_column(bg, K, cam, lt, t, look=lt > 0.55)
    s = 2.3
    jig = sum(3 * math.sin((lt - c) * 60) * max(0, 1 - (lt - c) / 0.18) for c in clicks if lt >= c)
    recoil = sum(7 * max(0, 1 - (lt - f) / 0.08) for f in fire if lt >= f)
    M = place(140 - recoil * 0.4, 1345, s)
    near = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'left', 'receive')) + [0, jig]
    far = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'right', 'receive')) + [0, jig]
    g = gun_from_hands(near, far)
    draw_gun(bg, K, g, recoil=recoil)
    for f in fire:
        L.muzzle_flash(bg, gun_point(g, 'muzzle'), s * 0.8, K, (lt - f) / 0.07, rot=g['rot'])
    if lt > 0.55:
        u = (lt - 0.55) / 0.9
        if u < 1:
            p = gun_point(g, 'pan') + np.array([10, -40 - 80 * u])
            L.sprite(bg, 'art/puff-smoke.png', pm('puff-smoke'), p[0], p[1], 0.45 + 0.4 * u, K, opacity=0.85 * (1 - u))
    head = 'grin' if lt < 0.5 else ('shock' if lt < 1.0 else 'panic')
    targets = {'left': (K @ np.r_[near, 1])[:2].tolist(), 'right': (K @ np.r_[far, 1])[:2].tolist()}
    a = actor(ctx, 'gunner', 'three_quarter', K @ M, i, first, action='receive', targets=targets, head=head)
    fg = L.canvas(bg.shape[1::-1])
    card(fg, K, 'card-click', 470, 330, lt, clicks[0], 0.95)
    L.vignette(bg, K)
    return bg, fg, [a]


def _truck(bg, K, x, y, s, lt, flip=False, rot=0.0, dist=0.0):
    tm = pm('truck')
    L.sprite(bg, 'art/truck.png', tm, x, y, s, K, rot=rot, flip=flip)
    wm = pm('wheel')
    for key in ('wheel_back', 'wheel_front'):
        p = L.prop_point(tm['anchors'][key], x, y, s, rot, flip)
        ang = dist / (46 * s) * (-1 if flip else 1)
        L.sprite(bg, 'art/wheel.png', wm, p[0], p[1], s, K, rot=ang)


def _truck_point(key, x, y, s, rot=0.0, flip=False):
    return L.prop_point(pm('truck')['anchors'][key], x, y, s, rot, flip)


def s11_truck(ctx, t, lt, i, first, k):
    cam = tuple(L.keys(lt, [(0, (960, 1160, 1.0)), (2.32, (1000, 1158, 1.0))]))
    land = 0.95
    sx, sy = shake(lt, [land], 5)
    K = Kmat(k, dx=sx, dy=sy)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'outback', [('sky', 0.15), ('mid', 0.55), ('ground', 1.0)], cam, ref=(930, 1160))
    ts = 0.8
    tp = W2S(cam, (1180, 1480))
    L.ellipse(bg, tp + [10, 2], (330 * ts, 16 * ts), (110, 56, 40), K, alpha=0.3, blur=6)
    _truck(bg, K, tp[0], tp[1], ts, lt)
    bed = _truck_point('bed_top', tp[0], tp[1], ts)
    M = place(bed[0] - 40 * ts, bed[1], ts)
    near_h = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'left', 'receive'))
    far_h = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'right', 'receive'))
    g = gun_from_hands(near_h, far_h)
    drop = (1 - L.ease_in(min(1, max(0, (lt - 0.6) / 0.35)))) * 520
    g_draw = dict(g, y=g['y'] - drop)
    mount = gun_point(g, 'barrel_mid') + np.array([-60 * ts, 30 * ts])
    L.strokes(bg, [[mount, (mount[0], bed[1])]], 7 * ts, (82, 70, 58), K, outline=(2, (52, 36, 38)))
    draw_gun(bg, K, g_draw)
    grab = L.ease((lt - 1.05) / 0.35)
    if lt > 1.05:
        rest_n = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'left', 'receive', grab))
        rest_f = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'right', 'receive', grab))
        tn = rest_n + (near_h - rest_n) * grab
        tf = rest_f + (far_h - rest_f) * grab
        targets = {'left': (K @ np.r_[tn, 1])[:2].tolist(), 'right': (K @ np.r_[tf, 1])[:2].tolist()}
        a1 = actor(ctx, 'gunner', 'three_quarter', K @ M, i, first, action='receive', phase=grab, targets=targets, head='grin')
    else:
        a1 = actor(ctx, 'gunner', 'three_quarter', K @ M, i, first, action='rest', head='smug' if lt < 0.9 else 'shock')
    mf = W2S(cam, (770, 1700))
    L.ellipse(bg, mf, (100, 12), (110, 56, 40), K, alpha=0.3, blur=5)
    point = L.ease((lt - 0.2) / 0.4)
    Mm = place(mf[0], mf[1], 1.42)
    a2 = actor(ctx, 'major', 'front', K @ Mm, i, first, arms={'right': {'action': 'reach', 'phase': point}, 'left': {'action': 'rest', 'phase': 1.0}}, head='grin' if lt > 1.2 else 'smug', nod=-3 * point)
    L.vignette(bg, K)
    return bg, None, [a1, a2]


def s12_speed(ctx, t, lt, i, first, k):
    V = 1150.0
    cam = (700 + V * lt, 1160, 1.0)
    K = Kmat(k)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'outback', [('sky', 0.08), ('mid', 0.45), ('ground', 1.0)], cam, ref=(700, 1160), tile=True)
    # the sign is planted in the ground plane and passes by
    sp = W2S(cam, (700 + V * 1.05 + 260, 1470))
    L.sprite(bg, 'art/sign-50.png', pm('sign-50'), sp[0], sp[1], 1.35, K)
    s = 1.15
    ex = 330
    omega = V / (2 * 92 / math.pi * s)
    ph = lt * omega
    L.ellipse(bg, (ex + 20, 1182), (90 * s, 10 * s), (110, 56, 40), K, alpha=0.3, blur=5)
    for j in range(4):
        u = ((lt * 3.2 + j * 0.25) % 1.0)
        p = np.array([ex - 60 - u * 300, 1160 - u * 40])
        L.sprite(bg, 'art/puff-dust.png', pm('puff-dust'), p[0], p[1], 0.35 + 0.5 * u, K, opacity=0.8 * (1 - u))
    L.draw_emu(bg, ex, 1180, s, K, facing=1, pose='run', expr='proud' if lt < 1.4 else 'smug', gait='run', phase=ph)
    fg = L.canvas(bg.shape[1::-1])
    L.speed_lines(fg, lt, K, 200, 760, n=12, seed=12, alpha=0.55)
    L.speed_lines(fg, lt + 0.3, K, 1000, 1240, n=6, seed=13, alpha=0.45)
    return bg, fg, []


def s13_chase(ctx, t, lt, i, first, k):
    V = 950.0
    cam = (700 + V * lt, 1160, 1.0)
    fire = [1.85, 2.0, 2.15, 2.35]
    sx, sy = shake(lt, fire, 3, 0.1)
    K = Kmat(k, dx=sx, dy=sy)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'outback', [('sky', 0.08), ('mid', 0.45), ('ground', 1.0)], cam, ref=(700, 1160), tile=True)
    # emus pull away to the right
    for j, (x0, y0, s) in enumerate([(470, 1230, 0.62), (600, 1200, 0.55), (560, 1265, 0.68)]):
        x = x0 + lt * (150 + j * 30)
        omega = (V + 150 + j * 30) / (2 * 92 / math.pi * s)
        L.draw_emu(bg, x, y0, s, K, facing=1, pose='run', expr='smug', gait='run', phase=lt * omega + j * 2)
    ts = 0.72
    tx = 280 - lt * 45
    bump = abs(math.sin(lt * 2 * math.pi * 2.1)) * 10 + abs(math.sin(lt * 2 * math.pi * 3.3 + 1)) * 5
    rot = math.radians(2.4) * math.sin(lt * 2 * math.pi * 1.7) + math.radians(1.2) * math.sin(lt * 2 * math.pi * 4.1)
    ty = 1290 - bump
    for j in range(3):
        u = ((lt * 2.5 + j / 3) % 1.0)
        p = _truck_point('wheel_back', tx, ty, ts) + np.array([-40 - u * 220, -10 - u * 60])
        L.sprite(bg, 'art/puff-dust.png', pm('puff-dust'), p[0], p[1], 0.4 + 0.6 * u, K, opacity=0.75 * (1 - u))
    _truck(bg, K, tx, ty, ts, lt, rot=rot, dist=V * lt)
    bed = _truck_point('bed_top', tx, ty, ts, rot)
    M = place(bed[0] - 40 * ts, bed[1], ts, rot=rot)
    near = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'left', 'receive'))
    far = local_pt(M, fk_wrist(ctx, 'gunner', 'three_quarter', 'right', 'receive'))
    # "can't even aim": the barrel swings up while the truck bucks
    aim = math.radians(-14) * L.ease((lt - 1.7) / 0.3) + math.radians(6) * math.sin(lt * 9)
    far_r = near + np.array([[math.cos(aim), -math.sin(aim)], [math.sin(aim), math.cos(aim)]]) @ (far - near)
    g = gun_from_hands(near, far_r)
    mount = gun_point(g, 'barrel_mid') + np.array([-60 * ts, 30 * ts])
    L.strokes(bg, [[mount, _truck_point('gun_post', tx, ty, ts, rot)]], 7 * ts, (82, 70, 58), K, outline=(2, (52, 36, 38)))
    draw_gun(bg, K, g)
    for f in fire:
        L.muzzle_flash(bg, gun_point(g, 'muzzle'), 0.7, K, (lt - f) / 0.07, rot=g['rot'])
    targets = {'left': (K @ np.r_[near, 1])[:2].tolist(), 'right': (K @ np.r_[far_r, 1])[:2].tolist()}
    nod = 6 * math.sin(lt * 2 * math.pi * 2.6)
    a = actor(ctx, 'gunner', 'three_quarter', K @ M, i, first, action='receive', targets=targets, head='panic', nod=nod)
    fg = L.canvas(bg.shape[1::-1])
    L.speed_lines(fg, lt, K, 150, 560, n=8, seed=21, alpha=0.4, speed=2000)
    return bg, fg, [a]


def s14_retreat(ctx, t, lt, i, first, k):
    cam = (1000, 1160, 1.0)
    K = Kmat(k, zoom=1.0 + 0.03 * lt)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'outback', [('sky', 0.15), ('mid', 0.55), ('ground', 1.0)], cam, ref=(1000, 1160))
    u = L.ease_in(min(1.0, lt / 2.19)) * 0.6 + lt / 2.19 * 0.4
    wx = 1240 - 520 * u
    wy = 1520 - 470 * u
    ts = 0.82 - 0.42 * u
    tp = W2S(cam, (wx, wy))
    bob = abs(math.sin(lt * 14)) * 4 * ts
    for j in range(4):
        v = ((lt * 1.8 + j / 4) % 1.0)
        p = _truck_point('wheel_back', tp[0], tp[1], ts, flip=True) + np.array([40 + v * 160, -v * 90]) * (ts / 0.8)
        L.sprite(bg, 'art/puff-dust.png', pm('puff-dust'), p[0], p[1], (0.4 + 0.8 * v) * ts, K, opacity=0.7 * (1 - v))
    _truck(bg, K, tp[0], tp[1] - bob, ts, lt, flip=True, dist=lt * 400)
    bed = _truck_point('bed_top', tp[0], tp[1] - bob, ts, flip=True)
    M = place(bed[0] + 40 * ts, bed[1], ts, flip=True)
    a = actor(ctx, 'gunner', 'three_quarter', K @ M, i, first, action='rest', head='deadpan', nod=2 * math.sin(lt * 3))
    # an emu watches them go
    L.ellipse(bg, (575, 1262), (95, 12), (110, 56, 40), K, alpha=0.3, blur=5)
    L.draw_emu(bg, 560, 1260, 1.25, K, facing=-1, pose='look', expr='smug' if lt > 0.8 else 'deadpan', sprite_tilt=0.06 * math.sin(lt * 1.6))
    L.vignette(bg, K)
    return bg, None, [a]


def _desk_front():
    key = ('deskfront',)
    if key not in L._CACHE:
        src = L.image('art/desk.png')
        m = pm('desk')
        cut = int((-92 - m['box'][1]) * m['density'])
        arr = src.copy()
        arr[:cut] = 0
        L._CACHE[key] = arr
    return L._CACHE[key]


def s15_report(ctx, t, lt, i, first, k):
    K = Kmat(k, zoom=1.0 + 0.06 * L.ease(lt / 2.78), pivot=(360, 760))
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam = (600, 900, 1.0)
    cam_layers(bg, K, 'tent', [('land', 1.0)], cam, ref=cam[:2])
    s = 1.95
    M = place(330, 1330, s)
    dm = pm('desk')
    dx, dy = 360, 1004 + 120 * 1.05
    L.sprite(bg, 'art/desk.png', dm, dx, dy, 1.05, K)
    rp = np.array([470, 990])
    L.sprite(bg, 'art/report.png', pm('report'), rp[0], rp[1], 1.1, K, rot=-0.08)
    write = np.array([10 * math.sin(lt * 2 * math.pi * 3.2), 3 * math.sin(lt * 2 * math.pi * 6.4)]) * L.ease(lt / 0.3)
    tn = np.array([330, 992])
    tf = rp + np.array([10, -2]) + write
    targets = {'left': (K @ np.r_[tn, 1])[:2].tolist(), 'right': (K @ np.r_[tf, 1])[:2].tolist()}
    look_up = lt > 1.9
    a = actor(ctx, 'major', 'three_quarter', K @ M, i, first, action='receive', targets=targets,
              head='serious', nod=(6 if not look_up else -2) * 1.0)
    fg = L.canvas(bg.shape[1::-1])
    src = _desk_front()
    d = dm['density']
    A = np.array([[1 / d, 0, dm['box'][0]], [0, 1 / d, dm['box'][1]], [0, 0, 1]])
    R = np.array([[1.05, 0, dx], [0, 1.05, dy], [0, 0, 1]])
    L.blit(fg, src, (K @ R @ A)[:2])
    if lt < 1.0:
        L.strokes(fg, [[tf + [6, -6], tf + [26, -36]]], 4, (60, 44, 36), K)
    else:
        L.strokes(fg, [[tf + [6, -6], tf + [26, -36]]], 4, (60, 44, 36), K)
    L.vignette(bg, K, 0.25)
    return bg, fg, [a]


def s16_tank(ctx, t, lt, i, first, k):
    pings = [0.55, 0.85, 1.15, 1.6, 1.9]
    cam = tuple(L.keys(lt, [(0, (600, 1180, 1.0)), (2.54, (640, 1200, 1.1))]))
    sx, sy = shake(lt, pings, 3, 0.1)
    K = Kmat(k, dx=sx, dy=sy)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'battle', [('sky', 0.2), ('land', 1.0)], cam, ref=(600, 1180))
    tx = 440 + lt * 50
    p = W2S(cam, (tx, 1430 + 2 * math.sin(lt * 20)))
    s = 0.95 * cam[2]
    L.ellipse(bg, p + [0, 4], (290 * s, 18 * s), (60, 40, 32), K, alpha=0.35, blur=6)
    hatch = L.prop_point(anchor('tank', 'hatch'), p[0], p[1], s)
    hm = pm('emu-tank-head')
    L.sprite(bg, 'art/emu-tank-head.png', hm, hatch[0], hatch[1] + 6 * s, 1.25 * s, K, rot=0.05 * math.sin(lt * 2.2), anchor=(0, 30))
    L.sprite(bg, 'art/tank.png', pm('tank'), p[0], p[1], s, K)
    r = rnd(16)
    for pt in pings:
        u = (lt - pt) / 0.25
        if 0 <= u < 1:
            hp = p + np.array([r.uniform(-160, 160), r.uniform(-140, -70)]) * s
            for j in range(6):
                ang = r.uniform(-math.pi, 0)
                e = hp + np.array([math.cos(ang), math.sin(ang)]) * 40 * (0.4 + u)
                L.strokes(bg, [[hp, e]], 4 * (1 - u), (255, 230, 150), K, alpha=1 - u)
            L.ellipse(bg, hp, (14, 14), (255, 250, 220), K, alpha=1 - u, blur=3)
    fg = L.canvas(bg.shape[1::-1])
    card(fg, K, 'card-ping', 520, 330, lt, pings[0], 0.9, t_out=2.2)
    L.vignette(bg, K)
    return bg, fg, []


def s17_wheat(ctx, t, lt, i, first, k):
    cam = tuple(L.keys(lt, [(0, (600, 1180, 1.0)), (2.51, (600, 1150, 1.08))]))
    K = Kmat(k)
    bg = L.canvas((int(NW * k), int(NH * k)), (0, 0, 0, 255))
    cam_layers(bg, K, 'sunset', [('sky', 0.2), ('land', 1.0)], cam, ref=(600, 1180))
    p = W2S(cam, (600, 1560))
    s = 1.1 * cam[2]
    L.ellipse(bg, p + [0, 4], (230 * s, 18 * s), (90, 40, 30), K, alpha=0.35, blur=6)
    L.sprite(bg, 'art/sacks.png', pm('sacks'), p[0], p[1], s, K)
    top = L.prop_point(anchor('sacks', 'top'), p[0], p[1], s)
    chew = 0.04 * math.sin(lt * 9) if lt < 1.4 else 0
    L.draw_emu(bg, top[0] - 10, top[1] + 40 * s, 1.05 * s, K, facing=1, pose='sit', expr='proud' if lt < 1.25 else 'smug', sprite_tilt=chew)
    pk = L.ease((lt - 0.6) / 0.5)
    L.draw_emu(bg, 760 - 120 * pk + 200 * (1 - pk), 1330, 0.95, K, facing=-1, pose='look', expr='smug', sprite_tilt=-0.15)
    L.vignette(bg, K, 0.22)
    return bg, None, []


SHOTS = [
    ('s01', 0.00, 3.48, s01_hook), ('s02', 3.48, 5.09, s02_birds), ('s03', 5.09, 6.26, s03_lost),
    ('s04', 6.26, 9.53, s04_wheat), ('s05', 9.53, 12.45, s05_army), ('s06', 12.45, 15.85, s06_ammo),
    ('s07', 15.85, 20.24, s07_first), ('s08', 20.24, 24.06, s08_ambush), ('s09', 24.06, 25.09, s09_perfect),
    ('s10', 25.09, 26.57, s10_jam), ('s11', 26.57, 28.89, s11_truck), ('s12', 28.89, 31.41, s12_speed),
    ('s13', 31.41, 34.58, s13_chase), ('s14', 34.58, 36.77, s14_retreat), ('s15', 36.77, 39.55, s15_report),
    ('s16', 39.55, 42.09, s16_tank), ('s17', 42.09, 44.60, s17_wheat),
]


def render(t, ctx):
    view = ctx.viewport
    k = view.width / NW
    i = int(round(t * FPS))
    for sid, a, b, fn in SHOTS:
        if a - 1e-9 <= t < b or sid == SHOTS[-1][0]:
            break
    first = i == int(round(a * FPS))
    bg, fg, actors = fn(ctx, t, t - a, i, first, k)
    L.bloom(bg, None)
    bg8 = L.to_rgba8(bg)
    kwargs = {}
    if fg is not None:
        fg8 = L.to_rgba8(fg)
        kwargs = dict(foreground=fg8, foreground_occlusion_mask=fg8[:, :, 3].copy())
    return ctx.puppet_runtime.render_scene(view.size, actors, background=bg8, frame_index=i, **kwargs)


def frame(t, context):
    return render(t, context)


def draft_frame(t, context):
    return render(t, context)
