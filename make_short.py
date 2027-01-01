#!/usr/bin/env python3
"""Faceless Roblox Shorts generator.
Usage: python3 make_short.py script.json out.mp4
script.json: {"title": "...", "scenes": [{"text": "...", "type": "hook|retro|build|currency|oof|hardhat|outro|record|rule|removed|myth|truth|platform|event|evo|creator|cmd|outage|logo|pet|jail|town|horror|tower|disaster|generic", "badge": "FACT #1"}]}
record scenes also take "icon" (pizza|city|plant|trophy), "big" and "sub" headlines.
rule scenes take "icon" (speed|heal|gravity|void), "big" and "sub" headlines.
removed scenes take "icon" (guest|forum|club|server), "big" and "sub" headlines, and "stamp" (default REMOVED).
myth/truth scenes take "icon" (calendar|testacc|generator|shield), "big" and "sub" headlines, and optional "stamp".
platform scenes take "icon" (monitor|tablet|phone|console|gamepad), "big" (a year on the 2006-2023 timeline) and "sub".
event scenes take "icon" (egg|award|hatch|stock), "big" and "sub" headlines.
evo scenes take "icon" (r6|r15|rthro|face|camera), "big" and "sub" headlines.
creator scenes take "icon" (devex|cash|code|opensource|billion), "big" and "sub" headlines.
cmd scenes take "icon" (dance|wave|inventory|console), "cmd" (text typed into a chat bar), "big" and "sub" headlines.
outage scenes take "icon" (dark|clock|rumor|database|back), "big" and "sub" headlines, and optional "stamp".
pet scenes take "icon" (house|egg|visits|crown|crowd), "big" and "sub" headlines.
jail scenes take "icon" (bars|duo|chase|crowd|likes|visits), "big" and "sub" headlines.
town scenes take "icon" (house|car|crowd|sold|visits), "big" and "sub" headlines.
horror scenes take "icon" (door|visits|hotel|billion|mines), "big" and "sub" headlines.
tower scenes take "icon" (launch|fall|random|award|visits), "big" and "sub" headlines.
disaster scenes take "icon" (launch|island|storm|visits), "big" and "sub" headlines; visits also takes "count".
"""
import json, math, random, subprocess, sys, os
import numpy as np
import cairocffi as cairo
import soundfile as sf
from collections import namedtuple
Ext = namedtuple("Ext","x_bearing y_bearing width height x_advance y_advance")
from kokoro_onnx import Kokoro

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "DejaVu Sans"
VOICE = "am_adam"

PALETTES = {
    "hook": ((0.18, 0.05, 0.35), (0.02, 0.10, 0.30)),
    "retro": ((0.30, 0.18, 0.08), (0.10, 0.05, 0.02)),
    "build": ((0.20, 0.55, 0.95), (0.55, 0.85, 1.00)),
    "currency": ((0.02, 0.30, 0.15), (0.00, 0.08, 0.05)),
    "oof": ((0.55, 0.05, 0.10), (0.15, 0.00, 0.05)),
    "hardhat": ((0.95, 0.60, 0.10), (0.45, 0.15, 0.05)),
    "outro": ((0.10, 0.10, 0.25), (0.35, 0.05, 0.40)),
    "record": ((0.10, 0.12, 0.45), (0.30, 0.05, 0.35)),
    "rule": ((0.04, 0.32, 0.42), (0.10, 0.04, 0.30)),
    "removed": ((0.42, 0.10, 0.22), (0.10, 0.04, 0.20)),
    "generic": ((0.05, 0.20, 0.40), (0.02, 0.05, 0.15)),
    "myth": ((0.45, 0.06, 0.08), (0.12, 0.02, 0.10)),
    "truth": ((0.05, 0.38, 0.25), (0.02, 0.10, 0.20)),
    "platform": ((0.08, 0.22, 0.48), (0.04, 0.06, 0.20)),
    "event": ((0.30, 0.10, 0.45), (0.05, 0.12, 0.30)),
    "evo": ((0.12, 0.30, 0.50), (0.20, 0.06, 0.32)),
    "creator": ((0.05, 0.30, 0.22), (0.10, 0.08, 0.30)),
    "cmd": ((0.06, 0.16, 0.34), (0.22, 0.05, 0.30)),
    "outage": ((0.20, 0.05, 0.12), (0.03, 0.03, 0.10)),
    "logo": ((0.10, 0.22, 0.40), (0.28, 0.06, 0.26)),
    "pet": ((0.45, 0.20, 0.55), (0.08, 0.20, 0.45)),
    "jail": ((0.30, 0.22, 0.10), (0.05, 0.08, 0.22)),
    "town": ((0.12, 0.45, 0.70), (0.05, 0.25, 0.20)),
    "horror": ((0.10, 0.06, 0.14), (0.02, 0.02, 0.05)),
    "tower": ((0.45, 0.08, 0.10), (0.10, 0.03, 0.18)),
    "disaster": ((0.15, 0.35, 0.60), (0.08, 0.12, 0.25)),
}

# ---------------- audio ----------------
def tts(scenes, cache=None):
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True); return list(d["clips"]), int(d["sr"])
    k = Kokoro(os.path.join(HERE, "models/kokoro.onnx"), os.path.join(HERE, "models/voices.bin"))
    clips = []
    for sc in scenes:
        s, sr = k.create(sc["text"], voice=VOICE, speed=1.12, lang="en-us")
        clips.append(np.asarray(s, dtype=np.float32))
    if cache: np.savez(cache, clips=np.array(clips, dtype=object), sr=sr)
    return clips, sr

def whoosh(sr, dur=0.35):
    n = int(sr * dur)
    noise = np.random.randn(n).astype(np.float32)
    # simple low-pass via cumulative moving average, shaped envelope
    k = 30
    noise = np.convolve(noise, np.ones(k) / k, mode="same")
    env = np.sin(np.linspace(0, math.pi, n)) ** 2
    return noise * env * 0.35

# ---------------- drawing helpers ----------------
def TE(ctx, s):
    return Ext(*ctx.text_extents(s))

def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()

def fill_stroke(ctx, rgb, stroke=(0, 0, 0), lw=6, alpha=1.0):
    ctx.set_source_rgba(*rgb, alpha)
    ctx.fill_preserve()
    ctx.set_source_rgba(*stroke, alpha)
    ctx.set_line_width(lw)
    ctx.stroke()

def text_outline(ctx, txt, x, y, size, rgb=(1, 1, 1), outline=10, align="center", alpha=1.0, bold=True):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    ext = TE(ctx, txt)
    if align == "center":
        tx = x - ext.width / 2 - ext.x_bearing
    else:
        tx = x
    ctx.move_to(tx, y)
    ctx.text_path(txt)
    ctx.set_source_rgba(0, 0, 0, alpha)
    ctx.set_line_width(outline)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.stroke_preserve()
    ctx.set_source_rgba(*rgb, alpha)
    ctx.fill()
    return ext.x_advance

def ease_out(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3

def avatar(ctx, x, y, s, t, face="smile", shirt=(0.1, 0.55, 0.95), pants=(0.15, 0.2, 0.35),
           skin=(1.0, 0.82, 0.15), arm_wave=0.0, hat=False, explode=0.0):
    """Generic blocky avatar. (x, y) = center of torso; s = scale unit (head width)."""
    bob = math.sin(t * 4) * s * 0.04
    y += bob
    e = explode
    def part(dx, dy, ang=0.0):
        return dx * e * s * 1.3, dy * e * s * 1.1 + (e ** 2) * s * 0.8, ang * e
    # legs
    for side, (ex, ey) in ((-1, (-0.5, 0.6)), (1, (0.5, 0.7))):
        ox, oy, oa = part(ex, ey, side * 1.2)
        ctx.save(); ctx.translate(x + side * s * 0.26 + ox, y + s * 0.55 + oy); ctx.rotate(oa)
        rrect(ctx, -s * 0.24, 0, s * 0.48, s * 1.0, s * 0.06); fill_stroke(ctx, pants, lw=s * 0.04)
        ctx.restore()
    # torso
    ox, oy, oa = part(0, 0.2, 0.4)
    ctx.save(); ctx.translate(x + ox, y + oy); ctx.rotate(oa)
    rrect(ctx, -s * 0.52, -s * 0.55, s * 1.04, s * 1.1, s * 0.08); fill_stroke(ctx, shirt, lw=s * 0.04)
    ctx.restore()
    # arms
    for side in (-1, 1):
        ang = side * 0.12
        if side == 1:
            ang += -arm_wave * (1.9 + 0.35 * math.sin(t * 10))
        ox, oy, oa = part(side * 0.9, -0.2, side * 2.0)
        ctx.save(); ctx.translate(x + side * s * 0.78 - (s * 0.3 * arm_wave if side == 1 else 0) + ox, y - s * (0.5 - (0.2 * arm_wave if side == 1 else 0)) + oy); ctx.rotate(ang + oa)
        rrect(ctx, -s * 0.24, 0, s * 0.48, s * 1.05, s * 0.06); fill_stroke(ctx, skin, lw=s * 0.04)
        ctx.restore()
    # head
    ox, oy, oa = part(0.2, -1.0, 1.5)
    ctx.save(); ctx.translate(x + ox, y - s * 0.98 + oy); ctx.rotate(oa)
    rrect(ctx, -s * 0.42, -s * 0.42, s * 0.84, s * 0.84, s * 0.18); fill_stroke(ctx, skin, lw=s * 0.04)
    ctx.set_source_rgb(0, 0, 0)
    if face == "shock":
        for ex in (-0.16, 0.16):
            ctx.arc(ex * s, -s * 0.08, s * 0.08, 0, 2 * math.pi); ctx.fill()
        ctx.arc(0, s * 0.2, s * 0.1, 0, 2 * math.pi); ctx.fill()
    else:
        for ex in (-0.16, 0.16):
            rrect(ctx, ex * s - s * 0.04, -s * 0.15, s * 0.08, s * 0.14, s * 0.03); ctx.fill()
        ctx.set_line_width(s * 0.05); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.arc(0, s * 0.02, s * 0.2, 0.25 * math.pi, 0.75 * math.pi); ctx.stroke()
    if hat:
        ctx.save()
        ctx.move_to(-s * 0.5, -s * 0.38)
        ctx.curve_to(-s * 0.45, -s * 0.85, s * 0.45, -s * 0.85, s * 0.5, -s * 0.38)
        ctx.close_path(); fill_stroke(ctx, (1.0, 0.8, 0.05), lw=s * 0.04)
        rrect(ctx, -s * 0.6, -s * 0.44, s * 1.2, s * 0.12, s * 0.05); fill_stroke(ctx, (1.0, 0.75, 0.0), lw=s * 0.04)
        ctx.restore()
    ctx.restore()

def brick(ctx, x, y, w, h, rgb, alpha=1.0):
    rrect(ctx, x, y, w, h, 8); fill_stroke(ctx, rgb, lw=5, alpha=alpha)
    # studs
    n = max(1, int(w // 70))
    for i in range(n):
        cx = x + (i + 0.5) * w / n
        rrect(ctx, cx - 18, y - 14, 36, 16, 5); fill_stroke(ctx, rgb, lw=4, alpha=alpha)

def coin(ctx, x, y, r, rgb, label, alpha=1.0):
    ctx.save(); ctx.translate(x, y)
    ctx.new_path()
    for i in range(6):
        a = math.pi / 6 + i * math.pi / 3
        ctx.line_to(r * math.cos(a), r * math.sin(a))
    ctx.close_path(); fill_stroke(ctx, rgb, lw=6, alpha=alpha)
    text_outline(ctx, label, 0, r * 0.3, r * 0.8, rgb=(1, 1, 1), outline=6, alpha=alpha)
    ctx.restore()

def ticket(ctx, x, y, w, h, alpha=1.0, rot=0.0):
    ctx.save(); ctx.translate(x, y); ctx.rotate(rot)
    rrect(ctx, -w / 2, -h / 2, w, h, 14); fill_stroke(ctx, (1.0, 0.78, 0.1), lw=6, alpha=alpha)
    ctx.set_source_rgba(0.8, 0.5, 0.0, alpha)
    ctx.arc(-w / 2, 0, h * 0.18, -math.pi / 2, math.pi / 2); ctx.fill()
    ctx.arc(w / 2, 0, h * 0.18, math.pi / 2, 3 * math.pi / 2); ctx.fill()
    text_outline(ctx, "TIX", 0, h * 0.18, h * 0.5, rgb=(1, 1, 1), outline=6, alpha=alpha)
    ctx.restore()

def fit_text(ctx, txt, x, y, size, max_w=940, **kw):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(size)
    text_outline(ctx, txt, x, y, size * min(1.0, max_w / max(TE(ctx, txt).width, 1)), **kw)

def record_icon(ctx, name, t):
    """Original icons drawn around (0, 0), roughly 600x600."""
    if name == "pizza":
        ctx.rotate(0.12 * math.sin(t * 2))
        ctx.new_path(); ctx.arc(0, 0, 290, 0, 2 * math.pi); fill_stroke(ctx, (0.80, 0.50, 0.20), lw=10)
        ctx.new_path(); ctx.arc(0, 0, 245, 0, 2 * math.pi); fill_stroke(ctx, (1.0, 0.80, 0.25), lw=6)
        for i in range(8):
            a = (i + 0.5) * math.pi / 4; r = 165 if i % 2 else 120
            ctx.new_path(); ctx.arc(r * math.cos(a), r * math.sin(a), 36, 0, 2 * math.pi)
            fill_stroke(ctx, (0.85, 0.20, 0.15), lw=6)
        ctx.set_source_rgb(0.55, 0.30, 0.10); ctx.set_line_width(7)
        for i in range(4):
            a = i * math.pi / 4
            ctx.move_to(-245 * math.cos(a), -245 * math.sin(a)); ctx.line_to(245 * math.cos(a), 245 * math.sin(a)); ctx.stroke()
    elif name == "city":
        cols = [(0.95, 0.35, 0.35), (0.25, 0.75, 0.95), (1.0, 0.8, 0.2), (0.4, 0.85, 0.45)]
        for i, (hh, col) in enumerate(zip((300, 460, 380, 250), cols)):
            hh *= ease_out((t - 0.12 * i) / 0.5)
            x = -350 + i * 178
            rrect(ctx, x, 290 - hh, 166, max(hh, 20), 8); fill_stroke(ctx, col, lw=8)
            for r in range(int((hh - 40) // 85)):
                for c in range(2):
                    on = (math.sin(t * 2 + r * 3 + c * 5 + i) > -0.4)
                    ctx.set_source_rgb(*((1, 1, 0.75) if on else (0.2, 0.25, 0.4)))
                    rrect(ctx, x + 28 + c * 66, 320 - hh + r * 85, 44, 52, 6); ctx.fill()
    elif name == "plant":
        g = ease_out(t / 1.6); top = 150 - 330 * g; sway = 14 * math.sin(t * 2.5)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for lw, col in ((44, (0, 0, 0)), (30, (0.2, 0.7, 0.25))):
            ctx.set_source_rgb(*col); ctx.set_line_width(lw)
            ctx.move_to(0, 150); ctx.curve_to(0, 60, sway, top + 90, sway, top); ctx.stroke()
        for side in (-1, 1):
            ctx.save(); ctx.translate(sway * 0.4, 150 - 150 * g); ctx.scale(side * g, g)
            ctx.new_path(); ctx.move_to(0, 0); ctx.curve_to(60, -120, 190, -110, 230, -60)
            ctx.curve_to(170, 20, 70, 30, 0, 0); ctx.close_path(); fill_stroke(ctx, (0.3, 0.85, 0.35), lw=8)
            ctx.restore()
        ctx.save(); ctx.translate(sway, top); ctx.scale(g, g)
        for i in range(6):
            a = i * math.pi / 3 + t * 0.4
            ctx.new_path(); ctx.arc(75 * math.cos(a), 75 * math.sin(a), 50, 0, 2 * math.pi); fill_stroke(ctx, (1.0, 0.45, 0.7), lw=7)
        ctx.new_path(); ctx.arc(0, 0, 55, 0, 2 * math.pi); fill_stroke(ctx, (1.0, 0.85, 0.2), lw=7)
        ctx.restore()
        ctx.new_path(); ctx.move_to(-150, 130); ctx.line_to(150, 130); ctx.line_to(110, 300); ctx.line_to(-110, 300)
        ctx.close_path(); fill_stroke(ctx, (0.80, 0.42, 0.22), lw=10)
        rrect(ctx, -175, 95, 350, 60, 12); fill_stroke(ctx, (0.88, 0.50, 0.28), lw=10)
    else:
        gold = (1.0, 0.8, 0.15)
        for side in (-1, 1):
            for lw, col in ((58, (0, 0, 0)), (38, gold)):
                ctx.new_path(); ctx.arc(side * 175, -130, 85, 0, 2 * math.pi)
                ctx.set_source_rgb(*col); ctx.set_line_width(lw); ctx.stroke()
        rrect(ctx, -35, 60, 70, 150, 8); fill_stroke(ctx, (0.9, 0.65, 0.1), lw=8)
        ctx.new_path(); ctx.move_to(-190, -270); ctx.line_to(190, -270)
        ctx.curve_to(190, -20, 110, 100, 0, 100); ctx.curve_to(-110, 100, -190, -20, -190, -270)
        ctx.close_path(); fill_stroke(ctx, gold, lw=10)
        rrect(ctx, -150, 200, 300, 90, 14); fill_stroke(ctx, (0.35, 0.2, 0.1), lw=10)
        text_outline(ctx, "#1", 0, -60, 130, rgb=(1, 1, 1), outline=12)

def rule_art(ctx, name, t, dur):
    """Animated demos of engine rules, drawn between y=560 and y=1240."""
    cx = W / 2
    if name == "speed":
        rrect(ctx, -60, 1130, W + 120, 90, 10); fill_stroke(ctx, (0.25, 0.75, 0.35), lw=8)
        ctx.set_source_rgb(0.12, 0.45, 0.2)
        for i in range(9):
            ctx.rectangle((i * 160 - t * 420) % (W + 320) - 160, 1160, 80, 24); ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.6)
        for i in range(6):
            x = W - (t * 1100 + i * 310) % (W + 400)
            rrect(ctx, x, 640 + i * 75, 190, 12, 6); ctx.fill()
        ctx.save(); ctx.translate(cx, 845 - abs(math.sin(t * 9)) * 26); ctx.rotate(0.10 + 0.04 * math.sin(t * 9))
        avatar(ctx, 0, 0, 180, 0, shirt=(0.95, 0.35, 0.2)); ctx.restore()
    elif name == "heal":
        avatar(ctx, cx, 880, 165, t, shirt=(0.2, 0.6, 0.95))
        k = min(1.0, 0.05 + 0.95 * t / max(dur * 0.85, 0.1))
        rrect(ctx, 150, 1155, 780, 80, 24); fill_stroke(ctx, (0.15, 0.15, 0.2), stroke=(1, 1, 1), lw=8)
        rrect(ctx, 162, 1167, max(756 * k, 40), 56, 18)
        ctx.set_source_rgb(1 - 0.8 * k, 0.25 + 0.6 * k, 0.25); ctx.fill()
        for i in range(6):
            q = (t * 0.6 + i / 6) % 1
            text_outline(ctx, "+1", 190 + (i % 2) * 700 + 35 * math.sin(i * 2), 1100 - 480 * q, 80,
                         rgb=(0.4, 1.0, 0.5), outline=10, alpha=math.sin(q * math.pi))
    elif name == "gravity":
        rrect(ctx, 90, 1180, 900, 60, 10); fill_stroke(ctx, (0.45, 0.45, 0.55), lw=8)
        cols = [(0.95, 0.25, 0.25), (0.95, 0.8, 0.1), (0.25, 0.55, 0.95), (0.3, 0.8, 0.4)]
        for i, col in enumerate(cols):
            q = (t / 1.5 + i * 0.25) % 1
            fall = min(1.0, (q / 0.55) ** 2)
            brick(ctx, 120 + i * 220, 590 + 486 * fall, 180, 100, col, alpha=min(1.0, (1 - q) / 0.15, q / 0.05 + 0.01))
    else:
        rrect(ctx, 90, 640, 430, 70, 10); fill_stroke(ctx, (0.3, 0.8, 0.4), lw=8)
        g = cairo.LinearGradient(0, 1090, 0, 1240)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.9); g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g); ctx.rectangle(-60, 1090, W + 120, 150); ctx.fill()
        q = (t / 2.4) % 1; y = 765 + 510 * (q / 0.7) ** 2
        ctx.save(); ctx.rectangle(-60, 0, W + 120, 1090); ctx.clip()
        ctx.translate(770, y); ctx.rotate(0.5 * math.sin(q * 5))
        avatar(ctx, 0, 0, 120, 0, face="shock", shirt=(0.6, 0.2, 0.9)); ctx.restore()
        ctx.set_source_rgb(1.0, 0.25, 0.3); ctx.set_line_width(14)
        ctx.set_dash([50, 30], -t * 90); ctx.move_to(-60, 1090); ctx.line_to(W + 60, 1090); ctx.stroke(); ctx.set_dash([])

def removed_art(ctx, name, t):
    """Discontinued-feature illustrations, drawn between y=560 and y=1250."""
    cx = W / 2
    if name == "guest":
        avatar(ctx, cx, 900, 175, t, shirt=(0.55, 0.55, 0.6), pants=(0.3, 0.3, 0.35), skin=(0.82, 0.82, 0.84))
        for i in range(4):
            text_outline(ctx, "?", (170, 910, 220, 860)[i], (740, 790, 1060, 1090)[i] + 18 * math.sin(t * 3 + i), 130,
                         rgb=(0.7, 0.85, 1.0), outline=12)
    elif name == "forum":
        cols = [(0.25, 0.65, 0.95), (0.4, 0.8, 0.45), (0.95, 0.65, 0.2)]
        for i, col in enumerate(cols):
            k = ease_out((t - 0.3 * i) / 0.35)
            if k <= 0: continue
            x = 130 + (i % 2) * 110; y = 590 + i * 215
            ctx.save(); ctx.translate(x + 355, y + 85); ctx.scale(k, k); ctx.translate(-355, -85)
            rrect(ctx, 0, 0, 710, 170, 26); fill_stroke(ctx, (0.95, 0.95, 0.98), lw=8)
            rrect(ctx, 28, 30, 110, 110, 20); fill_stroke(ctx, col, lw=6)
            ctx.set_source_rgb(0.25, 0.28, 0.38); rrect(ctx, 170, 42, 300 + 70 * (i % 2), 28, 14); ctx.fill()
            ctx.set_source_rgb(0.65, 0.68, 0.76); rrect(ctx, 170, 98, 480 - 60 * i, 24, 12); ctx.fill()
            ctx.restore()
    elif name == "club":
        for i, col in enumerate([(1.0, 0.8, 0.05), (0.95, 0.35, 0.2), (0.3, 0.3, 0.38)]):
            k = ease_out((t - 0.25 * i) / 0.35)
            if k <= 0: continue
            ctx.save(); ctx.translate((240, 540, 840)[i], 850 - 50 * (i == 1) + 12 * math.sin(t * 3 + i)); ctx.scale(k, k)
            ctx.new_path(); ctx.move_to(-115, 0); ctx.curve_to(-105, -165, 105, -165, 115, 0)
            ctx.close_path(); fill_stroke(ctx, col, lw=8)
            rrect(ctx, -22, -135, 44, 135, 14); fill_stroke(ctx, col, lw=6)
            rrect(ctx, -145, -8, 290, 40, 16); fill_stroke(ctx, col, lw=8)
            ctx.restore()
        for i in range(5):
            coin(ctx, 220 + i * 160, 1110 + 14 * math.sin(t * 4 + i), 64, (0.1, 0.7, 0.3), "R$")
    else:
        rrect(ctx, 110, 1180, 860, 60, 10); fill_stroke(ctx, (0.35, 0.75, 0.4), lw=8)
        cols = [(0.95, 0.25, 0.25), (0.95, 0.8, 0.1), (0.25, 0.55, 0.95)]
        for i in range(9):
            k = ease_out((t - 0.2 * i) / 0.3)
            if k > 0:
                brick(ctx, 345 + (i % 3) * 132, 1080 - (i // 3) * 98 - (1 - k) * 400, 126, 92, cols[(i + i // 3) % 3], alpha=k)
        avatar(ctx, 220, 1015, 105, t, shirt=(0.2, 0.6, 0.95), arm_wave=1.0)
        avatar(ctx, 860, 1015, 105, t + 1, shirt=(0.6, 0.2, 0.9))

def myth_art(ctx, name, t):
    """Myth/truth illustrations, drawn between y=580 and y=1250."""
    cx = W / 2
    if name == "calendar":
        k = ease_out(t / 0.4)
        ctx.save(); ctx.translate(cx, 900); ctx.scale(k, k); ctx.rotate(0.05 * math.sin(t * 2))
        rrect(ctx, -260, -260, 520, 520, 40); fill_stroke(ctx, (0.97, 0.97, 0.97), lw=10)
        ctx.save(); rrect(ctx, -260, -260, 520, 520, 40); ctx.clip()
        ctx.rectangle(-260, -260, 520, 150); ctx.set_source_rgb(0.9, 0.15, 0.2); ctx.fill(); ctx.restore()
        rrect(ctx, -260, -260, 520, 520, 40); ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(10); ctx.stroke()
        for sx in (-150, 150):
            rrect(ctx, sx - 18, -300, 36, 90, 14); fill_stroke(ctx, (0.6, 0.6, 0.65), lw=6)
        text_outline(ctx, "MARCH", 0, -150, 80, rgb=(1, 1, 1), outline=8)
        text_outline(ctx, "18", 0, 150, 260, rgb=(0.15, 0.15, 0.2), outline=2)
        ctx.restore()
        for i in range(3):
            q = (t * 0.7 + i / 3) % 1
            text_outline(ctx, "!", (180, 900, 160)[i], 1150 - 420 * q, 140, rgb=(1.0, 0.3, 0.3), outline=12,
                         alpha=math.sin(q * math.pi))
    elif name == "testacc":
        for i, (col, lab) in enumerate((((0.2, 0.6, 0.95), "ID #2"), ((0.95, 0.4, 0.7), "ID #3"))):
            k = ease_out((t - 0.25 * i) / 0.4)
            if k <= 0: continue
            x = 300 + 480 * i
            ctx.save(); ctx.translate(x, 0); ctx.scale(k, 1); ctx.translate(-x, 0)
            avatar(ctx, x, 900, 140, t + i, shirt=col)
            rrect(ctx, x - 140, 1150, 280, 90, 20); fill_stroke(ctx, (0.12, 0.12, 0.18), stroke=(1, 1, 1), lw=6)
            text_outline(ctx, lab, x, 1215, 62, rgb=(1, 1, 1), outline=6)
            ctx.restore()
    elif name == "generator":
        rrect(ctx, cx - 250, 700, 500, 430, 30); fill_stroke(ctx, (0.55, 0.58, 0.65), lw=10)
        rrect(ctx, cx - 190, 750, 380, 170, 18); fill_stroke(ctx, (0.1, 0.15, 0.2), lw=8)
        text_outline(ctx, "FREE R$", cx, 860, 80, rgb=(0.3, 1.0, 0.45), outline=6,
                     alpha=0.6 + 0.4 * (math.sin(t * 8) > 0))
        rrect(ctx, cx - 120, 1000, 240, 80, 40); fill_stroke(ctx, (0.95, 0.2, 0.2), lw=8)
        text_outline(ctx, "GO", cx, 1060, 60, rgb=(1, 1, 1), outline=6)
        for i in range(5):
            q = (t * 0.8 + i / 5) % 1
            a = i * 1.3
            coin(ctx, cx + math.cos(a) * (280 + 120 * q), 760 - 180 * q + math.sin(a) * 60, 55, (0.1, 0.7, 0.3), "R$",
                 alpha=math.sin(q * math.pi))
    else:  # shield / padlock
        k = ease_out(t / 0.4)
        ctx.save(); ctx.translate(cx, 900); ctx.scale(k, k)
        ctx.new_path(); ctx.move_to(0, -300); ctx.curve_to(150, -230, 230, -240, 270, -250)
        ctx.curve_to(270, 60, 160, 230, 0, 310); ctx.curve_to(-160, 230, -270, 60, -270, -250)
        ctx.curve_to(-230, -240, -150, -230, 0, -300); ctx.close_path(); fill_stroke(ctx, (0.2, 0.55, 0.95), lw=12)
        ctx.new_path(); ctx.arc(0, -40, 85, math.pi, 2 * math.pi)
        ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(54); ctx.stroke()
        ctx.new_path(); ctx.arc(0, -40, 85, math.pi, 2 * math.pi)
        ctx.set_source_rgb(0.85, 0.85, 0.9); ctx.set_line_width(34); ctx.stroke()
        rrect(ctx, -130, -40, 260, 200, 24); fill_stroke(ctx, (1.0, 0.8, 0.15), lw=10)
        ctx.new_path(); ctx.arc(0, 40, 26, 0, 2 * math.pi); ctx.set_source_rgb(0.2, 0.15, 0.05); ctx.fill()
        ctx.rectangle(-10, 40, 20, 70); ctx.fill()
        ctx.restore()

def gamepad(ctx, x, y, s, body, t):
    """Generic game controller centred at (x, y); s = half-width."""
    ctx.save(); ctx.translate(x, y); ctx.scale(s / 300, s / 300)
    ctx.new_path()
    ctx.move_to(-200, -110); ctx.line_to(200, -110)
    ctx.curve_to(300, -110, 330, 40, 300, 150); ctx.curve_to(280, 220, 200, 220, 170, 150)
    ctx.line_to(120, 70); ctx.line_to(-120, 70); ctx.line_to(-170, 150)
    ctx.curve_to(-200, 220, -280, 220, -300, 150); ctx.curve_to(-330, 40, -300, -110, -200, -110)
    ctx.close_path(); fill_stroke(ctx, body, lw=10)
    # d-pad
    ctx.set_source_rgb(0.15, 0.15, 0.2)
    ctx.rectangle(-215, -50, 30, 90); ctx.fill(); ctx.rectangle(-245, -20, 90, 30); ctx.fill()
    # face buttons (plain coloured dots)
    for i, (dx, dy, col) in enumerate(((200, -45, (0.95, 0.8, 0.1)), (245, -5, (0.95, 0.3, 0.3)),
                                        (155, -5, (0.3, 0.6, 1.0)), (200, 35, (0.3, 0.85, 0.4)))):
        glow = 1.0 + 0.15 * (math.sin(t * 6 + i * 1.6) > 0.6)
        ctx.new_path(); ctx.arc(dx, dy, 22 * glow, 0, 2 * math.pi); fill_stroke(ctx, col, lw=5)
    # sticks
    for dx in (-80, 80):
        ctx.new_path(); ctx.arc(dx + 8 * math.sin(t * 3 + dx), 60, 40, 0, 2 * math.pi); fill_stroke(ctx, (0.2, 0.2, 0.25), lw=6)
    ctx.restore()

def mini_world(ctx, x, y, w, h, t):
    """Tiny blocky game world filling a screen rect (already clipped by caller)."""
    ctx.set_source_rgb(0.55, 0.78, 0.98); ctx.rectangle(x, y, w, h); ctx.fill()
    ctx.set_source_rgb(0.3, 0.75, 0.35); ctx.rectangle(x, y + h * 0.72, w, h * 0.28); ctx.fill()
    cols = [(0.95, 0.25, 0.25), (0.95, 0.8, 0.1), (0.25, 0.55, 0.95)]
    for i, col in enumerate(cols):
        bh = h * (0.18 + 0.08 * i) + h * 0.03 * math.sin(t * 2 + i)
        ctx.set_source_rgb(*col); ctx.rectangle(x + w * (0.12 + 0.28 * i), y + h * 0.72 - bh, w * 0.18, bh); ctx.fill()

def platform_art(ctx, name, t):
    """Device illustrations, drawn between y=600 and y=1150."""
    cx = W / 2
    k = ease_out(t / 0.4)
    ctx.save(); ctx.translate(cx, 880); ctx.scale(k, k); ctx.translate(-cx, -880)
    if name == "monitor":
        sx, sy, sw, sh = cx - 330, 640, 660, 420
        rrect(ctx, cx - 40, sy + sh, 80, 70, 6); fill_stroke(ctx, (0.55, 0.55, 0.6), lw=8)
        rrect(ctx, cx - 170, sy + sh + 60, 340, 40, 14); fill_stroke(ctx, (0.6, 0.6, 0.65), lw=8)
        rrect(ctx, sx, sy, sw, sh, 26); fill_stroke(ctx, (0.18, 0.18, 0.22), lw=10)
        ctx.save(); rrect(ctx, sx + 30, sy + 30, sw - 60, sh - 60, 12); ctx.clip()
        mini_world(ctx, sx + 30, sy + 30, sw - 60, sh - 60, t)
        avatar(ctx, sx + sw * 0.78, sy + sh * 0.58, 55, t, shirt=(0.95, 0.35, 0.2))
        ctx.restore()
    elif name == "tablet":
        ctx.save(); ctx.translate(cx - 120, 890); ctx.rotate(-0.08)
        rrect(ctx, -200, -260, 400, 520, 36); fill_stroke(ctx, (0.15, 0.15, 0.18), lw=10)
        ctx.save(); rrect(ctx, -175, -235, 350, 470, 18); ctx.clip()
        mini_world(ctx, -175, -235, 350, 470, t); ctx.restore()
        ctx.restore()
        ctx.save(); ctx.translate(cx + 220, 960); ctx.rotate(0.1 + 0.03 * math.sin(t * 2))
        rrect(ctx, -110, -210, 220, 420, 34); fill_stroke(ctx, (0.92, 0.92, 0.95), lw=10)
        rrect(ctx, -92, -185, 184, 370, 18); fill_stroke(ctx, (0.1, 0.12, 0.2), lw=4)
        cols = [(0.95, 0.3, 0.3), (0.3, 0.6, 1.0), (1.0, 0.8, 0.15), (0.35, 0.85, 0.4), (0.7, 0.35, 0.95), (1.0, 0.55, 0.2)]
        for i, col in enumerate(cols):
            a = ease_out((t - 0.3 - 0.12 * i) / 0.25)
            if a <= 0: continue
            px, py = -45 + (i % 2) * 90, -110 + (i // 2) * 110
            ctx.save(); ctx.translate(px, py); ctx.scale(a, a)
            rrect(ctx, -34, -34, 68, 68, 16); fill_stroke(ctx, col, lw=4); ctx.restore()
        ctx.restore()
    elif name == "phone":
        ctx.save(); ctx.translate(cx - 140, 890); ctx.rotate(-0.06 + 0.03 * math.sin(t * 2))
        rrect(ctx, -160, -280, 320, 560, 44); fill_stroke(ctx, (0.25, 0.7, 0.35), lw=10)
        ctx.save(); rrect(ctx, -135, -250, 270, 500, 24); ctx.clip()
        mini_world(ctx, -135, -250, 270, 500, t)
        avatar(ctx, 20, 70, 70, t, shirt=(0.6, 0.2, 0.9), arm_wave=1.0)
        ctx.restore(); ctx.restore()
        # hourglass: "had to wait"
        ctx.save(); ctx.translate(cx + 260, 880); ctx.rotate(math.pi * ease_out((t % 2.0 - 1.4) / 0.5))
        for sy_ in (-1, 1):
            rrect(ctx, -110, sy_ * 190 - 20, 220, 40, 12); fill_stroke(ctx, (0.6, 0.38, 0.18), lw=8)
        ctx.new_path(); ctx.move_to(-85, -170); ctx.line_to(85, -170); ctx.line_to(12, 0); ctx.line_to(85, 170)
        ctx.line_to(-85, 170); ctx.line_to(-12, 0); ctx.close_path(); fill_stroke(ctx, (0.85, 0.93, 1.0), lw=8)
        q = (t % 2.0) / 2.0
        ctx.set_source_rgb(1.0, 0.8, 0.3)
        ctx.new_path(); ctx.move_to(-70 * (1 - q), -150 + 150 * q); ctx.line_to(70 * (1 - q), -150 + 150 * q)
        ctx.line_to(8, -8); ctx.line_to(-8, -8); ctx.close_path(); ctx.fill()
        ctx.new_path(); ctx.move_to(-75, 160); ctx.line_to(75, 160); ctx.line_to(75 * (1 - q * 0.6), 160 - 120 * q)
        ctx.line_to(-75 * (1 - q * 0.6), 160 - 120 * q); ctx.close_path(); ctx.fill()
        ctx.restore()
    elif name == "console":
        rrect(ctx, cx - 300, 610, 600, 190, 30); fill_stroke(ctx, (0.12, 0.12, 0.14), lw=10)
        ctx.set_source_rgb(0.25, 0.25, 0.3); ctx.rectangle(cx - 240, 670, 300, 14); ctx.fill()
        ctx.new_path(); ctx.arc(cx + 210, 705, 26, 0, 2 * math.pi)
        fill_stroke(ctx, (0.3, 0.95, 0.4) if math.sin(t * 4) > -0.3 else (0.1, 0.4, 0.15), lw=5)
        gamepad(ctx, cx, 950, 290, (0.85, 0.87, 0.9), t)
    else:  # gamepad
        ctx.save(); ctx.translate(cx, 890); ctx.rotate(0.06 * math.sin(t * 2.2)); ctx.translate(-cx, -890)
        gamepad(ctx, cx, 860, 400, (0.15, 0.35, 0.85), t)
        ctx.restore()
        for i in range(6):
            q = (t * 0.6 + i / 6) % 1
            text_outline(ctx, "!", (95, 985, 120, 960, 80, 1000)[i], 1150 - 450 * q, 110,
                         rgb=(1.0, 0.85, 0.2), outline=10, alpha=math.sin(q * math.pi))
    ctx.restore()

def egg_shape(ctx, x, y, s, col, stripe, rot=0.0):
    """Decorated egg centred at (x, y); s = half-height."""
    ctx.save(); ctx.translate(x, y); ctx.rotate(rot); ctx.scale(s / 100, s / 100)
    def path():
        ctx.new_path(); ctx.move_to(0, -100)
        ctx.curve_to(55, -100, 78, -10, 78, 30); ctx.curve_to(78, 75, 42, 100, 0, 100)
        ctx.curve_to(-42, 100, -78, 75, -78, 30); ctx.curve_to(-78, -10, -55, -100, 0, -100); ctx.close_path()
    path(); ctx.set_source_rgb(*col); ctx.fill()
    ctx.save(); path(); ctx.clip()
    ctx.set_source_rgb(*stripe)
    ctx.rectangle(-100, -5, 200, 26); ctx.fill()
    ctx.set_line_width(9); ctx.move_to(-100, 52)
    for i in range(10): ctx.line_to(-100 + (i + 1) * 20, 52 + (14 if i % 2 == 0 else -14) * -1)
    ctx.stroke()
    for dx, dy in ((-30, -45), (25, -60), (35, -30)):
        ctx.new_path(); ctx.arc(dx, dy, 9, 0, 2 * math.pi); ctx.fill()
    ctx.restore()
    path(); ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(7); ctx.stroke()
    ctx.restore()

def event_art(ctx, name, t):
    """Event illustrations, drawn between y=590 and y=1250."""
    cx = W / 2
    k = ease_out(t / 0.4)
    if name == "egg":
        ctx.save(); ctx.translate(cx, 900); ctx.scale(k, k)
        egg_shape(ctx, 0, 0, 270, (0.45, 0.75, 1.0), (1.0, 0.85, 0.2), rot=0.12 * math.sin(t * 5))
        ctx.restore()
        for i in range(8):
            a = i * math.pi / 4 + t * 0.8
            ctx.save(); ctx.translate(cx + 400 * math.cos(a), 900 + 330 * math.sin(a)); ctx.rotate(t * 2 + i)
            ctx.set_source_rgba(1, 1, 0.6, 0.85)
            for j in range(4):
                ctx.rotate(math.pi / 2); ctx.move_to(0, 0); ctx.line_to(9, 34); ctx.line_to(-9, 34)
            ctx.fill(); ctx.restore()
    elif name == "hatch":
        cols = [(0.95, 0.4, 0.55), (0.45, 0.8, 0.45), (0.45, 0.65, 1.0), (1.0, 0.75, 0.2), (0.75, 0.45, 0.95)]
        stripes = [(1, 1, 1), (1.0, 0.9, 0.3), (0.2, 0.2, 0.4)]
        for i in range(15):
            a = ease_out((t - 0.12 * i) / 0.3)
            if a <= 0: continue
            r, c = divmod(i, 5)
            ctx.save(); ctx.translate(150 + c * 195, 690 + r * 215 + 10 * math.sin(t * 3 + i)); ctx.scale(a, a)
            egg_shape(ctx, 0, 0, 88, cols[(i + r) % 5], stripes[i % 3], rot=0.15 * math.sin(t * 4 + i))
            ctx.restore()
    elif name == "award":
        for side in (-1, 1):
            g = cairo.LinearGradient(cx + side * 420, 560, cx, 1200)
            g.add_color_stop_rgba(0, 1, 1, 0.8, 0.0); g.add_color_stop_rgba(1, 1, 1, 0.8, 0.25)
            ctx.set_source(g); ctx.new_path(); ctx.move_to(cx + side * 460, 560); ctx.line_to(cx + side * 380, 560)
            ctx.line_to(cx + side * 40 + 60 * math.sin(t * 1.5 + side), 1220); ctx.line_to(cx + side * 260 + 60 * math.sin(t * 1.5 + side), 1220)
            ctx.close_path(); ctx.fill()
        ctx.save(); ctx.translate(cx, 770); ctx.scale(k * 0.8, k * 0.8); ctx.rotate(0.05 * math.sin(t * 2))
        ctx.new_path()
        for i in range(10):
            r = 250 if i % 2 == 0 else 110
            a = -math.pi / 2 + i * math.pi / 5
            ctx.line_to(r * math.cos(a), r * math.sin(a))
        ctx.close_path(); fill_stroke(ctx, (1.0, 0.8, 0.15), lw=12)
        rrect(ctx, -40, 200, 80, 90, 8); fill_stroke(ctx, (0.9, 0.65, 0.1), lw=8)
        rrect(ctx, -160, 280, 320, 70, 14); fill_stroke(ctx, (0.35, 0.2, 0.1), lw=10)
        ctx.restore()
        for i in range(5):
            avatar(ctx, 140 + i * 200, 1150 + 6 * math.sin(t * 5 + i), 64, t + i,
                   shirt=[(0.95, 0.3, 0.3), (0.3, 0.6, 1.0), (0.35, 0.85, 0.4), (0.7, 0.35, 0.95), (1.0, 0.6, 0.2)][i],
                   arm_wave=1.0 if i % 2 == 0 else 0.0)
    else:  # stock chart
        x0, y0, x1, y1 = 140, 640, 940, 1180
        rrect(ctx, x0 - 30, y0 - 30, x1 - x0 + 60, y1 - y0 + 60, 26); fill_stroke(ctx, (0.08, 0.1, 0.16), stroke=(1, 1, 1), lw=8)
        ctx.set_source_rgba(1, 1, 1, 0.12); ctx.set_line_width(3)
        for i in range(1, 5):
            ctx.move_to(x0, y0 + i * (y1 - y0) / 5); ctx.line_to(x1, y0 + i * (y1 - y0) / 5); ctx.stroke()
        pts = [(0, 0.1), (0.15, 0.22), (0.3, 0.18), (0.45, 0.4), (0.6, 0.36), (0.75, 0.62), (0.9, 0.78), (1.0, 0.9)]
        g = ease_out(t / 1.6)
        ctx.save(); ctx.rectangle(x0 - 20, y0 - 40, (x1 - x0 + 40) * g + 1, y1 - y0 + 80); ctx.clip()
        for lw, col in ((26, (0, 0, 0)), (14, (0.3, 0.95, 0.45))):
            ctx.new_path()
            for px, py in pts: ctx.line_to(x0 + px * (x1 - x0), y1 - py * (y1 - y0))
            ctx.set_source_rgb(*col); ctx.set_line_width(lw); ctx.set_line_join(cairo.LINE_JOIN_ROUND); ctx.stroke()
        ctx.restore()
        if g > 0.95:
            ax, ay = x1, y1 - 0.9 * (y1 - y0)
            ctx.save(); ctx.translate(ax, ay); ctx.rotate(-0.9); ctx.scale(1 + 0.1 * math.sin(t * 6), 1 + 0.1 * math.sin(t * 6))
            ctx.new_path(); ctx.move_to(60, 0); ctx.line_to(-20, -50); ctx.line_to(-20, 50); ctx.close_path()
            fill_stroke(ctx, (0.3, 0.95, 0.45), lw=8); ctx.restore()

def anim_head(ctx, x, y, s, t, skin=(1.0, 0.82, 0.15), talk=True):
    """Big expressive head centred at (x, y); s = half-width. Blinks, raises brows, talks."""
    rrect(ctx, x - s, y - s, 2 * s, 2 * s, s * 0.4); fill_stroke(ctx, skin, lw=s * 0.06)
    blink = 0.12 if (t % 2.2) > 2.05 else 1.0
    brow = s * 0.08 * (0.5 + 0.5 * math.sin(t * 3))
    ctx.set_source_rgb(0, 0, 0)
    for ex in (-0.38, 0.38):
        ctx.save(); ctx.translate(x + ex * s, y - s * 0.15); ctx.scale(1, blink)
        ctx.new_path(); ctx.arc(0, 0, s * 0.13, 0, 2 * math.pi); ctx.fill(); ctx.restore()
        ctx.set_line_width(s * 0.07); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(x + ex * s - s * 0.16, y - s * 0.42 - brow); ctx.line_to(x + ex * s + s * 0.16, y - s * 0.46 - brow); ctx.stroke()
    m = 0.5 + 0.5 * math.sin(t * 9) if talk else 0.3
    ctx.save(); ctx.translate(x, y + s * 0.38); ctx.scale(1, 0.25 + 0.75 * m)
    ctx.new_path(); ctx.arc(0, 0, s * 0.3, 0, 2 * math.pi); ctx.restore()
    ctx.set_source_rgb(0.45, 0.08, 0.1); ctx.fill_preserve(); ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(s * 0.05); ctx.stroke()

def evo_art(ctx, name, t):
    """Avatar evolution illustrations, drawn between y=590 and y=1250."""
    cx = W / 2
    k = ease_out(t / 0.4)
    if name == "r6":
        ctx.save(); ctx.translate(cx, 930); ctx.scale(k, k); ctx.translate(-cx, -930)
        avatar(ctx, cx, 900, 230, 0.0, shirt=(0.2, 0.45, 0.95), pants=(0.25, 0.7, 0.3))
        ctx.restore()
        spots = [(cx, 615), (cx, 900), (cx - 180, 900), (cx + 180, 900), (cx - 60, 1130), (cx + 60, 1130)]
        for i, (px, py) in enumerate(spots):
            a = ease_out((t - 0.6 - 0.3 * i) / 0.25)
            if a <= 0: continue
            ctx.save(); ctx.translate(px, py); ctx.scale(a, a)
            ctx.new_path(); ctx.arc(0, 0, 44, 0, 2 * math.pi); fill_stroke(ctx, (1.0, 0.25, 0.3), stroke=(1, 1, 1), lw=6)
            text_outline(ctx, str(i + 1), 0, 20, 56, rgb=(1, 1, 1), outline=6)
            ctx.restore()
    elif name == "r15":
        skin, shirt, pants = (1.0, 0.82, 0.15), (0.95, 0.4, 0.25), (0.25, 0.3, 0.55)
        sw = math.sin(t * 4)
        parts = []  # (x, y, w, h, col, pivot_x, pivot_y, angle)
        parts.append((cx - 80, 600, 160, 150, skin, 0, 0, 0))            # head
        parts.append((cx - 115, 765, 230, 120, shirt, 0, 0, 0))           # upper torso
        parts.append((cx - 115, 893, 230, 80, shirt, 0, 0, 0))            # lower torso
        for side in (-1, 1):
            ax = cx + side * 180 - 50
            a1 = side * 0.15 * sw
            parts += [(ax, 765, 100, 105, skin, cx + side * 180, 765, a1),
                      (ax, 878, 100, 95, skin, cx + side * 180, 765, a1 + side * 0.25 * (0.5 + 0.5 * sw)),
                      (ax + 5, 980, 90, 60, skin, cx + side * 180, 765, a1 + side * 0.25 * (0.5 + 0.5 * sw))]
        for side in (-1, 1):
            lx = cx + side * 60 - 52
            a2 = -side * 0.12 * sw
            parts += [(lx, 981, 104, 115, pants, cx + side * 60, 981, a2),
                      (lx, 1104, 104, 105, pants, cx + side * 60, 981, a2),
                      (lx - (10 if side < 0 else -6), 1217, 110, 40, (0.2, 0.2, 0.25), cx + side * 60, 981, a2)]
        n = 0
        for i, (x, y, w, h, col, px, py, ang) in enumerate(parts):
            a = ease_out((t - 0.12 * i) / 0.2)
            if a <= 0: continue
            n += 1
            ctx.save(); ctx.translate(px, py); ctx.rotate(ang); ctx.translate(-px, -py)
            ctx.translate(x + w / 2, y + h / 2); ctx.scale(a, a)
            rrect(ctx, -w / 2, -h / 2, w, h, 12); fill_stroke(ctx, col, lw=7)
            ctx.restore()
        ctx.set_source_rgb(0, 0, 0)
        for ex in (-30, 30):
            rrect(ctx, cx + ex - 9, 650, 18, 32, 6); ctx.fill()
        ctx.set_line_width(10); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.new_path(); ctx.arc(cx, 690, 40, 0.25 * math.pi, 0.75 * math.pi); ctx.stroke()
        ctx.save(); ctx.translate(cx + 400, 700); ctx.scale(k, k)
        ctx.new_path(); ctx.arc(0, 0, 70, 0, 2 * math.pi); fill_stroke(ctx, (0.2, 0.75, 0.4), stroke=(1, 1, 1), lw=6)
        text_outline(ctx, str(n), 0, 22, 66, rgb=(1, 1, 1), outline=6)
        ctx.restore()
    elif name == "rthro":
        ctx.save(); ctx.translate(cx - 230, 1000); ctx.scale(k, k)
        avatar(ctx, 0, 0, 120, t, shirt=(0.2, 0.45, 0.95), pants=(0.25, 0.7, 0.3))
        ctx.restore()
        g = ease_out((t - 0.4) / 0.8)
        if g > 0:
            ctx.save(); ctx.translate(cx + 200, 1250); ctx.scale(0.82, 0.82 * g)
            col, skin = (0.75, 0.3, 0.95), (0.95, 0.75, 0.55)
            for side in (-1, 1):  # legs
                rrect(ctx, side * 38 - 30, -330, 60, 330, 26); fill_stroke(ctx, (0.2, 0.22, 0.35), lw=7)
            rrect(ctx, -85, -560, 170, 250, 50); fill_stroke(ctx, col, lw=7)   # torso
            for side in (-1, 1):  # arms
                ctx.save(); ctx.translate(side * 95, -545); ctx.rotate(side * (0.12 + 0.06 * math.sin(t * 3)))
                rrect(ctx, -24, 0, 48, 260, 22); fill_stroke(ctx, skin, lw=7); ctx.restore()
            rrect(ctx, -22, -600, 44, 50, 10); fill_stroke(ctx, skin, lw=7)    # neck
            ctx.new_path(); ctx.save(); ctx.translate(0, -660); ctx.scale(0.85, 1); ctx.arc(0, 0, 80, 0, 2 * math.pi); ctx.restore()
            fill_stroke(ctx, skin, lw=7)
            ctx.set_source_rgb(0.15, 0.1, 0.05)
            for ex in (-26, 26):
                ctx.new_path(); ctx.arc(ex, -670, 9, 0, 2 * math.pi); ctx.fill()
            ctx.restore()
            a = ease_out((t - 1.2) / 0.4)
            if a > 0:
                ctx.set_source_rgba(1, 1, 1, a); ctx.set_line_width(8)
                ax = cx + 420
                ctx.move_to(ax, 1245); ctx.line_to(ax, 640); ctx.stroke()
                for yy, d in ((640, 1), (1245, -1)):
                    ctx.new_path(); ctx.move_to(ax, yy); ctx.line_to(ax - 26, yy + d * 40); ctx.line_to(ax + 26, yy + d * 40); ctx.close_path(); ctx.fill()
    elif name == "face":
        ctx.save(); ctx.translate(cx, 910); ctx.scale(k, k)
        anim_head(ctx, 0, 0, 260, t)
        ctx.restore()
        for i in range(6):
            q = (t * 0.7 + i / 6) % 1
            x = (150, 930, 110, 970, 200, 880)[i]
            ctx.save(); ctx.translate(x, 1200 - 520 * q); ctx.rotate(0.3 * math.sin(t * 2 + i))
            ctx.new_path(); ctx.arc(0, 0, 40, 0, 2 * math.pi); fill_stroke(ctx, (1.0, 0.85, 0.2), lw=6, alpha=math.sin(q * math.pi))
            ctx.set_source_rgba(0, 0, 0, math.sin(q * math.pi)); ctx.set_line_width(6)
            for ex in (-13, 13):
                ctx.new_path(); ctx.arc(ex, -8, 5, 0, 2 * math.pi); ctx.fill()
            ctx.new_path(); ctx.arc(0, 2, 20, 0.2 * math.pi, 0.8 * math.pi); ctx.stroke()
            ctx.restore()
    else:  # camera
        ctx.save(); ctx.translate(cx - 230, 920); ctx.scale(k, k); ctx.rotate(-0.06)
        rrect(ctx, -170, -290, 340, 580, 46); fill_stroke(ctx, (0.15, 0.15, 0.18), lw=10)
        rrect(ctx, -145, -255, 290, 510, 24); fill_stroke(ctx, (0.08, 0.1, 0.18), lw=4)
        ctx.new_path(); ctx.arc(0, -232, 12, 0, 2 * math.pi); fill_stroke(ctx, (0.3, 0.6, 1.0), lw=4)
        # scan frame
        ctx.set_source_rgb(0.3, 0.95, 0.5); ctx.set_line_width(8)
        for sx_, sy_ in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            ctx.move_to(sx_ * 115, sy_ * 70 - 10); ctx.line_to(sx_ * 115, sy_ * 115 - 10); ctx.line_to(sx_ * 70, sy_ * 115 - 10); ctx.stroke()
        q = (t * 0.8) % 1
        ctx.set_source_rgba(0.3, 0.95, 0.5, 0.6); ctx.rectangle(-110, -120 + 220 * q, 220, 6); ctx.fill()
        ctx.set_source_rgb(0.3, 0.95, 0.5); ctx.set_line_width(6)
        ctx.new_path(); ctx.arc(0, -10, 80, 0, 2 * math.pi); ctx.stroke()
        for ex in (-28, 28):
            ctx.new_path(); ctx.arc(ex, -30, 8, 0, 2 * math.pi); ctx.fill()
        m = 0.5 + 0.5 * math.sin(t * 9)
        ctx.save(); ctx.translate(0, 25); ctx.scale(1, 0.25 + 0.75 * m); ctx.new_path(); ctx.arc(0, 0, 24, 0, 2 * math.pi); ctx.restore(); ctx.stroke()
        ctx.restore()
        a = ease_out((t - 0.5) / 0.4)
        if a > 0:
            ctx.set_source_rgba(1, 1, 1, a)
            for i in range(3):
                x = cx - 20 + i * 40
                ctx.new_path(); ctx.move_to(x, 880); ctx.line_to(x + 26, 910); ctx.line_to(x, 940); ctx.close_path(); ctx.fill()
            ctx.save(); ctx.translate(cx + 270, 910); ctx.scale(a, a)
            anim_head(ctx, 0, 0, 160, t)
            ctx.restore()

def bill(ctx, x, y, w, h, rot=0.0, alpha=1.0):
    """Generic green banknote centred on (x, y)."""
    if alpha <= 0.01 or w < 30 or h < 20: return
    ctx.save(); ctx.translate(x, y); ctx.rotate(rot)
    rrect(ctx, -w / 2, -h / 2, w, h, h * 0.1); fill_stroke(ctx, (0.35, 0.78, 0.40), lw=7, alpha=alpha)
    rrect(ctx, -w / 2 + 16, -h / 2 + 16, w - 32, h - 32, h * 0.07)
    ctx.set_source_rgba(0.15, 0.50, 0.22, alpha); ctx.set_line_width(5); ctx.stroke()
    ctx.new_path(); ctx.arc(0, 0, h * 0.3, 0, 2 * math.pi); fill_stroke(ctx, (0.75, 0.95, 0.70), stroke=(0.15, 0.5, 0.22), lw=5, alpha=alpha)
    text_outline(ctx, "$", 0, h * 0.15, h * 0.42, rgb=(0.1, 0.45, 0.18), outline=1, alpha=alpha)
    ctx.restore()

def creator_art(ctx, name, t):
    """Creator-economy illustrations, drawn between y=580 and y=1250."""
    cx = W / 2
    if name == "devex":
        coin(ctx, cx - 280, 890 + 15 * math.sin(t * 3), 150, (0.1, 0.7, 0.3), "R$")
        k = (t * 1.2) % 1
        ctx.set_source_rgba(1, 1, 1, 0.9)
        for i in range(3):
            x = cx - 90 + i * 70 + 25 * k
            ctx.new_path(); ctx.move_to(x, 850); ctx.line_to(x + 45, 890); ctx.line_to(x, 930); ctx.close_path(); ctx.fill()
        a = ease_out((t - 0.4) / 0.5)
        bill(ctx, cx + 280, 890 - 15 * math.sin(t * 3), 300 * max(a, 0.01), 160 * max(a, 0.01), rot=-0.12, alpha=max(a, 0))
    elif name == "cash":
        n = min(9, int(t * 4) + 1)
        for i in range(n):
            bill(ctx, cx + 10 * math.sin(i * 1.7), 1180 - i * 62, 420, 190, rot=0.05 * math.sin(i * 2.3))
        for i in range(5):
            q = (t * 0.5 + i / 5) % 1
            text_outline(ctx, "$", 200 + (i % 2) * 680 + 30 * math.sin(i * 3), 1150 - 520 * q, 100,
                         rgb=(0.5, 1.0, 0.55), outline=10, alpha=math.sin(q * math.pi))
    elif name == "code":
        x0, y0, w, h = 130, 610, 820, 600
        rrect(ctx, x0, y0, w, h, 26); fill_stroke(ctx, (0.10, 0.11, 0.17), stroke=(1, 1, 1), lw=8)
        ctx.save(); rrect(ctx, x0, y0, w, 80, 26); ctx.clip()
        ctx.set_source_rgb(0.22, 0.24, 0.34); ctx.paint(); ctx.restore()
        for i, col in enumerate([(1.0, 0.35, 0.35), (1.0, 0.8, 0.2), (0.3, 0.85, 0.4)]):
            ctx.new_path(); ctx.arc(x0 + 50 + i * 50, y0 + 40, 15, 0, 2 * math.pi); ctx.set_source_rgb(*col); ctx.fill()
        lines = [(0, [(0.85, 0.45, 1.0, 120), (0.4, 0.8, 1.0, 220)]), (1, [(0.4, 0.8, 1.0, 180), (1.0, 0.8, 0.3, 260)]),
                 (1, [(0.85, 0.45, 1.0, 90), (0.6, 1.0, 0.5, 300)]), (2, [(1.0, 0.55, 0.3, 240)]),
                 (1, [(0.4, 0.8, 1.0, 330)]), (0, [(0.85, 0.45, 1.0, 110)])]
        shown = t * 3.5
        for r, (ind, segs) in enumerate(lines):
            if r > shown: break
            frac = min(1.0, shown - r)
            x = x0 + 50 + ind * 60; y = y0 + 125 + r * 75
            for col in segs:
                ww = col[3] * frac
                ctx.set_source_rgb(*col[:3]); rrect(ctx, x, y, max(ww, 8), 30, 12); ctx.fill(); x += col[3] + 24
        r = min(int(shown), len(lines) - 1)
        if int(t * 2.5) % 2 == 0:
            ctx.set_source_rgb(1, 1, 1); ctx.rectangle(x0 + 50, y0 + 125 + (r + 1) * 75 if r < len(lines) - 1 else y0 + 125 + r * 75 + 40, 8, 34)
            ctx.fill()
    elif name == "opensource":
        k = ease_out((t - 0.6) / 0.5)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.save(); ctx.translate(0, -75 * k)
        for lw, col in ((70, (0, 0, 0)), (48, (0.75, 0.78, 0.85))):
            ctx.new_path(); ctx.move_to(cx - 140, 950 - 50 * k); ctx.line_to(cx - 140, 850)
            ctx.arc(cx, 850, 140, math.pi, 2 * math.pi); ctx.line_to(cx + 140, 950)
            ctx.set_source_rgb(*col); ctx.set_line_width(lw); ctx.stroke()
        ctx.restore()
        rrect(ctx, cx - 240, 920, 480, 320, 40); fill_stroke(ctx, (1.0, 0.78, 0.15), lw=10)
        text_outline(ctx, "{ }", cx, 1130, 160, rgb=(0.2, 0.15, 0.05), outline=2)
        if k > 0:
            for i in range(10):
                a = i * math.pi / 5 + t * 0.6; r = 380 + 20 * math.sin(t * 4 + i)
                ctx.save(); ctx.translate(cx + r * math.cos(a), 1000 + r * 0.8 * math.sin(a)); ctx.rotate(t * 2 + i)
                ctx.set_source_rgba(1, 1, 0.6, 0.8 * k)
                for j in range(4):
                    ctx.rotate(math.pi / 2); ctx.move_to(0, 0); ctx.line_to(7, 26); ctx.line_to(-7, 26)
                ctx.fill(); ctx.restore()
    else:  # billion
        for i in range(14):
            rr = random.Random(i)
            q = (t * (0.35 + 0.2 * rr.random()) + rr.random()) % 1
            bill(ctx, 80 + rr.random() * (W - 160), 580 + q * 680, 220, 110,
                 rot=math.sin(t * 2 + i) * 0.6, alpha=min(1.0, (1 - q) / 0.15, q / 0.1 + 0.01))
        s = 1 + 0.05 * math.sin(t * 5)
        ctx.save(); ctx.translate(cx, 920); ctx.scale(s, s)
        coin(ctx, 0, 0, 190, (1.0, 0.78, 0.15), "$1B")
        ctx.restore()

def chat_bar(ctx, cmd, t):
    """Chat bar at y=600-700 that types out cmd."""
    x0, y0, w, h = 110, 600, W - 220, 100
    rrect(ctx, x0, y0, w, h, 30); fill_stroke(ctx, (0.08, 0.08, 0.12), stroke=(1, 1, 1), lw=6, alpha=0.92)
    n = int(len(cmd) * max(0.0, min(1.0, (t - 0.2) / 0.8)))
    shown = cmd[:n]
    ctx.select_font_face("DejaVu Sans Mono", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(62)
    ctx.set_source_rgb(1, 1, 1); ctx.move_to(x0 + 40, y0 + 71); ctx.show_text(shown)
    cw = TE(ctx, shown).x_advance if shown else 0
    if int(t * 2.5) % 2 == 0 or n < len(cmd):
        ctx.set_source_rgb(0.4, 0.9, 1.0); ctx.rectangle(x0 + 44 + cw, y0 + 22, 8, 58); ctx.fill()

def cmd_art(ctx, name, t):
    """Chat-command illustrations, drawn between y=730 and y=1255."""
    cx = W / 2
    go = ease_out((t - 1.0) / 0.4)
    if name == "dance":
        sway = math.sin(t * 7) * 0.18 * go
        ctx.save(); ctx.translate(cx, 1010); ctx.rotate(sway); ctx.translate(-cx, -1010)
        avatar(ctx, cx, 1000, 165, t * (1 + 2 * go), face="smile", shirt=(0.95, 0.35, 0.6), arm_wave=go * (0.5 + 0.5 * math.sin(t * 7)))
        ctx.restore()
        for i in range(6):
            q = (t * 0.6 + i / 6) % 1
            x = cx + (-1) ** i * (300 + 60 * math.sin(i * 2.1 + t * 2))
            text_outline(ctx, "\u266a" if i % 2 else "\u266b", x, 1180 - 420 * q, 110, rgb=(1.0, 0.85, 0.25), outline=8,
                         alpha=go * math.sin(q * math.pi))
    elif name == "wave":
        avatar(ctx, cx - 210, 1000, 150, t, face="smile", shirt=(0.2, 0.7, 0.95), arm_wave=go)
        for i, lab in enumerate(["POINT", "CHEER", "LAUGH"]):
            a = ease_out((t - 1.2 - i * 0.3) / 0.3)
            if a <= 0: continue
            y = 830 + i * 160
            ctx.save(); ctx.translate(cx + 250, y); ctx.scale(a, a)
            rrect(ctx, -170, -60, 340, 120, 40); fill_stroke(ctx, (1.0, 0.82, 0.2), lw=7)
            text_outline(ctx, lab, 0, 24, 66, rgb=(0.15, 0.1, 0.05), outline=1)
            ctx.restore()
    elif name == "inventory":
        glyphs = ["\u266a", "\u2605", "\u2665", "\u263a", "\u270c", "\u2600", "\u26a1", "\u2602"]
        for i, g in enumerate(glyphs):
            r, c = divmod(i, 4)
            x = 160 + c * 200; y = 750 + r * 210
            hot = i == 5
            a = ease_out((t - 0.3 - i * 0.06) / 0.3)
            if a <= 0: continue
            s = a * (1 + (0.08 * math.sin(t * 6) if hot and go > 0 else 0))
            ctx.save(); ctx.translate(x + 80, y + 80); ctx.scale(s, s)
            rrect(ctx, -80, -80, 160, 160, 28)
            fill_stroke(ctx, (1.0, 0.82, 0.2) if hot and go > 0 else (0.25, 0.3, 0.45), stroke=(1, 1, 1) if hot and go > 0 else (0, 0, 0), lw=7)
            text_outline(ctx, g, 0, 34, 96, rgb=(1, 1, 1), outline=6)
            ctx.restore()
        if go > 0:
            ctx.save(); ctx.translate(cx, 1200); ctx.scale(go, go)
            rrect(ctx, -300, -45, 600, 90, 45); fill_stroke(ctx, (0.25, 0.8, 0.4), lw=7)
            text_outline(ctx, "IN YOUR INVENTORY", 0, 20, 50, rgb=(1, 1, 1), outline=6)
            ctx.restore()
    else:  # console
        x0, y0, w, h = 130, 750, 820, 470
        rrect(ctx, x0, y0, w, h, 24); fill_stroke(ctx, (0.06, 0.07, 0.10), stroke=(1, 1, 1), lw=7)
        ctx.save(); rrect(ctx, x0, y0, w, 70, 24); ctx.clip(); ctx.set_source_rgb(0.2, 0.22, 0.3); ctx.paint(); ctx.restore()
        text_outline(ctx, "DEVELOPER CONSOLE", x0 + 40, y0 + 48, 40, rgb=(1, 1, 1), outline=2, align="left")
        ctx.select_font_face("DejaVu Sans Mono", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(36)
        cols = [(0.5, 1.0, 0.55), (0.6, 0.85, 1.0), (1.0, 0.85, 0.3), (0.5, 1.0, 0.55), (0.6, 0.85, 1.0)]
        lines = ["> memory  412 MB", "> ping    38 ms", "> fps     60", "> scripts ok", "> network ok"]
        shown = max(0.0, (t - 0.9) * 4)
        for i, ln in enumerate(lines):
            if i > shown: break
            ctx.set_source_rgb(*cols[i]); ctx.move_to(x0 + 40, y0 + 130 + i * 62)
            ctx.show_text(ln[:int(len(ln) * min(1.0, shown - i))])
        k = ease_out((t - 1.6) / 0.35)
        if k > 0:
            ctx.save(); ctx.translate(x0 + w - 110, y0 + h - 30); ctx.rotate(0.12); ctx.scale(k, k)
            rrect(ctx, -90, -90, 180, 170, 26); fill_stroke(ctx, (0.92, 0.92, 0.96), lw=8)
            rrect(ctx, -90, 60, 180, 20, 10); ctx.set_source_rgb(0.6, 0.6, 0.68); ctx.fill()
            text_outline(ctx, "F9", 0, 24, 80, rgb=(0.1, 0.1, 0.15), outline=1)
            ctx.restore()

def server_rack(ctx, x, y, w, h, t, state):
    """Server rack with blinking lights. state 0..1 = green..red, -1 = all dark."""
    rrect(ctx, x, y, w, h, 18); fill_stroke(ctx, (0.18, 0.19, 0.24), lw=8)
    n = 4; uh = (h - 40) / n
    for i in range(n):
        uy = y + 20 + i * uh
        rrect(ctx, x + 18, uy + 6, w - 36, uh - 12, 8); fill_stroke(ctx, (0.10, 0.11, 0.15), lw=5)
        for j in range(3):
            lx = x + w - 60 - j * 42; ly = uy + uh / 2
            on = math.sin(t * (7 + j * 3) + i * 2.3 + j) > -0.2
            if state < 0: col = (0.12, 0.12, 0.14)
            elif (i * 3 + j) / 12 < state: col = (1.0, 0.2, 0.2) if on else (0.35, 0.05, 0.05)
            else: col = (0.3, 1.0, 0.45) if on else (0.08, 0.3, 0.12)
            ctx.new_path(); ctx.arc(lx, ly, 12, 0, 2 * math.pi); fill_stroke(ctx, col, lw=4)
        ctx.set_source_rgb(0.3, 0.32, 0.4); ctx.set_line_width(6)
        for k in range(4):
            ctx.move_to(x + 45 + k * 30, uy + 22); ctx.line_to(x + 45 + k * 30, uy + uh - 22); ctx.stroke()

def outage_art(ctx, name, t):
    """2021 outage illustrations, drawn between y=620 and y=1250."""
    cx = W / 2
    if name == "dark":
        red = ease_out((t - 0.6) / 1.6)
        for i, x in enumerate((130, 400, 670)):
            k = ease_out((t - 0.12 * i) / 0.4)
            if k <= 0: continue
            ctx.save(); ctx.translate(x + 130, 1230); ctx.scale(1, k); ctx.translate(-(x + 130), -1230)
            server_rack(ctx, x, 700, 260, 530, t + i, red * 1.2 - 0.1 * i)
            ctx.restore()
        if red > 0.6:
            a = (red - 0.6) / 0.4 * (0.6 + 0.4 * (math.sin(t * 10) > 0))
            ctx.save(); ctx.translate(cx, 965)
            ctx.new_path(); ctx.move_to(0, -150); ctx.line_to(170, 140); ctx.line_to(-170, 140); ctx.close_path()
            fill_stroke(ctx, (1.0, 0.8, 0.1), lw=12, alpha=a)
            text_outline(ctx, "!", 0, 110, 210, rgb=(0.1, 0.05, 0.0), outline=1, alpha=a)
            ctx.restore()
    elif name == "clock":
        k = ease_out(t / 0.4)
        ctx.save(); ctx.translate(cx, 850); ctx.scale(0.92 * k, 0.92 * k)
        ctx.new_path(); ctx.arc(0, 0, 250, 0, 2 * math.pi); fill_stroke(ctx, (0.97, 0.97, 0.97), lw=14)
        ctx.set_source_rgb(0.15, 0.15, 0.2)
        for i in range(12):
            a = i * math.pi / 6
            ctx.set_line_width(14 if i % 3 == 0 else 7)
            ctx.move_to(205 * math.sin(a), -205 * math.cos(a)); ctx.line_to(230 * math.sin(a), -230 * math.cos(a)); ctx.stroke()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for ang, ln, lw, col in ((t * 1.0, 120, 22, (0.15, 0.15, 0.2)), (t * 12.0, 190, 12, (0.9, 0.15, 0.2))):
            ctx.set_source_rgb(*col); ctx.set_line_width(lw)
            ctx.move_to(0, 0); ctx.line_to(ln * math.sin(ang), -ln * math.cos(ang)); ctx.stroke()
        ctx.new_path(); ctx.arc(0, 0, 22, 0, 2 * math.pi); fill_stroke(ctx, (0.9, 0.15, 0.2), lw=6)
        ctx.restore()
        for i in range(3):
            a = ease_out((t - 0.8 - i * 0.5) / 0.3)
            if a <= 0: continue
            x = cx + (i - 1) * 300
            ctx.save(); ctx.translate(x, 1170); ctx.scale(a, a)
            rrect(ctx, -130, -48, 260, 96, 48); fill_stroke(ctx, (0.9, 0.2, 0.25), lw=7)
            text_outline(ctx, f"DAY {i + 1}", 0, 22, 58, rgb=(1, 1, 1), outline=6)
            ctx.restore()
    elif name == "rumor":
        k = ease_out(t / 0.4)
        ctx.save(); ctx.translate(cx, 900); ctx.scale(k, k); ctx.rotate(-0.35 + 0.06 * math.sin(t * 3))
        rrect(ctx, -300, -120, 600, 240, 120); fill_stroke(ctx, (0.93, 0.80, 0.55), lw=10)
        ctx.save(); rrect(ctx, -300, -120, 600, 240, 120); ctx.clip()
        ctx.rectangle(60, -130, 260, 260); ctx.set_source_rgb(0.78, 0.80, 0.85); ctx.fill()
        ctx.set_source_rgb(0.6, 0.62, 0.68); ctx.set_line_width(5)
        for i in range(6):
            ctx.move_to(80 + i * 40, -120); ctx.line_to(60 + i * 40, 120); ctx.stroke()
        ctx.restore()
        rrect(ctx, -300, -120, 600, 240, 120); ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(10); ctx.stroke()
        ctx.set_source_rgb(0.75, 0.6, 0.35); ctx.set_line_width(6)
        for i in range(3):
            ctx.move_to(-230 + i * 90, -90); ctx.curve_to(-200 + i * 90, -20, -250 + i * 90, 40, -220 + i * 90, 95); ctx.stroke()
        ctx.restore()
        for i in range(4):
            q = (t * 0.6 + i / 4) % 1
            text_outline(ctx, "?", (170, 910, 260, 820)[i], 1220 - 480 * q, 130, rgb=(0.4, 0.9, 1.0), outline=12,
                         alpha=math.sin(q * math.pi))
    elif name == "database":
        nodes = []
        for i in range(6):
            a = i * math.pi / 3 + math.pi / 6
            nodes.append((cx + 340 * math.cos(a), 910 + 250 * math.sin(a)))
        hot = ease_out((t - 0.8) / 1.0)
        for i, (x, y) in enumerate(nodes):
            q = (t * 1.5 + i / 6) % 1
            ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(16); ctx.move_to(cx, 910); ctx.line_to(x, y); ctx.stroke()
            ctx.set_source_rgb(0.4 + 0.6 * hot, 0.9 - 0.6 * hot, 1.0 - 0.7 * hot); ctx.set_line_width(8)
            ctx.move_to(cx, 910); ctx.line_to(x, y); ctx.stroke()
            ctx.new_path(); ctx.arc(cx + (x - cx) * q, 910 + (y - 910) * q, 13, 0, 2 * math.pi); fill_stroke(ctx, (1, 1, 1), lw=4)
        for i, (x, y) in enumerate(nodes):
            k = ease_out((t - 0.08 * i) / 0.3)
            if k <= 0: continue
            ctx.save(); ctx.translate(x, y); ctx.scale(k, k)
            rrect(ctx, -70, -60, 140, 120, 16); fill_stroke(ctx, (0.22, 0.24, 0.32), lw=7)
            for r in range(2):
                ctx.new_path(); ctx.arc(-35, -22 + r * 44, 10, 0, 2 * math.pi)
                fill_stroke(ctx, (0.3, 1.0, 0.45) if math.sin(t * 8 + i + r) > 0 else (0.1, 0.35, 0.15), lw=3)
            ctx.restore()
        shake = 8 * hot * math.sin(t * 40)
        ctx.save(); ctx.translate(cx + shake, 910)
        ctx.new_path(); ctx.arc(0, 0, 130, 0, 2 * math.pi)
        fill_stroke(ctx, (0.25 + 0.7 * hot, 0.55 - 0.4 * hot, 0.95 - 0.8 * hot), lw=10)
        text_outline(ctx, "C", 0, 52, 150, rgb=(1, 1, 1), outline=10)
        ctx.restore()
        if hot > 0.3:
            for i in range(3):
                q = (t * 1.2 + i / 3) % 1
                ctx.save(); ctx.translate(cx - 60 + 60 * i, 760 - 120 * q)
                ctx.new_path(); ctx.arc(0, 0, 30 + 30 * q, 0, 2 * math.pi)
                ctx.set_source_rgba(0.6, 0.6, 0.65, 0.6 * (1 - q)); ctx.fill(); ctx.restore()
    else:  # back online
        pct = min(100, int(max(0.0, t - 0.4) / 0.35) * 10)
        avatar(ctx, cx, 860, 150, t, face="smile", shirt=(0.2, 0.75, 0.4), arm_wave=1.0 if pct >= 100 else 0.0)
        x0, y0, w, h = 140, 1150, W - 280, 90
        rrect(ctx, x0, y0, w, h, 45); fill_stroke(ctx, (0.12, 0.12, 0.18), stroke=(1, 1, 1), lw=7)
        if pct > 0:
            ctx.save(); rrect(ctx, x0, y0, w, h, 45); ctx.clip()
            ctx.rectangle(x0, y0, w * pct / 100, h); ctx.set_source_rgb(0.3, 0.9, 0.45); ctx.fill(); ctx.restore()
            rrect(ctx, x0, y0, w, h, 45); ctx.set_source_rgb(1, 1, 1); ctx.set_line_width(7); ctx.stroke()
        text_outline(ctx, f"{pct}%", cx, y0 + 66, 64, rgb=(1, 1, 1), outline=8)

TIMELINE_DEFAULT = [2006, 2012, 2014, 2016, 2023]
LOGO_TIMELINE = [2004, 2006, 2017, 2018, 2022]

def logo_art(ctx, name, t):
    """Generic design-studio art for logo history (no real logo is drawn)."""
    cx, cy = W / 2, 820
    # easel canvas
    ctx.save(); ctx.translate(cx, cy); ctx.rotate(0.03 * math.sin(t * 1.5))
    ctx.set_source_rgb(0.45, 0.28, 0.12); ctx.set_line_width(26); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(-230, 120); ctx.line_to(-300, 380); ctx.stroke(); ctx.move_to(230, 120); ctx.line_to(300, 380); ctx.stroke()
    rrect(ctx, -330, -230, 660, 380, 24); fill_stroke(ctx, (0.97, 0.96, 0.92), lw=10)
    k = ease_out((t - 0.3) / 0.6)
    if name == "letters":
        cols = [(0.9, 0.2, 0.2), (0.2, 0.6, 0.95), (0.2, 0.75, 0.3), (0.95, 0.75, 0.1), (0.6, 0.3, 0.85)]
        for i in range(5):
            a = ease_out((t - 0.2 - i * 0.15) / 0.3)
            if a > 0:
                text_outline(ctx, "Aa", -240 + i * 120, -10 + 10 * math.sin(t * 3 + i), 76, rgb=cols[i], outline=6, alpha=a, bold=False)
        text_outline(ctx, "ARIAL", 0, 110, 70, rgb=(0.2, 0.2, 0.2), outline=0, alpha=max(k, 0.01))
    elif name == "launch":
        for i, col in enumerate([(0.9, 0.2, 0.2), (0.2, 0.5, 0.95), (0.95, 0.8, 0.1)]):
            hgt = 80 + 50 * i
            brick(ctx, -230 + i * 160, 90 - hgt * k, 130, max(hgt * k, 1), col)
        ctx.save(); ctx.translate(200, -60 - 160 * ((t * 0.6) % 1)); ctx.rotate(-0.4)
        ctx.move_to(0, -70); ctx.line_to(35, 20); ctx.line_to(-35, 20); ctx.close_path(); fill_stroke(ctx, (0.9, 0.9, 0.95), lw=6)
        ctx.restore()
    elif name == "tilt":
        rrect(ctx, -300, -200, 600, 320, 18); ctx.set_source_rgb(0.86, 0.1, 0.14); ctx.fill()
        ctx.save(); ctx.translate(0, -40); ctx.rotate(0.26 * k + 0.05 * math.sin(t * 3))
        text_outline(ctx, "O", 0, 70, 200, rgb=(1, 1, 1), outline=10)
        ctx.restore()
        text_outline(ctx, "TILTED O", 0, 115, 56, rgb=(1, 1, 1), outline=6, alpha=max(k, 0.01))
    elif name == "mono":
        sw = 0.5 + 0.5 * math.sin(t * 2)
        rrect(ctx, -300, -200, 300, 320, 18); ctx.set_source_rgb(0.86 * (1 - k), 0.1 * (1 - k), 0.14 * (1 - k)); ctx.fill()
        rrect(ctx, 0, -200, 300, 320, 18); ctx.set_source_rgb(1, 1, 1); ctx.fill()
        text_outline(ctx, "BLACK", -150, -20, 60, rgb=(1, 1, 1), outline=0, alpha=max(k, 0.01))
        text_outline(ctx, "WHITE", 150, -20, 60, rgb=(0, 0, 0), outline=0, alpha=max(k, 0.01))
    else:  # font
        s_ = 1 + 0.06 * math.sin(t * 4)
        ctx.save(); ctx.scale(s_, s_)
        text_outline(ctx, "Aa", 0, 30, 220, rgb=(0.12, 0.12, 0.14), outline=0)
        ctx.restore()
        text_outline(ctx, "GOTHAM", 0, 120, 60, rgb=(0.3, 0.3, 0.35), outline=0, alpha=max(k, 0.01))
    ctx.restore()
    # paint brush
    bx, by = cx + 400 + 15 * math.sin(t * 4), cy - 230 + 30 * math.cos(t * 4)
    ctx.save(); ctx.translate(bx, by); ctx.rotate(0.7)
    rrect(ctx, -14, 0, 28, 200, 12); fill_stroke(ctx, (0.85, 0.55, 0.2), lw=6)
    rrect(ctx, -20, -40, 40, 50, 8); fill_stroke(ctx, (0.75, 0.75, 0.8), lw=6)
    ctx.move_to(-20, -40); ctx.line_to(0, -100); ctx.line_to(20, -40); ctx.close_path(); fill_stroke(ctx, (1.0, 0.85, 0.2), lw=6)
    ctx.restore()

def paw(ctx, x, y, s, col, alpha=1.0):
    ctx.save(); ctx.translate(x, y)
    ctx.new_path(); ctx.save(); ctx.scale(1.0, 0.85); ctx.arc(0, s * 0.35, s * 0.5, 0, 2 * math.pi); ctx.restore()
    fill_stroke(ctx, col, lw=s * 0.08, alpha=alpha)
    for dx, dy in ((-0.55, -0.25), (-0.2, -0.6), (0.2, -0.6), (0.55, -0.25)):
        ctx.new_path(); ctx.arc(dx * s, dy * s, s * 0.2, 0, 2 * math.pi); fill_stroke(ctx, col, lw=s * 0.07, alpha=alpha)
    ctx.restore()

def pet_art(ctx, name, t):
    """Pet-game story art, drawn between y=590 and y=1250."""
    cx = W / 2
    k = ease_out(t / 0.4)
    if name == "house":
        ctx.save(); ctx.translate(cx, 960); ctx.scale(k, k)
        rrect(ctx, -260, -120, 520, 360, 14); fill_stroke(ctx, (0.98, 0.85, 0.6), lw=12)
        ctx.new_path(); ctx.move_to(-320, -100); ctx.line_to(0, -360); ctx.line_to(320, -100); ctx.close_path()
        fill_stroke(ctx, (0.85, 0.25, 0.3), lw=12)
        rrect(ctx, -60, 80, 120, 160, 10); fill_stroke(ctx, (0.55, 0.32, 0.15), lw=10)
        for wx in (-190, 110):
            rrect(ctx, wx, -50, 80, 80, 8); fill_stroke(ctx, (0.6, 0.85, 1.0), lw=8)
        ctx.restore()
        for i in range(2):
            a = ease_out((t - 0.6 - 0.3 * i) / 0.4)
            if a > 0:
                avatar(ctx, cx + (-370 if i == 0 else 370), 1110, 70 if i == 0 else 48, t + i,
                       shirt=[(0.3, 0.6, 1.0), (1.0, 0.5, 0.7)][i], arm_wave=1.0 if i == 1 else 0.0)
    elif name == "egg":
        crack = ease_out((t - 0.8) / 0.5)
        ctx.save(); ctx.translate(cx, 920); ctx.scale(k, k)
        if crack < 1:
            egg_shape(ctx, 0, 0, 260, (0.55, 0.85, 0.55), (1.0, 1.0, 1.0), rot=(0.18 * math.sin(t * 14)) * (1 - crack))
        ctx.restore()
        if crack > 0:
            ctx.save(); ctx.translate(cx, 950 - 60 * crack); ctx.scale(crack, crack)
            paw(ctx, 0, 0, 230, (1.0, 0.75, 0.3))
            ctx.restore()
            for i in range(10):
                a = i * math.pi / 5 + t
                r = 360 * crack
                ctx.save(); ctx.translate(cx + r * math.cos(a), 920 + r * 0.8 * math.sin(a)); ctx.rotate(t * 2 + i)
                ctx.set_source_rgba(1, 1, 0.6, 0.85)
                for j in range(4):
                    ctx.rotate(math.pi / 2); ctx.move_to(0, 0); ctx.line_to(9, 34); ctx.line_to(-9, 34)
                ctx.fill(); ctx.restore()
    elif name == "visits":
        g = ease_out(t / 1.8)
        val = int(10_000_000_000 * g)
        rrect(ctx, 90, 760, W - 180, 260, 30); fill_stroke(ctx, (0.08, 0.1, 0.16), stroke=(1, 1, 1), lw=10)
        fit_text(ctx, f"{val:,}", cx, 935, 110, max_w=840, rgb=(0.4, 1.0, 0.55), outline=10)
        text_outline(ctx, "VISITS", cx, 1150, 90, rgb=(1, 1, 1), outline=10)
        for i in range(6):
            yy = 700 - ((t * 60 + i * 35) % 90)
            paw(ctx, 160 + i * 152, yy, 26, (1.0, 0.75, 0.3), alpha=0.7)
    elif name == "crown":
        ctx.save(); ctx.translate(cx, 880 + 15 * math.sin(t * 3)); ctx.scale(k, k); ctx.rotate(0.05 * math.sin(t * 2))
        ctx.new_path(); ctx.move_to(-280, 160); ctx.line_to(-300, -140); ctx.line_to(-150, 0); ctx.line_to(0, -220)
        ctx.line_to(150, 0); ctx.line_to(300, -140); ctx.line_to(280, 160); ctx.close_path()
        fill_stroke(ctx, (1.0, 0.8, 0.15), lw=12)
        for gx, col in ((-150, (0.9, 0.2, 0.3)), (0, (0.3, 0.6, 1.0)), (150, (0.3, 0.85, 0.4))):
            ctx.new_path(); ctx.arc(gx, 90, 34, 0, 2 * math.pi); fill_stroke(ctx, col, lw=7)
        ctx.restore()
        text_outline(ctx, "#1", cx, 1210, 140, rgb=(1, 1, 1), outline=14)
    else:  # crowd + ocean egg
        ctx.save(); ctx.translate(cx, 760); ctx.scale(k * 0.9, k * 0.9)
        egg_shape(ctx, 0, 0, 170, (0.2, 0.55, 0.95), (0.6, 0.95, 1.0), rot=0.12 * math.sin(t * 4))
        ctx.restore()
        ctx.set_source_rgba(0.3, 0.7, 1.0, 0.5); ctx.new_path(); ctx.move_to(0, 1010)
        for i in range(25): ctx.line_to(i * 46, 1000 + 18 * math.sin(t * 3 + i * 0.7))
        ctx.line_to(W, 1250); ctx.line_to(0, 1250); ctx.close_path(); ctx.fill()
        shirts = [(0.95, 0.3, 0.3), (0.3, 0.6, 1.0), (0.35, 0.85, 0.4), (0.7, 0.35, 0.95), (1.0, 0.6, 0.2)]
        for row in range(2):
            for i in range(6 - row):
                a = ease_out((t - 0.1 * (i + row * 6)) / 0.3)
                if a <= 0: continue
                avatar(ctx, 140 + i * 160 + row * 80, 1030 + row * 120 + 6 * math.sin(t * 5 + i), 46, t + i,
                       shirt=shirts[(i + row) % 5], arm_wave=1.0 if (i + row) % 2 == 0 else 0.0)

def cell_bars(ctx, x0, x1, y0, y1, alpha=1.0, n=7):
    rrect(ctx, x0, y0, x1 - x0, 34, 8); fill_stroke(ctx, (0.55, 0.58, 0.65), lw=8, alpha=alpha)
    rrect(ctx, x0, y1 - 34, x1 - x0, 34, 8); fill_stroke(ctx, (0.55, 0.58, 0.65), lw=8, alpha=alpha)
    for i in range(n):
        bx = x0 + 20 + i * (x1 - x0 - 60) / (n - 1)
        rrect(ctx, bx, y0 + 30, 22, y1 - y0 - 60, 8); fill_stroke(ctx, (0.7, 0.72, 0.8), lw=7, alpha=alpha)

def police_car(ctx, x, y, s, t):
    ctx.save(); ctx.translate(x, y); ctx.scale(s, s)
    rrect(ctx, -170, -40, 340, 90, 24); fill_stroke(ctx, (0.1, 0.12, 0.2), lw=8)
    rrect(ctx, -100, -100, 200, 70, 18); fill_stroke(ctx, (0.95, 0.95, 1.0), lw=8)
    on = int(t * 6) % 2
    rrect(ctx, -50, -128, 46, 28, 6); fill_stroke(ctx, (1.0, 0.15, 0.15) if on else (0.4, 0.05, 0.05), lw=5)
    rrect(ctx, 4, -128, 46, 28, 6); fill_stroke(ctx, (0.2, 0.4, 1.0) if not on else (0.05, 0.1, 0.4), lw=5)
    for wx in (-100, 100):
        ctx.new_path(); ctx.arc(wx, 55, 38, 0, 2 * math.pi); fill_stroke(ctx, (0.15, 0.15, 0.15), lw=7)
    ctx.restore()

def jail_art(ctx, name, t):
    """Prison-break game art, drawn between y=590 and y=1250."""
    cx = W / 2
    k = ease_out(t / 0.4)
    if name == "bars":
        avatar(ctx, cx, 960, 150, t, face="shock", shirt=(1.0, 0.55, 0.1), pants=(1.0, 0.45, 0.05))
        open_k = ease_out((t - 1.2) / 0.6)
        ctx.save(); ctx.translate(-420 * open_k, 0)
        cell_bars(ctx, 150, 930, 640, 1250, alpha=k)
        ctx.restore()
    elif name == "duo":
        for i, (dx, col) in enumerate(((-210, (0.3, 0.6, 1.0)), (210, (0.95, 0.35, 0.3)))):
            a = ease_out((t - 0.25 * i) / 0.4)
            if a > 0:
                avatar(ctx, cx + dx, 960, 140 * a, t + i, shirt=col, arm_wave=1.0 if i == 1 else 0.0)
        text_outline(ctx, "x2", cx, 1240, 110, rgb=(1, 1, 1), outline=12, alpha=k)
    elif name == "chase":
        police_car(ctx, cx - 180 + 40 * math.sin(t * 2), 1110, 1.0 * k, t)
        run = (t * 120) % 60
        avatar(ctx, cx + 300, 860, 95, t * 2, face="shock", shirt=(1.0, 0.55, 0.1), pants=(1.0, 0.45, 0.05))
        ctx.set_source_rgba(1, 1, 1, 0.6); ctx.set_line_width(10)
        for i in range(3):
            yy = 800 + i * 60
            ctx.move_to(cx + 120 - run, yy); ctx.line_to(cx + 190 - run, yy); ctx.stroke()
        avatar(ctx, cx - 280, 820, 80, t, shirt=(0.15, 0.25, 0.6), pants=(0.1, 0.1, 0.2))
    elif name == "crowd":
        g = ease_out(t / 1.6)
        rrect(ctx, 140, 640, W - 280, 200, 30); fill_stroke(ctx, (0.08, 0.1, 0.16), stroke=(1, 1, 1), lw=10)
        fit_text(ctx, f"{int(70000 * g):,}", cx, 780, 120, max_w=720, rgb=(0.4, 1.0, 0.55), outline=10)
        shirts = [(1.0, 0.55, 0.1), (0.15, 0.25, 0.6), (0.35, 0.85, 0.4), (0.7, 0.35, 0.95), (0.95, 0.3, 0.3)]
        for row in range(2):
            for i in range(6 - row):
                a = ease_out((t - 0.1 * (i + row * 6)) / 0.3)
                if a <= 0: continue
                avatar(ctx, 140 + i * 160 + row * 80, 980 + row * 130 + 6 * math.sin(t * 5 + i), 46, t + i,
                       shirt=shirts[(i + row) % 5], arm_wave=1.0 if (i + row) % 2 == 0 else 0.0)
    elif name == "likes":
        ctx.save(); ctx.translate(cx, 900 + 12 * math.sin(t * 3)); ctx.scale(k, k); ctx.rotate(-0.08 * math.sin(t * 2))
        rrect(ctx, -230, -40, 120, 300, 20); fill_stroke(ctx, (0.2, 0.55, 1.0), lw=12)
        rrect(ctx, -90, -40, 320, 300, 50); fill_stroke(ctx, (0.2, 0.55, 1.0), lw=12)
        ctx.new_path(); ctx.move_to(-80, -20); ctx.line_to(10, -250); ctx.curve_to(90, -260, 110, -190, 80, -40)
        ctx.close_path(); fill_stroke(ctx, (0.2, 0.55, 1.0), lw=12)
        ctx.restore()
        for i in range(8):
            a = i * math.pi / 4 + t
            r = 400 * k
            ctx.save(); ctx.translate(cx + r * math.cos(a), 900 + r * 0.75 * math.sin(a)); ctx.rotate(t * 2 + i)
            ctx.set_source_rgba(1, 1, 0.6, 0.85)
            for j in range(4):
                ctx.rotate(math.pi / 2); ctx.move_to(0, 0); ctx.line_to(9, 34); ctx.line_to(-9, 34)
            ctx.fill(); ctx.restore()
    else:  # visits
        g = ease_out(t / 1.8)
        rrect(ctx, 90, 760, W - 180, 260, 30); fill_stroke(ctx, (0.08, 0.1, 0.16), stroke=(1, 1, 1), lw=10)
        fit_text(ctx, f"{int(7_000_000_000 * g):,}", cx, 935, 110, max_w=840, rgb=(0.4, 1.0, 0.55), outline=10)
        text_outline(ctx, "PLAYS", cx, 1150, 90, rgb=(1, 1, 1), outline=10)
        police_car(ctx, -200 + ((t * 300) % (W + 400)), 680, 0.45, t)

def town_house(ctx, x, y, s, wall, roof, alpha=1.0):
    ctx.save(); ctx.translate(x, y); ctx.scale(s, s)
    rrect(ctx, -130, -60, 260, 180, 10); fill_stroke(ctx, wall, lw=9, alpha=alpha)
    ctx.new_path(); ctx.move_to(-160, -50); ctx.line_to(0, -180); ctx.line_to(160, -50); ctx.close_path()
    fill_stroke(ctx, roof, lw=9, alpha=alpha)
    rrect(ctx, -30, 40, 60, 80, 6); fill_stroke(ctx, (0.55, 0.32, 0.15), lw=7, alpha=alpha)
    for wx in (-100, 50):
        rrect(ctx, wx, -25, 50, 50, 6); fill_stroke(ctx, (0.6, 0.85, 1.0), lw=6, alpha=alpha)
    ctx.restore()

def town_car(ctx, x, y, s, body):
    ctx.save(); ctx.translate(x, y); ctx.scale(s, s)
    rrect(ctx, -180, -40, 360, 90, 30); fill_stroke(ctx, body, lw=8)
    ctx.new_path(); ctx.move_to(-110, -38); ctx.line_to(-60, -105); ctx.line_to(70, -105); ctx.line_to(120, -38); ctx.close_path()
    fill_stroke(ctx, (0.7, 0.9, 1.0), lw=8)
    for wx in (-105, 105):
        ctx.new_path(); ctx.arc(wx, 55, 40, 0, 2 * math.pi); fill_stroke(ctx, (0.15, 0.15, 0.15), lw=7)
        ctx.new_path(); ctx.arc(wx, 55, 16, 0, 2 * math.pi); fill_stroke(ctx, (0.75, 0.75, 0.8), lw=4)
    ctx.restore()

def town_art(ctx, name, t):
    """Roleplay-town story art, drawn between y=590 and y=1250."""
    cx = W / 2
    k = ease_out(t / 0.4)
    if name == "house":
        cols = [((0.98, 0.85, 0.6), (0.85, 0.25, 0.3)), ((0.75, 0.9, 0.75), (0.25, 0.45, 0.85)),
                ((0.95, 0.75, 0.85), (0.45, 0.3, 0.2))]
        for i, dx in enumerate((-330, 330)):
            a = ease_out((t - 0.3 - 0.2 * i) / 0.4)
            if a > 0: town_house(ctx, cx + dx, 1080, 0.75 * a, *cols[i + 1])
        town_house(ctx, cx, 960, 1.6 * k, *cols[0])
        ctx.set_source_rgb(0.2, 0.55, 0.25); ctx.rectangle(0, 1180, W, 70); ctx.fill()
        a = ease_out((t - 0.8) / 0.4)
        if a > 0:
            avatar(ctx, cx - 120 + 240 * min(1, (t - 0.8) / 2.5), 1120, 55 * a, t * 2, shirt=(0.95, 0.4, 0.3))
    elif name == "car":
        ctx.set_source_rgb(0.25, 0.25, 0.3); ctx.rectangle(0, 1080, W, 170); ctx.fill()
        ctx.set_source_rgb(1, 0.9, 0.3)
        for i in range(7):
            ctx.rectangle(((i * 200 - t * 400) % (W + 200)) - 100, 1160, 110, 16); ctx.fill()
        town_car(ctx, cx, 1040 + 4 * math.sin(t * 20), 1.3 * k, (0.95, 0.2, 0.3))
        bubbles = [("HI!", -300, 700), ("LET'S GO!", 230, 660)]
        for i, (txt, dx, yy) in enumerate(bubbles):
            a = ease_out((t - 0.5 - 0.5 * i) / 0.3)
            if a <= 0: continue
            ctx.save(); ctx.translate(cx + dx, yy); ctx.scale(a, a)
            ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(64)
            w = TE(ctx, txt).width + 70
            rrect(ctx, -w / 2, -60, w, 110, 40); fill_stroke(ctx, (1, 1, 1), lw=7)
            ctx.new_path(); ctx.move_to(-20, 48); ctx.line_to(0, 90); ctx.line_to(25, 48); ctx.close_path(); fill_stroke(ctx, (1, 1, 1), lw=7)
            ctx.set_source_rgb(1, 1, 1); ctx.rectangle(-30, 38, 60, 14); ctx.fill()
            ctx.set_source_rgb(0.1, 0.1, 0.15); ctx.move_to(-TE(ctx, txt).width / 2, 18); ctx.show_text(txt)
            ctx.restore()
    elif name == "crowd":
        g = ease_out(t / 1.6)
        rrect(ctx, 110, 640, W - 220, 200, 30); fill_stroke(ctx, (0.08, 0.1, 0.16), stroke=(1, 1, 1), lw=10)
        fit_text(ctx, f"{int(1_000_000 * g):,}", cx, 780, 120, max_w=780, rgb=(0.4, 1.0, 0.55), outline=10)
        shirts = [(0.95, 0.3, 0.3), (0.3, 0.6, 1.0), (0.35, 0.85, 0.4), (0.7, 0.35, 0.95), (1.0, 0.6, 0.2)]
        for row in range(2):
            for i in range(6 - row):
                a = ease_out((t - 0.1 * (i + row * 6)) / 0.3)
                if a <= 0: continue
                avatar(ctx, 140 + i * 160 + row * 80, 980 + row * 130 + 6 * math.sin(t * 5 + i), 46, t + i,
                       shirt=shirts[(i + row) % 5], arm_wave=1.0 if (i + row) % 2 == 0 else 0.0)
    elif name == "sold":
        town_house(ctx, cx - 120, 980, 1.3 * k, (0.98, 0.85, 0.6), (0.85, 0.25, 0.3))
        ctx.set_source_rgb(0.2, 0.55, 0.25); ctx.rectangle(0, 1150, W, 100); ctx.fill()
        a = ease_out((t - 0.7) / 0.35)
        if a > 0:
            ctx.save(); ctx.translate(cx + 300, 1180); ctx.rotate(0.08 * math.sin(t * 3) * a)
            rrect(ctx, -14, -330 * a, 28, 330 * a, 6); fill_stroke(ctx, (0.55, 0.35, 0.2), lw=6)
            ctx.translate(0, -330 * a); ctx.scale(a, a)
            rrect(ctx, -150, -20, 300, 140, 16); fill_stroke(ctx, (0.9, 0.1, 0.15), stroke=(1, 1, 1), lw=8)
            text_outline(ctx, "SOLD", 0, 80, 84, rgb=(1, 1, 1), outline=6)
            ctx.restore()
    else:  # visits
        g = ease_out(t / 1.8)
        rrect(ctx, 70, 760, W - 140, 260, 30); fill_stroke(ctx, (0.08, 0.1, 0.16), stroke=(1, 1, 1), lw=10)
        fit_text(ctx, f"{int(90_000_000_000 * g):,}", cx, 935, 110, max_w=880, rgb=(0.4, 1.0, 0.55), outline=10)
        text_outline(ctx, "VISITS", cx, 1150, 90, rgb=(1, 1, 1), outline=10)
        for i in range(6):
            town_house(ctx, ((i * 220 + t * 120) % (W + 220)) - 110, 680, 0.3,
                       (0.98, 0.85, 0.6), [(0.85, 0.25, 0.3), (0.25, 0.45, 0.85), (0.3, 0.7, 0.35)][i % 3])

def horror_door(ctx, x, y, s, num, open_k=0.0, alpha=1.0):
    """Hotel door, bottom-centre at (x, y)."""
    ctx.save(); ctx.translate(x, y); ctx.scale(s, s)
    rrect(ctx, -170, -460, 340, 460, 14); fill_stroke(ctx, (0.25, 0.15, 0.08), lw=10, alpha=alpha)
    rrect(ctx, -140, -430, 280, 430, 8); fill_stroke(ctx, (0.02, 0.02, 0.03), lw=6, alpha=alpha)
    if open_k > 0:
        ctx.new_path(); ctx.arc(-40, -250, 18, 0, 2 * math.pi); ctx.arc(40, -250, 18, 0, 2 * math.pi)
        ctx.set_source_rgba(1, 1, 1, alpha * min(1, open_k * 2)); ctx.fill()
    w = 280 * (1 - 0.8 * open_k)
    rrect(ctx, -140, -430, w, 430, 8); fill_stroke(ctx, (0.55, 0.33, 0.17), lw=8, alpha=alpha)
    rrect(ctx, -140 + w * 0.5 - 60, -370, 120, 60, 10); fill_stroke(ctx, (0.85, 0.7, 0.3), lw=5, alpha=alpha)
    text_outline(ctx, num, -140 + w * 0.5, -322, 46, rgb=(0.15, 0.1, 0.05), outline=0, alpha=alpha)
    ctx.new_path(); ctx.arc(-140 + w - 30, -210, 14, 0, 2 * math.pi); fill_stroke(ctx, (0.9, 0.8, 0.3), lw=4, alpha=alpha)
    ctx.restore()

def horror_art(ctx, name, t):
    """Hotel horror story art, drawn between y=590 and y=1250."""
    cx = W / 2
    k = ease_out(t / 0.4)
    flick = 0.75 + 0.25 * (math.sin(t * 23) > -0.85)
    if name == "door":
        g = cairo.RadialGradient(cx, 760, 40, cx, 760, 520)
        g.add_color_stop_rgba(0, 1.0, 0.85, 0.5, 0.35 * flick); g.add_color_stop_rgba(1, 1.0, 0.85, 0.5, 0)
        ctx.set_source(g); ctx.paint()
        horror_door(ctx, cx, 1230, 1.25 * k, "001", open_k=ease_out((t - 1.0) / 1.2))
        avatar(ctx, cx - 340, 1110, 70, t, face="shock", shirt=(0.3, 0.6, 1.0))
    elif name in ("visits", "billion"):
        target = 86_000_000 if name == "visits" else 3_000_000_000
        g = ease_out(t / 1.8)
        rrect(ctx, 80, 640, W - 160, 230, 30); fill_stroke(ctx, (0.08, 0.06, 0.1), stroke=(1, 1, 1), lw=10)
        fit_text(ctx, f"{int(target * g):,}", cx, 800, 120, max_w=840, rgb=(0.4, 1.0, 0.55), outline=10)
        n = 5
        for i in range(n):
            a = ease_out((t - 0.2 - 0.15 * i) / 0.4)
            if a > 0:
                horror_door(ctx, 150 + i * (W - 300) / (n - 1), 1240, 0.5 * a, f"{(i + 1) * 10:03d}",
                            open_k=0.6 if (int(t * 3) + i) % 3 == 0 else 0.0)
    elif name == "hotel":
        bx, by, bw, bh = cx - 340, 700, 680, 540
        ctx.save(); ctx.translate(0, (1 - k) * 300)
        rrect(ctx, bx, by, bw, bh, 12); fill_stroke(ctx, (0.35, 0.18, 0.15), lw=10)
        for r in range(3):
            for c in range(4):
                lit = (r * 4 + c + int(t * 2)) % 5 != 0
                rrect(ctx, bx + 50 + c * 155, by + 50 + r * 120, 110, 80, 8)
                fill_stroke(ctx, (1.0, 0.85, 0.4) if lit else (0.1, 0.08, 0.1), lw=6)
        rrect(ctx, cx - 70, by + bh - 150, 140, 150, 8); fill_stroke(ctx, (0.55, 0.33, 0.17), lw=7)
        rrect(ctx, cx - 230, by - 110, 460, 110, 20); fill_stroke(ctx, (0.6, 0.1, 0.15), stroke=(1, 1, 1), lw=8)
        text_outline(ctx, "HOTEL", cx, by - 25, 84, rgb=(1.0, 0.9, 0.5), outline=6, alpha=flick)
        ctx.restore()
        for i in range(8):
            a = i * math.pi / 4 + t
            r = 430 * k
            ctx.save(); ctx.translate(cx + r * math.cos(a), 950 + r * 0.6 * math.sin(a)); ctx.rotate(t * 2 + i)
            ctx.set_source_rgba(1, 1, 0.6, 0.8)
            for j in range(4):
                ctx.rotate(math.pi / 2); ctx.move_to(0, 0); ctx.line_to(8, 30); ctx.line_to(-8, 30)
            ctx.fill(); ctx.restore()
    else:  # mines
        ctx.set_source_rgb(0.22, 0.16, 0.12); ctx.rectangle(0, 1130, W, 120); ctx.fill()
        ctx.set_source_rgb(0.6, 0.6, 0.65); ctx.set_line_width(10)
        for yy in (1150, 1210):
            ctx.move_to(0, yy); ctx.line_to(W, yy); ctx.stroke()
        for i in range(10):
            xx = ((i * 130 - t * 200) % (W + 130)) - 65
            ctx.set_source_rgb(0.4, 0.26, 0.15); ctx.rectangle(xx, 1140, 30, 80); ctx.fill()
        for px in (150, W - 150):
            ctx.set_source_rgb(0.45, 0.3, 0.15); ctx.rectangle(px - 25, 640, 50, 500); ctx.fill()
        ctx.rectangle(110, 620, W - 220, 50); ctx.fill()
        for i, px in enumerate((330, W - 330)):
            sw = 20 * math.sin(t * 2 + i)
            ctx.set_source_rgb(0.2, 0.2, 0.2); ctx.set_line_width(5); ctx.move_to(px, 670); ctx.line_to(px + sw, 760); ctx.stroke()
            g = cairo.RadialGradient(px + sw, 780, 5, px + sw, 780, 160)
            g.add_color_stop_rgba(0, 1.0, 0.8, 0.3, 0.6 * flick); g.add_color_stop_rgba(1, 1.0, 0.8, 0.3, 0)
            ctx.set_source(g); ctx.paint()
            ctx.new_path(); ctx.arc(px + sw, 780, 24, 0, 2 * math.pi); fill_stroke(ctx, (1.0, 0.85, 0.4), lw=5)
        cart_x = -300 + ease_out(t / 1.6) * (cx + 300)
        ctx.save(); ctx.translate(cart_x, 1080)
        ctx.new_path(); ctx.move_to(-170, -110); ctx.line_to(170, -110); ctx.line_to(130, 30); ctx.line_to(-130, 30); ctx.close_path()
        fill_stroke(ctx, (0.45, 0.45, 0.5), lw=9)
        for wx in (-90, 90):
            ctx.new_path(); ctx.arc(wx, 50, 32, 0, 2 * math.pi); fill_stroke(ctx, (0.15, 0.15, 0.15), lw=7)
        ctx.restore()
        avatar(ctx, cart_x, 930, 70, t, face="shock", shirt=(0.3, 0.6, 1.0))

TOWER_COLS = [(0.95, 0.3, 0.3), (0.3, 0.7, 1.0), (0.4, 0.9, 0.45), (1.0, 0.8, 0.2), (0.75, 0.4, 1.0), (1.0, 0.55, 0.2)]

def tower_stack(ctx, x, ybot, w, sec_h, n, seed=0, alpha=1.0, grow=1.0):
    """Obby tower of n coloured sections, bottom-centre at (x, ybot)."""
    rng = random.Random(seed)
    for i in range(n):
        a = max(0.0, min(1.0, grow * n - i))
        if a <= 0: break
        y = ybot - (i + 1) * sec_h
        col = TOWER_COLS[rng.randrange(len(TOWER_COLS))]
        rrect(ctx, x - w / 2, y, w, sec_h - 6, 10); fill_stroke(ctx, col, lw=7, alpha=alpha * a)
        for j in range(3):
            px = x - w / 2 + 25 + rng.random() * (w - 110)
            rrect(ctx, px, y + sec_h * 0.45, 60, 18, 5); fill_stroke(ctx, (1, 1, 1), lw=4, alpha=alpha * a * 0.9)
        if rng.random() < 0.5:
            ctx.set_source_rgba(1, 0.15, 0.1, alpha * a); ctx.rectangle(x - w / 2 + 10, y + sec_h * 0.75, w - 20, 10); ctx.fill()

def tower_art(ctx, name, t):
    """Tower obby story art, drawn between y=590 and y=1250."""
    cx = W / 2
    k = ease_out(t / 0.5)
    if name == "launch":
        tower_stack(ctx, cx, 1250, 380, 95, 6, seed=3, grow=ease_out(t / 1.4))
        avatar(ctx, cx - 330, 1180, 70, t, face="smile", shirt=(0.3, 0.6, 1.0))
        rrect(ctx, cx + 210, 1150, 200, 100, 16); fill_stroke(ctx, (0.1, 0.1, 0.1), stroke=(1, 1, 1), lw=6)
        text_outline(ctx, "2018", cx + 310, 1222, 62, rgb=(1.0, 0.85, 0.2), outline=0)
    elif name == "fall":
        tower_stack(ctx, cx, 1250, 380, 95, 6, seed=8)
        cyc = (t % 2.4) / 2.4
        if cyc < 0.45:
            ay = 690 + 40 * math.sin(cyc * 20); face = "smile"
        else:
            ay = 690 + (cyc - 0.45) / 0.55 * 480; face = "shock"
        ax = cx + 290
        avatar(ctx, ax, ay, 65, t, face=face, shirt=(0.9, 0.3, 0.3))
        # crossed-out checkpoint flag
        fx, fy = cx - 400, 900
        ctx.set_source_rgb(0.85, 0.85, 0.9); ctx.set_line_width(10); ctx.move_to(fx, fy + 200); ctx.line_to(fx, fy); ctx.stroke()
        ctx.new_path(); ctx.move_to(fx, fy); ctx.line_to(fx + 120, fy + 40); ctx.line_to(fx, fy + 80); ctx.close_path()
        fill_stroke(ctx, (0.3, 0.9, 0.4), lw=6)
        a = ease_out((t - 0.6) / 0.3)
        if a > 0:
            ctx.set_source_rgba(1, 0.1, 0.1, a); ctx.set_line_width(22); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.move_to(fx - 70, fy - 30); ctx.line_to(fx + 150, fy + 230); ctx.stroke()
            ctx.move_to(fx + 150, fy - 30); ctx.line_to(fx - 70, fy + 230); ctx.stroke()
    elif name == "random":
        for i, (ox, seed) in enumerate(((-300, 11), (0, 22), (300, 33))):
            sd = seed + int(t * 1.5)
            tower_stack(ctx, cx + ox, 1250, 220, 72, 7, seed=sd, grow=ease_out((t - 0.2 * i) / 0.8))
        q = 1 + 0.1 * math.sin(t * 6)
        text_outline(ctx, "?", cx - 300, 690, 120 * q, rgb=(1, 1, 1), outline=10)
        text_outline(ctx, "?", cx + 300, 690, 120 * q, rgb=(1, 1, 1), outline=10)
    elif name == "award":
        g = cairo.RadialGradient(cx, 900, 40, cx, 900, 480)
        g.add_color_stop_rgba(0, 1.0, 0.85, 0.3, 0.45); g.add_color_stop_rgba(1, 1.0, 0.85, 0.3, 0)
        ctx.set_source(g); ctx.paint()
        ctx.save(); ctx.translate(cx, 1240); ctx.scale(k, k)
        rrect(ctx, -170, -90, 340, 90, 12); fill_stroke(ctx, (0.35, 0.22, 0.12), lw=8)
        rrect(ctx, -40, -230, 80, 150, 8); fill_stroke(ctx, (1.0, 0.8, 0.2), lw=8)
        ctx.new_path(); ctx.move_to(-190, -560); ctx.line_to(190, -560); ctx.curve_to(190, -300, 80, -230, 0, -230)
        ctx.curve_to(-80, -230, -190, -300, -190, -560); ctx.close_path(); fill_stroke(ctx, (1.0, 0.8, 0.2), lw=10)
        for sx in (-1, 1):
            ctx.new_path(); ctx.arc(sx * 200, -470, 70, -math.pi / 2, math.pi / 2) if sx > 0 else ctx.arc_negative(-200, -470, 70, -math.pi / 2, math.pi / 2)
            ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(28); ctx.stroke_preserve()
            ctx.set_source_rgb(1.0, 0.8, 0.2); ctx.set_line_width(14); ctx.stroke()
        tower_stack(ctx, 0, -300, 90, 50, 4, seed=5)
        ctx.restore()
        for i in range(8):
            a = i * math.pi / 4 + t
            r = 440 * k
            ctx.save(); ctx.translate(cx + r * math.cos(a), 900 + r * 0.6 * math.sin(a)); ctx.rotate(t * 2 + i)
            ctx.set_source_rgba(1, 1, 0.6, 0.8)
            for j in range(4):
                ctx.rotate(math.pi / 2); ctx.move_to(0, 0); ctx.line_to(8, 30); ctx.line_to(-8, 30)
            ctx.fill(); ctx.restore()
    else:  # visits
        g = ease_out(t / 1.8)
        rrect(ctx, 80, 640, W - 160, 230, 30); fill_stroke(ctx, (0.08, 0.06, 0.1), stroke=(1, 1, 1), lw=10)
        fit_text(ctx, f"{int(29_700_000_000 * g):,}", cx, 800, 110, max_w=840, rgb=(0.4, 1.0, 0.55), outline=10)
        for i in range(5):
            a = ease_out((t - 0.2 - 0.15 * i) / 0.4)
            if a > 0:
                tower_stack(ctx, 150 + i * (W - 300) / 4, 1250, 150, 60, 5, seed=40 + i, alpha=a)

def float_island(ctx, x, y, s, alpha=1.0):
    """Floating green island, top surface centred at (x, y); s = scale."""
    ctx.save(); ctx.translate(x, y); ctx.scale(s, s)
    ctx.new_path(); ctx.move_to(-380, 0); ctx.line_to(380, 0); ctx.line_to(240, 80); ctx.line_to(90, 140)
    ctx.line_to(-60, 125); ctx.line_to(-250, 75); ctx.close_path(); fill_stroke(ctx, (0.55, 0.36, 0.2), lw=9, alpha=alpha)
    rrect(ctx, -400, -40, 800, 60, 16); fill_stroke(ctx, (0.35, 0.78, 0.35), lw=9, alpha=alpha)
    ctx.restore()

def disaster_building(ctx, x, y, kind, alpha=1.0):
    """Simple map building standing on y."""
    if kind == 0:   # office tower
        rrect(ctx, x - 110, y - 330, 220, 330, 8); fill_stroke(ctx, (0.6, 0.8, 0.95), lw=8, alpha=alpha)
        for r in range(4):
            for c in range(2):
                rrect(ctx, x - 80 + c * 90, y - 300 + r * 75, 70, 50, 5); fill_stroke(ctx, (0.25, 0.45, 0.7), lw=4, alpha=alpha)
    elif kind == 1:  # house
        town_house(ctx, x, y - 120, 1.0, (0.98, 0.85, 0.6), (0.85, 0.25, 0.3), alpha=alpha)
    else:            # barn / ranch
        rrect(ctx, x - 150, y - 200, 300, 200, 8); fill_stroke(ctx, (0.8, 0.2, 0.15), lw=8, alpha=alpha)
        ctx.new_path(); ctx.move_to(x - 170, y - 190); ctx.line_to(x, y - 310); ctx.line_to(x + 170, y - 190); ctx.close_path()
        fill_stroke(ctx, (0.6, 0.12, 0.1), lw=8, alpha=alpha)
        rrect(ctx, x - 50, y - 120, 100, 120, 6); fill_stroke(ctx, (0.95, 0.95, 0.9), lw=6, alpha=alpha)

def disaster_art(ctx, sc, t):
    """Disaster-survival story art, drawn between y=590 and y=1250."""
    name = sc.get("icon")
    cx = W / 2
    k = ease_out(t / 0.5)
    bob = 10 * math.sin(t * 1.5)
    if name == "launch":
        float_island(ctx, cx, 1060 + bob, 1.0 * k)
        # spawn tower
        ctx.save(); ctx.translate(cx - 160, 1030 + bob); ctx.scale(k, k)
        for sx in (-50, 50):
            rrect(ctx, sx - 14, -280, 28, 280, 6); fill_stroke(ctx, (0.6, 0.6, 0.65), lw=6)
        rrect(ctx, -110, -320, 220, 50, 10); fill_stroke(ctx, (0.75, 0.75, 0.8), lw=7)
        ctx.restore()
        a = ease_out((t - 0.5) / 0.4)
        if a > 0:
            avatar(ctx, cx - 160, 1030 + bob - 320 - 62, 38 * a, t, shirt=(0.3, 0.6, 1.0), arm_wave=1.0)
        ctx.save(); ctx.translate(cx + 220, 860); ctx.scale(k, k); ctx.rotate(0.06 * math.sin(t * 2))
        rrect(ctx, -140, -140, 280, 280, 26); fill_stroke(ctx, (0.97, 0.97, 0.97), lw=9)
        ctx.save(); rrect(ctx, -140, -140, 280, 280, 26); ctx.clip()
        ctx.rectangle(-140, -140, 280, 80); ctx.set_source_rgb(0.9, 0.15, 0.2); ctx.fill(); ctx.restore()
        rrect(ctx, -140, -140, 280, 280, 26); ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(9); ctx.stroke()
        text_outline(ctx, "DEC", 0, -82, 52, rgb=(1, 1, 1), outline=6)
        text_outline(ctx, "2011", 0, 80, 100, rgb=(0.15, 0.15, 0.2), outline=1)
        ctx.restore()
    elif name == "island":
        float_island(ctx, cx, 1090 + bob, 1.05 * k)
        kind = int(t * 1.6) % 3 if t < 1.6 else 2
        disaster_building(ctx, cx + 120, 1050 + bob, kind, alpha=k)
        # teleport sparkle + avatar
        a = ease_out((t - 0.4) / 0.4)
        if a > 0:
            avatar(ctx, cx - 250, 1050 + bob - 110, 55 * a, t, shirt=(0.95, 0.4, 0.3))
            for i in range(6):
                q = (t * 1.2 + i / 6) % 1
                ctx.set_source_rgba(0.6, 0.95, 1.0, (1 - q) * a)
                ctx.new_path(); ctx.arc(cx - 250 + 90 * math.cos(i + t), 1050 + bob - 110 - 160 * q, 10, 0, 2 * math.pi); ctx.fill()
        # countdown bubble
        n = max(0, 20 - int(max(0.0, t - 0.6) * 4))
        ctx.save(); ctx.translate(cx - 260, 720); ctx.scale(k, k)
        ctx.new_path(); ctx.arc(0, 0, 105, 0, 2 * math.pi); fill_stroke(ctx, (0.1, 0.1, 0.15), stroke=(1, 1, 1), lw=8)
        ctx.new_path(); ctx.arc(0, 0, 90, -math.pi / 2, -math.pi / 2 + 2 * math.pi * n / 20)
        ctx.set_source_rgb(1.0, 0.8, 0.2); ctx.set_line_width(14); ctx.stroke()
        text_outline(ctx, str(n), 0, 30, 90, rgb=(1, 1, 1), outline=6)
        ctx.restore()
    elif name == "storm":
        gr = cairo.RadialGradient(cx, 900, 60, cx, 900, 620)
        gr.add_color_stop_rgba(0, 0.15, 0.15, 0.22, 0.6 * k); gr.add_color_stop_rgba(1, 0.15, 0.15, 0.22, 0)
        ctx.set_source(gr); ctx.paint()
        float_island(ctx, cx, 1110 + bob, 1.05)
        # rain
        ctx.set_source_rgba(0.6, 1.0, 0.5, 0.7); ctx.set_line_width(5)
        for i in range(26):
            rx = (i * 97 + t * 120) % W; ry = 620 + ((i * 53 + t * 700) % 480)
            ctx.move_to(rx, ry); ctx.line_to(rx - 12, ry + 40); ctx.stroke()
        # tornado
        tx = cx + 180 * math.sin(t * 0.9)
        for i in range(9):
            yy = 700 + i * 50; rw = 200 - i * 19
            sx = tx + 25 * math.sin(t * 5 + i * 0.8)
            ctx.save(); ctx.translate(sx, yy); ctx.scale(1, 0.28)
            ctx.new_path(); ctx.arc(0, 0, rw, 0, 2 * math.pi); ctx.restore()
            ctx.set_source_rgba(0.78, 0.78, 0.85, 0.85); ctx.fill_preserve(); ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(5); ctx.stroke()
        # meteors
        for i in range(3):
            q = (t * 0.7 + i / 3) % 1
            mx = 120 + i * 380 - 250 * q; my = 600 + 480 * q
            ctx.set_source_rgba(1.0, 0.5, 0.1, 0.6); ctx.set_line_width(22); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.move_to(mx + 90, my - 90); ctx.line_to(mx, my); ctx.stroke()
            ctx.new_path(); ctx.arc(mx, my, 30, 0, 2 * math.pi); fill_stroke(ctx, (0.55, 0.35, 0.25), lw=6)
        avatar(ctx, cx - 300, 1110 + bob - 110, 55, t, face="shock", shirt=(0.3, 0.6, 1.0))
    else:  # visits counter
        target = int(sc.get("count", 1_000_000_000))
        g = ease_out(t / 1.8)
        rrect(ctx, 80, 640, W - 160, 230, 30); fill_stroke(ctx, (0.08, 0.1, 0.16), stroke=(1, 1, 1), lw=10)
        fit_text(ctx, f"{int(target * g):,}", cx, 800, 110, max_w=840, rgb=(0.4, 1.0, 0.55), outline=10)
        float_island(ctx, cx, 1110 + bob, 0.8)
        for i, dx in enumerate((-180, 0, 180)):
            a = ease_out((t - 0.3 - 0.2 * i) / 0.4)
            if a > 0:
                avatar(ctx, cx + dx, 1080 + bob - 100, 45 * a, t + i,
                       shirt=[(0.95, 0.3, 0.3), (0.3, 0.6, 1.0), (0.35, 0.85, 0.4)][i], arm_wave=1.0 if i != 1 else 0.0)

def timeline_strip(ctx, year, t, stops=None):
    """Year timeline at y=1215 with the current stop highlighted."""
    TIMELINE = stops or TIMELINE_DEFAULT
    x0, x1, y = 120, W - 120, 1215
    ctx.set_source_rgb(0, 0, 0); ctx.set_line_width(22); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(x0, y); ctx.line_to(x1, y); ctx.stroke()
    ctx.set_source_rgb(0.85, 0.85, 0.9); ctx.set_line_width(10); ctx.move_to(x0, y); ctx.line_to(x1, y); ctx.stroke()
    for yr in TIMELINE:
        x = x0 + (yr - TIMELINE[0]) / (TIMELINE[-1] - TIMELINE[0]) * (x1 - x0)
        cur = yr == year; done = year is not None and yr <= year
        r = 26 * (1 + 0.15 * math.sin(t * 6)) if cur else 16
        ctx.new_path(); ctx.arc(x, y, r, 0, 2 * math.pi)
        fill_stroke(ctx, (1.0, 0.85, 0.2) if cur else ((0.3, 0.85, 0.45) if done else (0.4, 0.4, 0.5)), lw=6)

# ---------------- scenes ----------------
FLOATERS = [(random.Random(i).random(), random.Random(i * 7 + 1).random(), random.Random(i * 13 + 2).uniform(40, 140)) for i in range(18)]

def draw_bg(ctx, typ, t):
    c1, c2 = PALETTES.get(typ, PALETTES["generic"])
    g = cairo.LinearGradient(0, 0, 0, H)
    g.add_color_stop_rgb(0, *c1); g.add_color_stop_rgb(1, *c2)
    ctx.set_source(g); ctx.paint()
    for fx, fy, sz in FLOATERS:
        yy = (fy * H - t * 60 * (sz / 80)) % (H + 200) - 100
        xx = fx * W + math.sin(t + fy * 10) * 30
        ctx.save(); ctx.translate(xx, yy); ctx.rotate(t * 0.3 + fx * 6)
        rrect(ctx, -sz / 2, -sz / 2, sz, sz, sz * 0.15)
        ctx.set_source_rgba(1, 1, 1, 0.06); ctx.fill(); ctx.restore()

def draw_scene(ctx, sc, t, dur):
    typ = sc.get("type", "generic")
    cx, cy = W / 2, 930
    p = t / max(dur, 0.01)
    if typ == "hook":
        avatar(ctx, cx, cy + 120, 260, t, face="shock", shirt=(0.6, 0.2, 0.9))
        for i in range(5):
            a = t * 1.2 + i * 2 * math.pi / 5
            r = 420 + 30 * math.sin(t * 3 + i)
            sz = 130 + 20 * math.sin(t * 4 + i)
            text_outline(ctx, "?", cx + r * math.cos(a), cy - 50 + r * 0.7 * math.sin(a), sz,
                         rgb=(0.4, 0.9, 1.0), outline=12)
    elif typ == "retro":
        mx, my, mw, mh = cx - 380, 560, 760, 600
        rrect(ctx, mx, my, mw, mh, 40); fill_stroke(ctx, (0.85, 0.82, 0.72), lw=10)
        rrect(ctx, mx + 50, my + 50, mw - 100, mh - 150, 20); fill_stroke(ctx, (0.15, 0.25, 0.35), lw=8)
        # old game world on screen
        ctx.save(); rrect(ctx, mx + 50, my + 50, mw - 100, mh - 150, 20); ctx.clip()
        ctx.set_source_rgb(0.55, 0.75, 0.95); ctx.paint()
        ctx.set_source_rgb(0.5, 0.5, 0.5); ctx.rectangle(mx, my + 330, mw, 200); ctx.fill()
        for i, col in enumerate([(0.9, 0.2, 0.2), (0.2, 0.6, 0.9), (0.95, 0.8, 0.1)]):
            hgt = 60 + 50 * i + 20 * math.sin(t * 2 + i)
            ctx.set_source_rgb(*col); ctx.rectangle(mx + 140 + i * 170, my + 330 - hgt, 110, hgt); ctx.fill()
        ctx.restore()
        rrect(ctx, cx - 120, my + mh, 240, 90, 10); fill_stroke(ctx, (0.75, 0.72, 0.62), lw=8)
        reveal = ease_out((t - 0.8) / 0.5)
        if reveal > 0:
            ctx.save(); ctx.translate(cx, 1330); ctx.scale(0.6 + 0.4 * reveal, 0.6 + 0.4 * reveal)
            text_outline(ctx, "DYNABLOCKS", 0, 0, 120, rgb=(1.0, 0.85, 0.2), outline=14, alpha=reveal)
            text_outline(ctx, "2004", 0, 120, 80, rgb=(1, 1, 1), outline=10, alpha=reveal)
            ctx.restore()
    elif typ == "build":
        cols = [(0.95, 0.25, 0.25), (0.2, 0.8, 0.3), (0.95, 0.8, 0.1), (0.25, 0.45, 0.95), (0.9, 0.5, 0.1)]
        for i in range(8):
            land = 0.25 * i
            k = ease_out((t - land) / 0.4)
            if k <= 0: continue
            bx = 120 + (i % 4) * 220
            by = 1380 - (i // 4) * 120
            brick(ctx, bx, by - (1 - k) * 900, 200, 100, cols[i % 5])
        txt = ["ROBOTS", "+", "BLOCKS", "=", "ROBLOX"]
        for i, w in enumerate(txt):
            a = ease_out((t - 0.3 - i * 0.35) / 0.3)
            if a > 0:
                text_outline(ctx, w, cx, 500 + i * 140, 120 if len(w) > 1 else 100,
                             rgb=(1, 1, 1) if i < 4 else (1.0, 0.85, 0.1), outline=14, alpha=a)
    elif typ == "currency":
        coin(ctx, cx - 220, 900 + 20 * math.sin(t * 3), 170, (0.1, 0.7, 0.3), "R$")
        fade = 1 - ease_out((t - dur * 0.55) / 0.8)
        ticket(ctx, cx + 230, 900 + 20 * math.sin(t * 3 + 1), 320, 170, alpha=max(fade, 0), rot=0.15)
        text_outline(ctx, "R$  +  TIX", cx, 620, 110, rgb=(1, 1, 1), outline=14)
        if fade < 0.95:
            text_outline(ctx, "TIX REMOVED: 2016", cx, 1250, 90, rgb=(1.0, 0.35, 0.3), outline=12, alpha=1 - fade)
    elif typ == "oof":
        ex = ease_out((t - dur * 0.35) / 0.6)
        avatar(ctx, cx, cy + 150, 230, t, face="shock", explode=ex)
        if ex > 0:
            sc_ = 1 + 0.15 * math.sin(t * 12)
            ctx.save(); ctx.translate(cx, 560); ctx.scale(sc_, sc_)
            text_outline(ctx, "OOF!", 0, 0, 220, rgb=(1.0, 0.9, 0.2), outline=18, alpha=ex)
            ctx.restore()
            text_outline(ctx, "REPLACED IN 2022", cx, 1430, 80, rgb=(1, 1, 1), outline=10, alpha=ex)
    elif typ == "hardhat":
        avatar(ctx, cx, cy + 120, 270, t, face="smile", shirt=(0.85, 0.1, 0.1), hat=True)
        for i in range(8):
            a = i * math.pi / 4 + t
            r = 470 + 25 * math.sin(t * 5 + i)
            ctx.save(); ctx.translate(cx + r * math.cos(a), cy + r * math.sin(a)); ctx.rotate(t * 2)
            ctx.set_source_rgba(1, 1, 0.6, 0.8)
            for j in range(4):
                ctx.rotate(math.pi / 2); ctx.move_to(0, 0); ctx.line_to(8, 30); ctx.line_to(-8, 30)
            ctx.fill(); ctx.restore()
        text_outline(ctx, "BUILDERMAN", cx, 520, 120, rgb=(1.0, 0.9, 0.2), outline=14)
    elif typ in ("record", "rule", "removed", "myth", "truth", "platform", "event", "evo", "creator", "cmd", "outage", "logo", "pet", "jail", "town", "horror", "tower", "disaster"):
        if typ == "disaster":
            disaster_art(ctx, sc, t)
        elif typ == "tower":
            tower_art(ctx, sc.get("icon"), t)
        elif typ == "horror":
            horror_art(ctx, sc.get("icon"), t)
        elif typ == "town":
            town_art(ctx, sc.get("icon"), t)
        elif typ == "jail":
            jail_art(ctx, sc.get("icon"), t)
        elif typ == "pet":
            pet_art(ctx, sc.get("icon"), t)
        elif typ == "logo":
            logo_art(ctx, sc.get("icon"), t)
            try: yr = int(sc.get("big", ""))
            except ValueError: yr = None
            timeline_strip(ctx, yr, t, LOGO_TIMELINE)
        elif typ == "outage":
            outage_art(ctx, sc.get("icon"), t)
            k = ease_out((t - dur * 0.6) / 0.25) if sc.get("stamp") else 0
            if k > 0:
                ctx.save(); ctx.translate(cx, 900); ctx.rotate(-0.16); ctx.scale(1.8 - 0.8 * k, 1.8 - 0.8 * k)
                rrect(ctx, -330, -100, 660, 200, 24); fill_stroke(ctx, (0.85, 0.08, 0.12), stroke=(1, 1, 1), lw=12, alpha=k)
                fit_text(ctx, sc["stamp"], 0, 45, 125, max_w=580, rgb=(1, 1, 1), outline=8, alpha=k)
                ctx.restore()
        elif typ == "cmd":
            chat_bar(ctx, sc.get("cmd", ""), t)
            cmd_art(ctx, sc.get("icon"), t)
        elif typ == "creator":
            creator_art(ctx, sc.get("icon"), t)
        elif typ == "evo":
            evo_art(ctx, sc.get("icon"), t)
        elif typ == "event":
            event_art(ctx, sc.get("icon"), t)
        elif typ == "platform":
            platform_art(ctx, sc.get("icon"), t)
            try: yr = int(sc.get("big", ""))
            except ValueError: yr = None
            timeline_strip(ctx, yr, t)
        elif typ in ("myth", "truth"):
            myth_art(ctx, sc.get("icon"), t)
            k = ease_out((t - dur * 0.6) / 0.25) if sc.get("stamp") else 0
            if k > 0:
                ctx.save(); ctx.translate(cx, 900); ctx.rotate(-0.16); ctx.scale(1.8 - 0.8 * k, 1.8 - 0.8 * k)
                rrect(ctx, -330, -100, 660, 200, 24); fill_stroke(ctx, (0.85, 0.08, 0.12), stroke=(1, 1, 1), lw=12, alpha=k)
                fit_text(ctx, sc["stamp"], 0, 45, 125, max_w=580, rgb=(1, 1, 1), outline=8, alpha=k)
                ctx.restore()
        elif typ == "removed":
            removed_art(ctx, sc.get("icon"), t)
            k = ease_out((t - dur * 0.55) / 0.25)
            if k > 0:
                ctx.save(); ctx.translate(cx, 900); ctx.rotate(-0.16); ctx.scale(1.8 - 0.8 * k, 1.8 - 0.8 * k)
                rrect(ctx, -390, -100, 780, 200, 24); fill_stroke(ctx, (0.85, 0.08, 0.12), stroke=(1, 1, 1), lw=12, alpha=k)
                fit_text(ctx, sc.get("stamp", "REMOVED"), 0, 45, 125, max_w=700, rgb=(1, 1, 1), outline=8, alpha=k)
                ctx.restore()
        elif typ == "rule":
            rule_art(ctx, sc.get("icon"), t, dur)
        else:
            k = ease_out(t / 0.4)
            ctx.save(); ctx.translate(cx, 890); ctx.scale(k, k); record_icon(ctx, sc.get("icon"), t); ctx.restore()
        a = ease_out((t - 0.5) / 0.4)
        if a > 0:
            fit_text(ctx, sc.get("big", ""), cx, 510 - 30 * (1 - a), 120, rgb=(1.0, 0.85, 0.2), outline=14, alpha=a)
        a = ease_out((t - 1.0) / 0.4)
        if a > 0:
            fit_text(ctx, sc.get("sub", ""), cx, 1340, 76, rgb=(1, 1, 1), outline=12, alpha=a)
    elif typ == "outro":
        avatar(ctx, cx, cy + 150, 250, t, face="smile", arm_wave=1.0, shirt=(0.2, 0.75, 0.4))
        pulse = 1 + 0.06 * math.sin(t * 6)
        ctx.save(); ctx.translate(cx, 560); ctx.scale(pulse, pulse)
        rrect(ctx, -330, -90, 660, 160, 80); fill_stroke(ctx, (1.0, 0.1, 0.2), lw=10)
        text_outline(ctx, "FOLLOW", 0, 35, 110, rgb=(1, 1, 1), outline=10)
        ctx.restore()
    else:
        avatar(ctx, cx, cy + 120, 250, t, face="smile")
        if sc.get("big"):
            text_outline(ctx, sc["big"], cx, 560, 110, rgb=(1.0, 0.85, 0.2), outline=14)

    badge = sc.get("badge")
    if badge:
        a = max(ease_out(t / 0.3), 0.01)
        ctx.save(); ctx.translate(cx, 300); ctx.scale(a, a)
        ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(80)
        w = TE(ctx, badge).width + 100
        rrect(ctx, -w / 2, -75, w, 130, 30); fill_stroke(ctx, (0.1, 0.1, 0.1), stroke=(1, 1, 1), lw=6)
        text_outline(ctx, badge, 0, 18, 80, rgb=(1, 1, 1), outline=4)
        ctx.restore()

def word_times(text, dur):
    words = text.split()
    weights = [len(w) + 2 for w in words]
    tot = sum(weights); acc = 0; out = []
    for w, wt in zip(words, weights):
        out.append((w, acc / tot * dur, (acc + wt) / tot * dur)); acc += wt
    return out

def draw_captions(ctx, wt, t):
    # find current word, show its chunk of 3 words
    idx = 0
    for i, (_, s, e) in enumerate(wt):
        if t >= s: idx = i
    start = (idx // 3) * 3
    chunk = wt[start:start + 3]
    size = 96
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(size)
    words = [w.upper() for w, _, _ in chunk]
    space = TE(ctx, " ").x_advance
    widths = [TE(ctx, w).x_advance for w in words]
    total = sum(widths) + space * (len(words) - 1)
    scale = min(1.0, (W - 80) / max(total, 1))
    y = 1590
    ctx.save(); ctx.translate(W / 2, y); ctx.scale(scale, scale)
    x = -total / 2
    for i, w in enumerate(words):
        cur = (start + i) == idx
        pop = 1.0
        if cur:
            pop = 1 + 0.12 * (1 - ease_out((t - wt[idx][1]) / 0.12))
        ctx.save(); ctx.translate(x + widths[i] / 2, 0); ctx.scale(pop, pop)
        text_outline(ctx, w, 0, 0, size, rgb=(1.0, 0.88, 0.1) if cur else (1, 1, 1), outline=16)
        ctx.restore()
        x += widths[i] + space
    ctx.restore()

# ---------------- main ----------------
def main(script_path, out_path):
    spec = json.load(open(script_path))
    scenes = spec["scenes"]
    clips, sr = tts(scenes, out_path + ".tts.npz")
    stills = [float(x) for x in os.environ.get("STILLS", "").split(",") if x]
    gap = 0.25
    durs = [len(c) / sr + gap for c in clips]
    total = sum(durs) + 0.4
    audio = np.zeros(int(total * sr) + sr, dtype=np.float32)
    starts = []; pos = 0.0
    wh = whoosh(sr)
    for c, d in zip(clips, durs):
        starts.append(pos)
        i = int(pos * sr)
        audio[i:i + len(wh)] += wh
        j = int((pos + 0.08) * sr)
        audio[j:j + len(c)] += c
        pos += d
    audio = np.clip(audio / max(1e-6, np.abs(audio).max()) * 0.95, -1, 1)
    wav = out_path + ".wav"; sf.write(wav, audio, sr)

    nframes = int(total * FPS)
    if stills:
        frames = [int(x * FPS) for x in stills]
    else:
        frames = range(nframes)
    ff = None if stills else subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out_path],
                          stdin=subprocess.PIPE)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    wts = [word_times(sc["text"], len(c) / sr) for sc, c in zip(scenes, clips)]
    si = 0
    for f in frames:
        t = f / FPS
        si = 0
        while si + 1 < len(scenes) and t >= starts[si + 1]: si += 1
        lt = t - starts[si]
        ctx.save()
        punch = 1 + 0.08 * (1 - ease_out(lt / 0.35))
        ctx.translate(W / 2, H / 2); ctx.scale(punch, punch); ctx.translate(-W / 2, -H / 2)
        draw_bg(ctx, scenes[si].get("type", "generic"), t)
        draw_scene(ctx, scenes[si], lt, durs[si])
        ctx.restore()
        draw_captions(ctx, wts[si], max(0.0, lt - 0.08))
        surf.flush()
        if stills:
            surf.write_to_png(f"still_{t:.1f}.png"); continue
        ff.stdin.write(bytes(surf.get_data()))
    if stills: return
    ff.stdin.close(); ff.wait()
    os.remove(wav)
    print("done", out_path, round(total, 1), "s")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
