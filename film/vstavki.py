#!/usr/bin/env python3
"""Вставки для шуточного фильма: отсчёт плёнки, титры, папка дела, доска улик, новости.

Сейчас собирает ролик-пример film/primer.mp4 на фото-заглушках. Все тексты и фото
лежат в функции scenario() внизу: чтобы сделать вставки под свой фильм, меняйте их.

Подготовка (один раз):
    pip install numpy scipy pillow opencv-python-headless uharfbuzz imageio-ffmpeg
    npm install --prefix ~/.cache/film-fonts @expo-google-fonts/{oswald,old-standard-tt,\
pt-mono,caveat,pacifico,rubik-distressed,golos-text}

Запуск:
    python film/vstavki.py                      # собрать ролик
    python film/vstavki.py --kadry 1.2,8.9,20   # сохранить отдельные кадры для проверки
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import uharfbuzz as hb
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

W, H, FPS, SR = 1920, 1080, 25, 48000
HERE = Path(__file__).resolve().parent
FONTS = Path(os.environ.get("FILM_FONTS", Path.home() / ".cache/film-fonts")) / "node_modules/@expo-google-fonts"
FONT = {
    "serif": "old-standard-tt/700Bold/OldStandardTT_700Bold.ttf",
    "italic": "old-standard-tt/400Regular_Italic/OldStandardTT_400Regular_Italic.ttf",
    "mono": "pt-mono/400Regular/PTMono_400Regular.ttf",
    "hand": "caveat/700Bold/Caveat_700Bold.ttf",
    "script": "pacifico/400Regular/Pacifico_400Regular.ttf",
    "stamp": "rubik-distressed/400Regular/RubikDistressed_400Regular.ttf",
    "cond": "oswald/700Bold/Oswald_700Bold.ttf",
    "cond_m": "oswald/500Medium/Oswald_500Medium.ttf",
    "sans": "golos-text/600SemiBold/GolosText_600SemiBold.ttf",
}


# ------------------------------------------------------------------ текст

@lru_cache(None)
def _shaper(name):
    face = hb.Face(hb.Blob.from_file_path(str(FONTS / FONT[name])))
    return hb.Font(face), face.upem


@lru_cache(None)
def glyph_run(text, name, size, track=0):
    """Позиции букв с кернингом: Pillow без raqm кернинг из GPOS не применяет."""
    font, upem = _shaper(name)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"kern": True, "liga": False, "clig": False, "calt": False})
    k, x, out = size / upem, 0.0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        out.append((text[info.cluster], x + pos.x_offset * k))
        x += pos.x_advance * k + track
    return tuple(out), x - track


@lru_cache(None)
def text_mask(text, name, size, track=0):
    """Маска строки и координаты её начала (левый край, базовая линия) внутри маски."""
    s = 2
    glyphs, adv = glyph_run(text, name, size, track)
    font = ImageFont.truetype(str(FONTS / FONT[name]), size * s, layout_engine=ImageFont.Layout.BASIC)
    asc, desc = font.getmetrics()
    pad = size // 2
    w, h = int(adv) + 2 * pad + 2, (asc + desc) // s + 2 * pad
    m = Image.new("L", (w * s, h * s), 0)
    d = ImageDraw.Draw(m)
    for ch, x in glyphs:
        d.text(((pad + x) * s, pad * s + asc), ch, font=font, fill=255, anchor="ls")
    return m.resize((w, h), Image.LANCZOS), pad, pad + asc // s, adv


def put(img, text, name, size, x, y, color, align="l", track=0, alpha=1.0):
    """Печатает строку на картинке; (x, y) — точка на базовой линии."""
    m, px, base, adv = text_mask(text, name, size, track)
    x -= {"l": 0, "c": adv / 2, "r": adv}[align]
    if alpha < 1:
        m = m.point(lambda v: int(v * alpha))
    img.paste(color, (round(x - px), round(y - base)), m)
    return adv


def text_width(text, name, size, track=0):
    return glyph_run(text, name, size, track)[1]


# ------------------------------------------------------------------ картинка

def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def out_cubic(t):
    return 1 - (1 - min(max(t, 0.0), 1.0)) ** 3


def lerp(a, b, t):
    return a + (b - a) * t


def noise(h, w, scales, seed):
    """Сумма шумов разной крупности: [(sx, sy, сила), ...]."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    for sx, sy, amp in scales:
        n = rng.standard_normal((int(h / sy) + 3, int(w / sx) + 3)).astype(np.float32)
        out += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return out


def textured(h, w, color, scales, seed):
    base = np.float32(color)[None, None] * (1 + noise(h, w, scales, seed)[..., None] / 100)
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def shadowed_paste(world, spr, cx, cy, angle=0.0, blur=18, offset=(10, 16), dark=0.45):
    """Кладёт RGBA-предмет на фон с поворотом и мягкой тенью; (cx, cy) — центр."""
    room = Image.new("RGBA", (spr.width + 8, spr.height + 8), (0, 0, 0, 0))  # запас, чтобы край сгладился
    room.paste(spr, (4, 4))
    spr = room.rotate(angle, expand=True, resample=Image.BICUBIC)
    x, y = round(cx - spr.width / 2), round(cy - spr.height / 2)
    m = 3 * blur
    sh = Image.new("L", (spr.width + 2 * m, spr.height + 2 * m), 0)
    sh.paste(spr.getchannel("A").point(lambda v: int(v * dark)), (m, m))
    world.paste((12, 8, 6), (x - m + offset[0], y - m + offset[1]), sh.filter(ImageFilter.GaussianBlur(blur)))
    world.paste(spr, (x, y), spr)


def photo(path, w, h, fx=0.5, fy=0.5, zoom=1.0):
    """Фото, обрезанное под рамку w×h; (fx, fy) — куда смотреть, zoom — крупность."""
    im = Image.open(path).convert("RGB")
    k = max(w / im.width, h / im.height) * zoom
    cw, ch = w / k, h / k
    x = max(0.0, min(fx * im.width - cw / 2, im.width - cw))
    y = max(0.0, min(fy * im.height - ch / 2, im.height - ch))
    return im.resize((w, h), Image.LANCZOS, box=(x, y, x + cw, y + ch))


def camera(world, cx, cy, zoom=1.0, angle=0.0):
    """Кадр W×H из большого полотна: центр (cx, cy), масштаб, поворот в радианах."""
    a, b = np.cos(angle) / zoom, np.sin(angle) / zoom
    m = np.float32([[a, -b, cx - a * W / 2 + b * H / 2], [b, a, cy - b * W / 2 - a * H / 2]])
    return cv2.warpAffine(world, m, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def over(frame, spr, x, y, alpha=1.0):
    """Накладывает RGBA-спрайт на кадр, обрезая по краям."""
    fh, fw = frame.shape[:2]
    h, w = spr.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, fw), min(y + h, fh)
    if x0 >= x1 or y0 >= y1 or alpha <= 0:
        return
    s = spr[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    a = s[..., 3:] * (alpha / 255)
    roi = frame[y0:y1, x0:x1]
    roi[:] = np.clip(roi * (1 - a) + s[..., :3] * a, 0, 255).astype(np.uint8)


def flash(frame, k):
    """Белая вспышка силой 0…1."""
    return cv2.addWeighted(frame, 1 - k, np.full_like(frame, 255), k, 0) if k > 0.01 else frame


YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
RADIUS = np.hypot(XX - W / 2, YY - H / 2)
VIGNETTE = 1 - 0.42 * np.clip(RADIUS / RADIUS.max(), 0, 1)[..., None] ** 2.4
GRAIN = [cv2.resize(np.random.default_rng(n).normal(0, 1, (H // 2, W // 2)).astype(np.float32), (W, H))[..., None]
         for n in range(8)]


def film_look(img, i, grain=1.5, old=False):
    """Зерно и виньетка; old=True добавляет царапины, пыль, мерцание и дрожание кадра."""
    rng = np.random.default_rng(1000 + i)
    out = img.astype(np.float32) * VIGNETTE
    if old:
        out *= 1 + rng.uniform(-0.05, 0.05)
        for _ in range(rng.integers(0, 3)):
            x, w = rng.integers(0, W), rng.integers(1, 3)
            out[:, x:x + w] += rng.choice((-45, 40))
        for _ in range(rng.integers(1, 6)):
            c = (int(rng.integers(0, W)), int(rng.integers(0, H)))
            axes = (int(rng.integers(1, 6)), int(rng.integers(1, 4)))
            v = float(rng.choice((20, 225)))
            cv2.ellipse(out, c, axes, float(rng.uniform(0, 180)), 0, 360, (v, v, v), -1, cv2.LINE_AA)
        m = np.float32([[1, 0, rng.normal(0, 0.9)], [0, 1, rng.normal(0, 1.3)]])
        out = cv2.warpAffine(out, m, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out + GRAIN[i % 8] * grain, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ вставки
# Каждая возвращает функцию (t, номер кадра) -> кадр.

def leader(nums, sec):
    """Обратный отсчёт со старой киноплёнки."""
    ang = np.degrees(np.arctan2(XX - W / 2, H / 2 - YY)) % 360
    marks = Image.new("L", (W * 2, H * 2), 0)
    d = ImageDraw.Draw(marks)
    d.line((0, H, W * 2, H), fill=255, width=6)
    d.line((W, 0, W, H * 2), fill=255, width=6)
    marks = np.asarray(marks.resize((W, H), Image.LANCZOS), np.float32) / 255
    rings = Image.new("L", (W * 2, H * 2), 0)
    d = ImageDraw.Draw(rings)
    for r in (385, 435):
        d.ellipse((W - 2 * r, H - 2 * r, W + 2 * r, H + 2 * r), outline=255, width=18)
    rings = np.asarray(rings.resize((W, H), Image.LANCZOS), np.float32) / 255
    digits = {}
    for n in nums:
        m, px, base, adv = text_mask(str(n), "cond", 620)
        box = m.getbbox()
        layer = Image.new("L", (W, H), 0)
        layer.paste(m, (round(W / 2 - (box[0] + box[2]) / 2), round(H / 2 - (box[1] + box[3]) / 2)))
        digits[n] = np.asarray(layer, np.float32) / 255

    def frame(t, i):
        k = min(int(t / sec), len(nums) - 1)
        p = (t - k * sec) / sec * 360
        g = np.full((H, W), 196, np.float32)
        g[ang < p] *= 0.70
        hand = np.clip(1.6 - np.abs((ang - p + 180) % 360 - 180) * RADIUS * np.pi / 180 / 2, 0, 1)
        g = g * (1 - hand * 0.8)
        g = g * (1 - marks * 0.75)
        g = g * (1 - rings) + 238 * rings
        g = g * (1 - digits[nums[k]]) + 24 * digits[nums[k]]
        return film_look(g[..., None] * np.float32([1.0, 0.965, 0.885]), i, grain=7, old=True)
    return frame


def silent_card(lines, dur):
    """Титр немого кино. lines: (текст, шрифт, кегль, y, секунда появления)."""
    base = Image.new("RGB", (W, H), (13, 12, 11))
    d = ImageDraw.Draw(base)
    ink = (214, 205, 186)
    d.rectangle((74, 74, W - 75, H - 75), outline=ink, width=4)
    d.rectangle((92, 92, W - 93, H - 93), outline=ink, width=1)
    for x in (83, W - 84):
        for y in (83, H - 84):
            d.polygon([(x, y - 27), (x + 27, y), (x, y + 27), (x - 27, y)], fill=(13, 12, 11), outline=ink, width=3)
            d.polygon([(x, y - 11), (x + 11, y), (x, y + 11), (x - 11, y)], fill=ink)

    def frame(t, i):
        im = base.copy()
        for text, name, size, y, at in lines:
            a = ease((t - at) / 0.4)
            if a > 0:
                put(im, text, name, size, W / 2, y, (240, 234, 218), "c", alpha=a)
        img = np.asarray(im, np.float32) * ease((dur - t) / 0.2)
        return film_look(img, i, grain=4.5, old=True)
    return frame


def stamp_sprite(text, size=112, color=(182, 26, 28)):
    """Оттиск печати: рамка, текст, непропечатанные места."""
    m, px, base, adv = text_mask(text, "stamp", size, 6)
    box = m.getbbox()
    w, h = box[2] - box[0] + 90, box[3] - box[1] + 80
    a = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(a).rounded_rectangle((8, 8, w * 2 - 9, h * 2 - 9), 30, outline=255, width=20)
    a = a.resize((w, h), Image.LANCZOS)
    a.paste(255, (45 - box[0], 40 - box[1]), m)
    worn = noise(h, w, [(3, 3, 1.0), (14, 14, 0.9), (60, 60, 0.7)], 5)
    a = np.asarray(a, np.float32) * np.clip(1.25 - np.clip(worn - 0.6, 0, 1) * 1.3, 0, 1) * 0.92
    return np.dstack([np.full((h, w), c, np.float32) for c in color] + [a]).astype(np.uint8)


def folder(title, number, started, finished, stamp, picture, stamp_at):
    """Папка уголовного дела: текст печатается на машинке, потом падает печать."""
    ww, wh = 2120, 1190
    desk = textured(wh, ww, (74, 47, 31), [(420, 5, 13), (900, 26, 11), (2, 2, 4)], 3)
    glow = np.clip(1.25 - np.hypot((np.arange(ww) - ww * .42)[None] / ww, (np.arange(wh) - wh * .35)[:, None] / wh) * 1.35, .25, 1.2)
    desk = Image.fromarray(np.clip(np.asarray(desk, np.float32) * glow[..., None], 0, 255).astype(np.uint8))

    fw, fh = 1500, 930
    cardboard = textured(fh, fw, (206, 172, 121), [(1.5, 1.5, 3.2), (9, 3, 2.4), (60, 60, 2.2), (400, 400, 4)], 8).convert("RGBA")
    spine = textured(fh, 112, (112, 74, 44), [(2, 7, 7), (7, 2, 7), (90, 90, 4)], 9)
    cardboard.paste(spine, (0, 0))
    d = ImageDraw.Draw(cardboard)
    d.line((112, 0, 112, fh), fill=(82, 54, 32), width=4)
    d.line((117, 0, 117, fh), fill=(226, 196, 148), width=2)
    d.rectangle((0, 0, fw - 1, fh - 1), outline=(150, 116, 74), width=3)
    ink, blue = (54, 36, 25), (30, 52, 134)
    put(cardboard, f"ДЕЛО № {number}", "serif", 142, 212, 246, ink, track=4, alpha=0.93)
    d.line((212, 446, 1392, 446), fill=(120, 90, 60), width=3)
    for y, label in ((640, "Начато"), (770, "Окончено")):
        put(cardboard, label, "serif", 62, 212, y, ink, alpha=0.93)
        d.line((212 + 300, y + 8, 212 + 560, y + 8), fill=(120, 90, 60), width=3)
    corner = Image.new("L", (fw, fh), 0)
    ImageDraw.Draw(corner).rounded_rectangle((0, 0, fw - 1, fh - 1), 16, fill=255)
    cardboard.putalpha(corner)

    snap = Image.new("RGBA", (318, 344), (246, 243, 235, 255))
    snap.paste(photo(picture, 286, 286), (16, 16))
    clip = Image.new("RGBA", (120 * 3, 210 * 3), (150, 152, 158, 0))
    cd = ImageDraw.Draw(clip)
    for box, r in (((30, 20, 90, 180), 30), ((42, 44, 78, 164), 18)):
        cd.rounded_rectangle([v * 3 for v in box], r * 3, outline=(150, 152, 158, 255), width=17)
    clip = clip.resize((120, 210), Image.LANCZOS)

    def state(typed, first, second):
        f = cardboard.copy()
        if typed:
            put(f, title[:typed], "mono", 104, 226, 428, (34, 30, 40), alpha=0.9)
        if first:
            put(f, started, "hand", 104, 212 + 340, 640, blue)
        if second:
            put(f, finished, "hand", 104, 212 + 340, 770, blue)
        world = desk.copy()
        shadowed_paste(world, f, ww / 2 + 6, wh / 2 + 24, 1.6, blur=26, offset=(16, 26), dark=0.6)
        shadowed_paste(world, snap, ww / 2 + 560, wh / 2 - 330, -7, blur=9, offset=(5, 8), dark=0.4)
        shadowed_paste(world, clip, ww / 2 + 552, wh / 2 - 478, -9, blur=3, offset=(3, 4), dark=0.35)
        return np.asarray(world)

    cache = {}
    spr = Image.fromarray(stamp_sprite(stamp), "RGBA").rotate(11, expand=True, resample=Image.BICUBIC)
    spr = np.asarray(spr)
    sx, sy = ww / 2 + 402, wh / 2 + 214

    def frame(t, i):
        key = (int(np.clip((t - 0.3) / 0.07, 0, len(title))), t > 1.5, t > 1.95)
        if key not in cache:
            cache.clear()
            cache[key] = state(*key)
        world = cache[key].copy()
        shake = 0.0
        if t > stamp_at - 0.12:
            p = min((t - stamp_at + 0.12) / 0.12, 1)
            s = lerp(1.9, 1.0, p * p)
            piece = cv2.resize(spr, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            x0, y0 = int(sx - piece.shape[1] / 2), int(sy - piece.shape[0] / 2)
            if p < 1:
                over(world, piece, x0, y0, 0.35 + 0.5 * p)
            else:  # краска ложится умножением, бумага под ней видна
                x1, y1 = min(x0 + piece.shape[1], ww), min(y0 + piece.shape[0], wh)
                pc = piece[:y1 - y0, :x1 - x0].astype(np.float32) / 255
                roi = world[y0:y1, x0:x1]
                roi[:] = (roi * (1 - pc[..., 3:] * (1 - pc[..., :3]))).astype(np.uint8)
                dt = t - stamp_at
                shake = 15 * np.exp(-dt * 11) * np.cos(dt * 95)
        return film_look(camera(world, ww / 2 + shake * 0.6, wh / 2 + shake, 1.0 + 0.012 * t), i)
    return frame


def polaroid(picture, caption, w=760, h=960):
    card = textured(h, w, (247, 244, 236), [(2, 2, 0.8), (200, 200, 1.2)], 21).convert("RGBA")
    side = w - 80
    if picture is None:
        inner = textured(side, side, (38, 38, 42), [(3, 3, 5), (240, 240, 8)], 22)
        m, px, base, adv = text_mask("?", "cond", 420)
        b = m.getbbox()
        inner.paste((206, 200, 186), (round(side / 2 - (b[0] + b[2]) / 2), round(side / 2 - (b[1] + b[3]) / 2)), m)
    else:
        inner = photo(picture, side, side)
    card.paste(inner, (40, 40))
    d = ImageDraw.Draw(card)
    d.rectangle((39, 39, 40 + side, 40 + side), outline=(196, 190, 178), width=2)
    d.rectangle((0, 0, w - 1, h - 1), outline=(214, 208, 196), width=2)
    for n, line in enumerate(caption):
        put(card, line, "hand", 82, w / 2, side + 128 + n * 78, (40, 42, 62), "c")
    return card


def note(lines, w, h, color, size=70, ink=(38, 44, 92), step=74, ruled=False):
    """Записка от руки: липкий листок или страница в линейку."""
    p = textured(h, w, color, [(2, 2, 1.0), (160, 160, 2.2)], w).convert("RGBA")
    d = ImageDraw.Draw(p)
    if ruled:
        for y in range(size + 22, h, step):
            d.line((0, y + 12, w, y + 12), fill=(176, 196, 214), width=2)
    for n, line in enumerate(lines):
        put(p, line, "hand", size, 34, size + 22 + n * step, ink)
    return p


def pin(world, x, y, r=21):
    s = 4
    im = Image.new("RGBA", (r * 4 * s, r * 4 * s), (0, 0, 0, 0))
    c = r * 2 * s
    d = ImageDraw.Draw(im)
    for k in range(r * s, 0, -1):
        q = k / (r * s)
        d.ellipse((c - k - (1 - q) * r * s * .3, c - k - (1 - q) * r * s * .3,
                   c + k - (1 - q) * r * s * .3, c + k - (1 - q) * r * s * .3),
                  fill=(int(lerp(255, 158, q)), int(lerp(110, 14, q)), int(lerp(104, 18, q)), 255))
    shadowed_paste(world, im.resize((r * 4, r * 4), Image.LANCZOS), x, y, blur=5, offset=(7, 9), dark=0.6)


def thread(world, a, b, sag):
    """Красная нитка между булавками."""
    t = np.linspace(0, 1, 60)[:, None]
    mid = (np.float32(a) + np.float32(b)) / 2 + np.float32([0, sag])
    pts = (1 - t) ** 2 * np.float32(a) + 2 * t * (1 - t) * mid + t ** 2 * np.float32(b)
    arr = np.asarray(world).copy()
    sh = np.zeros(arr.shape[:2], np.uint8)
    cv2.polylines(sh, [np.int32((pts + (6, 11)) * 16)], False, 255, 7, cv2.LINE_AA, 4)
    sh = cv2.GaussianBlur(sh, (0, 0), 4)[..., None] / 255 * 0.5
    arr = (arr * (1 - sh)).astype(np.uint8)
    cv2.polylines(arr, [np.int32(pts * 16)], False, (164, 20, 26), 6, cv2.LINE_AA, 4)
    cv2.polylines(arr, [np.int32((pts - (0, 1.5)) * 16)], False, (222, 74, 70), 2, cv2.LINE_AA, 4)
    return Image.fromarray(arr)


def evidence_board(first, second, empty, timeline, sticky1, sticky2, sticky3):
    """Пробковая доска: полароиды, записки, нитка. Полотно шире кадра, по нему ездит камера."""
    ww, wh = 4760, 1620
    cork = np.asarray(textured(wh, ww, (178, 131, 84), [(2, 2, 5), (6, 5, 5), (50, 50, 3), (700, 700, 5)], 31), np.float32)
    grit = noise(wh, ww, [(5, 4, 1.0), (11, 8, 0.8)], 32)
    dark = np.clip((grit - 1.5) * 1.6, 0, 1)[..., None] * 0.55
    light = np.clip((-grit - 1.7) * 1.6, 0, 1)[..., None] * 0.45
    cork = cork * (1 - dark) + np.float32([92, 56, 32]) * dark
    cork = cork * (1 - light) + np.float32([222, 180, 126]) * light
    world = Image.fromarray(cork.astype(np.uint8))

    p1, p2, p3 = (1130, 820), (2380, 830), (3620, 820)
    shadowed_paste(world, note(timeline, 560, 380, (244, 241, 230), 66, step=88, ruled=True), 392, 800, 5)
    shadowed_paste(world, note(sticky1, 330, 310, (252, 224, 104), 84, (64, 46, 24), 88), 1752, 640, -6, blur=12)
    shadowed_paste(world, note(sticky2, 350, 330, (252, 224, 104), 80, (64, 46, 24), 84), 3004, 1010, 5, blur=12)
    shadowed_paste(world, note(sticky3, 350, 340, (252, 224, 104), 80, (64, 46, 24), 84), 4236, 700, -5, blur=12)
    shadowed_paste(world, polaroid(*first), *p1, 2.2)
    shadowed_paste(world, polaroid(*second), *p2, -2.4)
    shadowed_paste(world, polaroid(*empty), *p3, 1.8)
    pins = [(408, 632), (1112, 366), (1748, 506), (2360, 376), (3010, 868), (3604, 366), (4232, 554)]
    for a, b, sag in ((0, 1, 60), (1, 3, 90), (3, 5, 90)):
        world = thread(world, pins[a], pins[b], sag)
    for x, y in pins:
        pin(world, x, y)
    return np.asarray(world), p1, p2, p3


def board_move(board, hold=2.5, pan=0.5):
    """Первый полароид, рывок камеры, наезд на второго."""
    world, (x1, y1), (x2, y2), _ = board

    def pos(t):
        a = (x1 - 40, y1 - 10, lerp(0.86, 0.93, out_cubic(t / hold)))
        if t <= hold:
            return a
        p = ease((t - hold) / pan)
        near = ease((t - hold - pan - 1.6) / 1.2)
        b = (x2 + 20 * (1 - near), y2 - 10 - 215 * near, 0.90 + 0.012 * max(0, t - hold - pan) + 0.90 * near)
        return tuple(lerp(u, v, p) for u, v in zip(a, b))

    def frame(t, i):
        if hold < t < hold + pan:  # смаз от быстрого поворота
            acc = sum(camera(world, *pos(t + k / FPS / 20)).astype(np.float32) for k in range(20)) / 20
            img = acc.astype(np.uint8)
        else:
            img = camera(world, *pos(t))
        img = film_look(img, i)
        since = t if t < hold else t - hold - pan
        return flash(img, 0.9 * max(0, 1 - since / 0.24) if since >= 0 else 0)
    return frame


def board_still(board):
    """Последний кадр: пустой полароид."""
    world, _, _, (x, y) = board

    def frame(t, i):
        img = film_look(camera(world, x - 20, y - 10, 0.88 + 0.03 * t), i)
        return flash(img, 0.9 * max(0, 1 - t / 0.24))
    return frame


def time_card(lines):
    """«Спустя три часа…» на фоне подводных цветов."""
    ww, wh = 2200, 1240
    y = np.linspace(0, 1, wh)[:, None, None]
    bg = np.float32([24, 138, 152]) * (1 - y) + np.float32([10, 52, 104]) * y
    bg = np.repeat(bg, ww, 1) * (1 + noise(wh, ww, [(420, 300, 6), (90, 90, 2)], 41)[..., None] / 100)
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).convert("RGBA")
    rng = np.random.default_rng(12)
    spots = [(230, 250, 250), (1990, 300, 270), (330, 1010, 290), (1880, 1010, 240), (1120, 130, 170),
             (1080, 1130, 180), (700, 260, 120), (1560, 180, 120), (60, 640, 170), (2140, 690, 180), (1450, 1120, 120)]
    colors = [(96, 226, 200), (255, 128, 170), (255, 150, 112), (150, 150, 250), (84, 206, 236)]
    for n, (x, yy, r) in enumerate(spots):
        s = 2
        layer = Image.new("RGBA", (r * 4, r * 4), colors[n % 5] + (0,))
        c = r * s
        petal = Image.new("L", layer.size, 0)
        ImageDraw.Draw(petal).ellipse((c - r * .36 * s, c - r * .98 * s, c + r * .36 * s, c - r * .10 * s), fill=255)
        alpha = Image.new("L", layer.size, 0)
        for k in range(5):
            alpha.paste(255, (0, 0), petal.rotate(72 * k + n * 23, resample=Image.BICUBIC))
        layer.putalpha(alpha.point(lambda v: int(v * 0.60)))
        d = ImageDraw.Draw(layer)
        d.ellipse((c - r * .17 * s, c - r * .17 * s, c + r * .17 * s, c + r * .17 * s), fill=(255, 238, 168, 190))
        layer = layer.resize((r * 2, r * 2), Image.LANCZOS)
        im.alpha_composite(layer.filter(ImageFilter.GaussianBlur(1.2)), (max(0, x - r), max(0, yy - r)))
    world = np.asarray(im.convert("RGB"))
    layer = Image.new("RGBA", (W, H), (255, 224, 92, 0))
    back = Image.new("L", (W, H), 0)
    size, step = 168, 214
    y0 = H / 2 + 58 - step * (len(lines) - 1) / 2
    for n, line in enumerate(lines):
        put(back, line, "script", size, W / 2, y0 + n * step, 255, "c")
    edge = back.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(1.6))
    drop = Image.new("L", (W, H), 0)
    drop.paste(edge, (8, 12))
    layer.paste((6, 32, 66, 255), (0, 0), drop.filter(ImageFilter.GaussianBlur(5)))
    layer.paste((8, 42, 84, 255), (0, 0), edge)
    layer.paste((255, 224, 92, 255), (0, 0), back)
    title = np.asarray(layer)
    bubbles = [(rng.uniform(0, W), rng.uniform(0, H + 200), rng.uniform(7, 30), rng.uniform(110, 260)) for _ in range(34)]

    def frame(t, i):
        img = camera(world, ww / 2, wh / 2, 1.0 + 0.02 * t, 0.012 * np.sin(t * 1.7)).copy()
        glass = img.copy()
        for x, y, r, v in bubbles:
            c = (int(16 * (x + 14 * np.sin(t * 2.4 + x))), int(16 * ((y - v * t) % (H + 200) - 100)))
            cv2.circle(glass, c, int(r * 16), (214, 246, 250), 2, cv2.LINE_AA, 4)
            cv2.circle(glass, (c[0] - int(5 * r), c[1] - int(5 * r)), int(r * 3), (255, 255, 255), -1, cv2.LINE_AA, 4)
        img = cv2.addWeighted(glass, 0.62, img, 0.38, 0)
        over(img, title, 0, 5 * np.sin(t * 2.2))
        return film_look(img, i, grain=1)
    return frame


def news(picture, label, headline, sub, ticker, clock, flashes):
    """Экстренный выпуск: плашки, бегущая строка, вспышки камер."""
    ph = photo(picture, 2110, 1187)
    world = np.asarray(ph.filter(ImageFilter.UnsharpMask(2, 60, 2)))
    red, navy, x0 = (204, 18, 38), (13, 28, 74), 90

    def bar(text, name, size, h, bg, fg, base, pad=36, track=0):
        w = int(text_width(text, name, size, track)) + 2 * pad
        im = Image.new("RGBA", (w, h), bg + (255,))
        put(im, text, name, size, pad, base, fg + (255,), track=track)
        return np.asarray(im)

    s_label = bar(label, "cond_m", 44, 66, red, (255, 255, 255), 49, 30, 3)
    s_head = bar(headline, "cond", 86, 124, (250, 250, 250), (16, 18, 28), 94)
    s_sub = bar(sub, "sans", 42, 74, navy, (255, 255, 255), 51)
    sep = "     •     "
    s_tick = bar(sep.join(ticker) + sep, "sans", 34, 64, (244, 244, 246), navy, 44, 0)
    s_tick = np.concatenate([s_tick] * 3, 1)
    s_clock = bar(clock, "cond_m", 42, 64, red, (255, 255, 255), 48, 34, 2)
    live_w = 54 + int(text_width("ПРЯМОЙ ЭФИР", "cond_m", 34, 1)) + 24
    s_live = Image.new("RGBA", (live_w, 58), red + (255,))
    put(s_live, "ПРЯМОЙ ЭФИР", "cond_m", 34, 54, 42, (255, 255, 255, 255), track=1)
    s_live = np.asarray(s_live)
    lamps = ((0.150, 0.057), (0.103, 0.335), (0.908, 0.152))

    def wipe(frame, spr, x, y, p):
        if p > 0:
            over(frame, spr[:, :max(1, int(spr.shape[1] * out_cubic(p)))], x, y)

    def frame(t, i):
        z = 1.0 + 0.016 * t
        img = camera(world, 1055, 594 - 6 * t, z * 0.92).copy()
        for at, n in flashes:
            k = np.exp(-(t - at) * 13) if t >= at else 0
            if k > 0.03:
                lx, ly = lamps[n]
                fx = (lx * 2110 - 1055) * z * .92 + W / 2
                fy = (ly * 1187 - 594 + 6 * t) * z * .92 + H / 2
                glow = np.exp(-np.hypot(XX - fx, YY - fy) / 210)[..., None]
                img = np.clip(img + (glow * 330 + 26) * k, 0, 255).astype(np.uint8)
        img = film_look(img, i, grain=1)
        wipe(img, s_label, x0, 742, (t - 0.25) / 0.25)
        wipe(img, s_head, x0, 808, (t - 0.38) / 0.35)
        wipe(img, s_sub, x0, 932, (t - 0.75) / 0.35)
        over(img, s_tick, 170 - 10 * int(t * FPS + 0.5), H - 64)
        over(img, s_clock, 0, H - 64)
        over(img, s_live, W - live_w - 90, 74)
        if (t * 1.25) % 1 < 0.6:
            cv2.circle(img, (W - live_w - 90 + 31, 74 + 29), 9, (255, 255, 255), -1, cv2.LINE_AA)
        return img
    return frame


# ------------------------------------------------------------------ звук (весь синтезирован)

RNG = np.random.default_rng(77)


def ts(d):
    return np.arange(int(d * SR)) / SR


def flt(x, kind, f, order=2):
    return sosfilt(butter(order, f, kind, fs=SR, output="sos"), x)


def hiss(d):
    return RNG.standard_normal(int(d * SR))


def edges(x, a=0.004, r=0.02):
    n, m = int(a * SR), int(r * SR)
    x = x.copy()
    x[:n] *= np.linspace(0, 1, n)
    x[-m:] *= np.linspace(1, 0, m)
    return x


def norm(x):
    return x / (np.abs(x).max() + 1e-9)


def reverb(x, t60=0.9, mix=0.25):
    n = int(t60 * SR)
    ir = flt(hiss(t60), "low", 4200) * np.exp(-6.9 * np.arange(n) / n)
    wet = fftconvolve(x, ir / np.sqrt((ir ** 2).sum()))
    dry = np.pad(x, (0, len(wet) - len(x)))
    return dry * (1 - mix) + wet * mix


def beep():
    return edges(np.sin(2 * np.pi * 1000 * ts(0.11)), 0.003, 0.01)


def projector(d):
    t = ts(d)
    gate = np.exp(-((t * 24) % 1) * 7)
    return norm(edges(flt(hiss(d), "band", (900, 5200)) * (0.25 + gate) + 0.25 * np.sin(2 * np.pi * 96 * t), 0.02, 0.15))


def piano(f, d=2.6):
    t, x = ts(d), 0
    for k in range(1, 10):
        x = x + np.sin(2 * np.pi * f * k * np.sqrt(1 + 3e-4 * k * k) * t) * np.exp(-t * (1.0 + 0.55 * k)) / k ** 1.25
    knock = flt(hiss(d), "low", 900) * np.exp(-t * 90) * 0.5
    return edges(norm(x + knock), 0.002, 0.2)


def pluck(f, d=0.7, soft=0.5, sustain=0.996):
    """Щипок струны (Карплус — Стронг)."""
    n = int(SR / f)
    x = np.zeros(int(d * SR))
    x[:n] = flt(RNG.uniform(-1, 1, n), "low", 600 + 5000 * (1 - soft))
    a = np.zeros(n + 2)
    a[0], a[n], a[n + 1] = 1, -sustain / 2, -sustain / 2
    return edges(norm(lfilter([1], a, x)), 0.001, 0.06)


def bass(f):
    t = ts(0.5)
    body = np.sin(2 * np.pi * f * t) * np.exp(-t * 6) + 0.35 * np.sin(4 * np.pi * f * t) * np.exp(-t * 9)
    return edges(norm(body + 0.18 * np.sin(6 * np.pi * f * t) * np.exp(-t * 12) + 0.75 * pluck(f, 0.5, 0.7, 0.985)), 0.002, 0.08)


def snap():
    t = ts(0.16)
    return norm(flt(hiss(0.16), "band", (1400, 3600)) * np.exp(-t * 55))


def key():
    t = ts(0.07)
    f = RNG.uniform(1700, 2600)
    return norm(flt(hiss(0.07), "high", 1500) * np.exp(-t * 160) + 0.7 * np.sin(2 * np.pi * f * t) * np.exp(-t * 130)
                + 0.8 * np.sin(2 * np.pi * 180 * t) * np.exp(-t * 80))


def scribble():
    t = ts(0.26)
    return norm(flt(hiss(0.26), "band", (2500, 7000)) * (0.3 + np.abs(np.sin(2 * np.pi * 9 * t))) * np.sin(np.pi * t / 0.26))


def thud():
    t = ts(0.5)
    f = 48 + 95 * np.exp(-t * 28)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11)
    return reverb(norm(boom + 1.6 * flt(hiss(0.5), "band", (250, 2600)) * np.exp(-t * 48)), 0.5, 0.18)


def shutter():
    x = np.zeros(int(0.3 * SR))
    for at, g in ((0, 1.0), (0.075, 0.75)):
        t = ts(0.06)
        c = flt(hiss(0.06), "band", (1800, 8000)) * np.exp(-t * 110) + 0.4 * np.sin(2 * np.pi * 320 * t) * np.exp(-t * 95)
        i = int(at * SR)
        x[i:i + len(c)] += norm(c) * g
    return x


def whoosh(d=0.45):
    t = ts(d) / d
    n = hiss(d)
    lowp, highp = flt(n, "band", (200, 900)), flt(n, "band", (1200, 5000))
    return norm((lowp * (1 - t) + highp * 0.6 * t) * np.sin(np.pi * t) ** 2)


def brass(f, d):
    t, x = ts(d), 0
    env = np.minimum(t / 0.03, 1) * np.exp(-t * 1.6)
    for k in range(1, 13):
        x = x + np.sin(2 * np.pi * f * k * t + 0.3 * k) / k * np.exp(-k * 0.16 * (2.2 - env))
    return edges(norm(x * env), 0.01, 0.08)


def steel(f0, f1, d):
    t = ts(d)
    glide = f0 * (f1 / f0) ** np.clip(t / (d * 0.35), 0, 1)
    ph = 2 * np.pi * np.cumsum(glide * (1 + 0.007 * np.sin(2 * np.pi * 5.6 * t) * np.clip(t * 2, 0, 1))) / SR
    return edges(norm((np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)) * np.exp(-t * 1.5)), 0.03, 0.15)


def bubble():
    t = ts(0.09)
    f = RNG.uniform(380, 720)
    return edges(np.sin(2 * np.pi * np.cumsum(f * (1 + 9 * t)) / SR) * np.exp(-t * 26), 0.004, 0.02)


def dun():
    t = ts(0.9)
    x = np.sin(2 * np.pi * 62 * t) * np.exp(-t * 7) + 0.7 * np.sin(2 * np.pi * 93 * t) * np.exp(-t * 10)
    clang = sum(np.sin(2 * np.pi * f * t) for f in (311, 467, 590, 823)) * np.exp(-t * 13) * 0.34
    return reverb(norm(x + clang + 1.2 * flt(hiss(0.9), "band", (300, 2200)) * np.exp(-t * 34)), 1.3, 0.3)


def midi(n):
    return 440 * 2 ** ((n - 69) / 12)


class Mix:
    def __init__(self, seconds):
        self.buf = np.zeros((int((seconds + 3) * SR), 2), np.float32)
        self.seconds = seconds

    def add(self, x, at, gain=1.0, pan=0.0):
        i = int(at * SR)
        x = np.asarray(x, np.float32)[:len(self.buf) - i] * gain
        ang = (pan + 1) * np.pi / 4
        self.buf[i:i + len(x)] += np.outer(x, (np.cos(ang), np.sin(ang))) * 1.2

    def save(self, path):
        x = self.buf[:int(self.seconds * SR)].copy()
        n = int(0.5 * SR)
        x[-n:] *= np.linspace(1, 0, n)[:, None]
        x = np.tanh(x * 0.9) * 0.9
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def soundtrack(at, total, title, stamp_at, flashes):
    """at — время начала каждой сцены."""
    m = Mix(total)
    m.add(projector(at["card"] + 3.8), 0, 0.17)
    for k in range(3):
        m.add(beep(), k * 0.8, 0.15)
    for n, chord in ((0.25, (33, 40, 45)), (1.75, (34, 40, 46))):
        for note_ in chord:
            m.add(reverb(piano(midi(note_)), 1.6, 0.3), at["card"] + n, 0.34)

    # крадущийся контрабас со щелчками пальцев: 120 ударов в минуту
    line = [40, None, 43, 45, 46, 45, 43, None, 40, None, 43, 45, 46, 47, 50, 47, 46, 45, 43, 42]
    for k, n in enumerate(line):
        if n:
            m.add(bass(midi(n)), at["folder"] + k * 0.5, 0.62)
        if k % 2:
            m.add(reverb(snap(), 0.4, 0.3), at["folder"] + k * 0.5, 0.36, 0.35)
    for k, ch in enumerate(title):
        if ch != " ":
            m.add(key(), at["folder"] + 0.3 + (k + 1) * 0.07, 0.66, -0.2)
    for s in (1.5, 1.95):
        m.add(scribble(), at["folder"] + s, 0.24, -0.1)
    m.add(thud(), at["folder"] + stamp_at, 1.0)
    m.add(shutter(), at["board"], 0.70)
    m.add(whoosh(0.5), at["board"] + 2.5, 0.22)
    m.add(shutter(), at["board"] + 3.0, 0.70)

    for k, n in enumerate((60, 64, 67, 69, 72)):  # гавайский перебор и слайд
        m.add(reverb(pluck(midi(n), 1.6, 0.25), 0.8, 0.2), at["later"] + 0.03 * k, 0.19, -0.3)
        m.add(reverb(pluck(midi(n - 5 if n > 60 else n), 1.4, 0.25), 0.8, 0.2), at["later"] + 1.2 + 0.03 * k, 0.15, -0.3)
    m.add(reverb(steel(midi(67), midi(76), 1.25), 1.2, 0.3), at["later"] + 0.12, 0.20, 0.25)
    m.add(reverb(steel(midi(76), midi(72), 1.4), 1.2, 0.3), at["later"] + 1.3, 0.18, 0.25)
    for _ in range(16):
        m.add(bubble(), at["later"] + RNG.uniform(0, 2.5), 0.15, RNG.uniform(-0.8, 0.8))

    n0 = at["news"]
    for s, notes, d in ((0, (48, 60, 63), .16), (.16, (48, 60, 63), .16), (.32, (48, 60, 63), .16), (.52, (43, 59, 62, 67), 1.3),
                        (1.9, (48, 60, 63), .16), (2.06, (48, 60, 63), .16), (2.22, (44, 60, 63, 68), 1.5)):
        for n in notes:
            m.add(reverb(brass(midi(n), d + 0.12), 1.0, 0.25), n0 + s, 0.27)
        m.add(thud(), n0 + s, 0.22)
    for k in range(40):
        m.add(pluck(midi((72, 67, 75, 67)[k % 4]), 0.16, 0.3), n0 + k * 0.125, 0.15, 0.3 * (-1) ** k)
    m.add(whoosh(), n0 + 0.2, 0.20)
    for s, n in flashes:
        m.add(shutter(), n0 + s, 0.38, (-0.7, -0.6, 0.7)[n])

    m.add(dun(), at["end"] + 0.10, 1.1)
    m.add(dun(), at["end"] + 0.38, 1.1)
    m.add(projector(2.4), at["end"], 0.09)
    m.add(shutter(), at["empty"], 0.70)
    m.add(bass(midi(40)), at["empty"] + 0.5, 0.6)
    m.add(reverb(snap(), 0.6, 0.35), at["empty"] + 1.0, 0.36, 0.3)
    m.add(bass(midi(40)), at["empty"] + 1.5, 0.6)
    return m


# ------------------------------------------------------------------ сценарий

def scenario():
    """Порядок сцен, тексты и фото."""
    z = HERE / "zaglushki"
    title, stamp_at = "Кто съел торт?", 2.5
    flashes = ((1.05, 0), (1.55, 2), (1.75, 1), (2.9, 2), (3.05, 0), (4.1, 1))
    board = evidence_board(
        first=(z / "cake.jpg", ["Вещдок № 1: торт.", "Вернее, остатки."]),
        second=(z / "cat.jpg", ["Подозреваемый.", "Вину отрицает."]),
        empty=(None, ["Здесь могло быть", "ваше фото"]),
        timeline=["18:00 торт есть", "18:02 все на балконе", "18:04 торта нет"],
        sticky1=["Нож", "чистый!"],
        sticky2=["Алиби:", "весь день", "спал"],
        sticky3=["А вы где", "были", "в 18:02?"],
    )
    scenes = [
        ("leader", 2.4, leader((3, 2, 1), 0.8)),
        ("card", 3.8, silent_card([
            ("Фильм основан на реальных событиях.", "serif", 86, 508, 0.25),
            ("Участники просили его не показывать.", "italic", 78, 648, 1.75)], 3.8)),
        ("folder", 4.0, folder(title, 31, "18:00", "18:04", "СЪЕДЕНО", z / "cake.jpg", stamp_at)),
        ("board", 6.0, board_move(board)),
        ("later", 2.8, time_card(["Спустя три часа", "допроса…"])),
        ("news", 5.2, news(
            z / "press.jpg", "СРОЧНО", "ПОДОЗРЕВАЕМЫЙ ДАЛ ПОКАЗАНИЯ", "Сказал «мяу». Эксперты расшифровывают",
            ["Оливье взят под охрану", "Свидетели путаются в показаниях и салатах",
             "Соседи требуют свой кусок", "Хозяйка всё видела, но спросит завтра"],
            "21:04", flashes)),
        ("end", 2.4, silent_card([("Но это уже совсем другая история…", "italic", 88, 570, 0.12)], 2.4)),
        ("empty", 2.6, board_still(board)),
    ]
    at, t = {}, 0.0
    for name, dur, _ in scenes:
        at[name] = t
        t += dur
    return scenes, at, t, lambda: soundtrack(at, t, title, stamp_at, flashes)


def frame_at(scenes, at, t):
    for name, dur, fn in reversed(scenes):
        if t >= at[name] - 1e-6:
            return fn(max(0.0, t - at[name]), int(round(t * FPS)))


def main():
    ap = argparse.ArgumentParser(description="Собирает ролик-пример со вставками")
    ap.add_argument("--out", type=Path, default=HERE / "primer.mp4")
    ap.add_argument("--kadry", help="секунды через запятую: сохранить кадры вместо сборки ролика")
    ap.add_argument("--kadry-dir", type=Path, default=Path(tempfile.gettempdir()) / "kadry")
    args = ap.parse_args()
    scenes, at, total, sound = scenario()

    if args.kadry:
        args.kadry_dir.mkdir(parents=True, exist_ok=True)
        for s in args.kadry.split(","):
            img = frame_at(scenes, at, float(s))
            cv2.imwrite(str(args.kadry_dir / f"{float(s):05.2f}.png"), img[..., ::-1])
        print("кадры:", args.kadry_dir)
        return

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "sound.wav"
        sound().save(wav)
        # громкость подгоняем под -16 LUFS, как у обычных роликов
        log = subprocess.run([ff, "-hide_banner", "-i", str(wav), "-af", "loudnorm=print_format=json", "-f", "null", "-"],
                             capture_output=True, text=True, check=True).stderr
        lufs = float(json.loads(re.search(r"\{[^{}]*\}", log[log.rindex("Parsed_loudnorm"):]).group())["input_i"])
        enc = subprocess.Popen(
            [ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-i", str(wav), "-map", "0:v", "-map", "1:a",
             "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
             "-c:v", "libx264", "-preset", "slow", "-crf", "26", "-profile:v", "high", "-level", "4.1",
             "-af", f"volume={-16 - lufs:.2f}dB,alimiter=limit=0.8:level=false", "-c:a", "aac", "-b:a", "192k",
             "-shortest", "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
        for i in range(round(total * FPS)):
            enc.stdin.write(frame_at(scenes, at, i / FPS).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise SystemExit("ffmpeg завершился с ошибкой")
    print(f"готово: {args.out} ({total:.1f} с, {args.out.stat().st_size / 1e6:.1f} МБ)")


if __name__ == "__main__":
    main()
