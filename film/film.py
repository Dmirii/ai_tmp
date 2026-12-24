#!/usr/bin/env python3
"""Собирает шуточный фильм из фото и видео: вставки, титры, музыка, звук с клипов.

Читает материал из FILM_SRC (по умолчанию ~/film-src), вставки рисует модуль
vstavki.py, музыку берёт из FILM_MUSIC (по умолчанию ~/film-music/m/tracks).

    python film/film.py                        # весь фильм -> film/film.mp4
    python film/film.py --kadry 12.5,80,150    # сохранить кадры для проверки
    python film/film.py --scenes 3:9 --out /tmp/x.mp4   # только часть сцен
    python film/film.py --pere                 # пересобрать куски материала

Раскладка сцен, все тексты и подписи — в функции sceny() внизу.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
from collections import deque
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vstavki as V  # noqa: E402

W, H, FPS, SR = V.W, V.H, V.FPS, V.SR
SRC = Path(os.environ.get("FILM_SRC", Path.home() / "film-src"))
MUSIC = Path(os.environ.get("FILM_MUSIC", Path.home() / "film-src/music"))
WORK = Path(os.environ.get("FILM_WORK", "/tmp/filmwork"))
XF = 0.5  # перекрёстное затухание между сценами, с
FF = V.imageio_ffmpeg.get_ffmpeg_exe() if hasattr(V, "imageio_ffmpeg") else imageio_ffmpeg.get_ffmpeg_exe()


# ------------------------------------------------------------------ подписи

def text_sprite(lines, font, size, color=(255, 255, 255), stroke=7, step=None,
                align="c", pad=48, shadow=0.75):
    """Спрайт с текстом (можно несколько строк) и чёрной обводкой."""
    step = step or int(size * 1.22)
    widths = [V.text_width(s, font, size) for s in lines]
    w = int(max(widths)) + 2 * pad
    h = int(step * (len(lines) - 1) + size * 1.45) + 2 * pad
    m = Image.new("L", (w, h), 0)
    for n, s in enumerate(lines):
        x = {"c": w / 2, "l": pad, "r": w - pad}[align]
        V.put(m, s, font, size, x, pad + size * 1.0 + n * step, 255, align)
    edge = m.filter(ImageFilter.MaxFilter(stroke * 2 + 1)).filter(ImageFilter.GaussianBlur(1.2))
    spr = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dark = tuple(int(c * 0.06) for c in color[:3])
    spr.paste(dark + (int(255 * shadow),), (0, 0), edge)
    spr.paste(color + (255,), (0, 0), m)
    return np.array(spr)


def podpis(kind, text, **kw):
    """Готовая подпись: тип, строки, время показа и место."""
    lines = text if isinstance(text, list) else [text]
    if kind == "ni":      # нижняя плашка
        spr = text_sprite(lines, kw.get("font", "sans"), kw.get("size", 46),
                          (255, 255, 255), stroke=0, step=58, align="l", pad=26, shadow=0)
        bar_h = spr.shape[0] - 8
        x, y = 86, H - 150 - (bar_h - 92)
        plate = True
    elif kind == "big":   # крупно по центру
        spr = text_sprite(lines, kw.get("font", "cond"), kw.get("size", 104),
                          kw.get("color", (255, 246, 228)), stroke=6, step=int(kw.get("size", 104) * 1.2))
        x, y = (W - spr.shape[1]) // 2, int(kw.get("y", H * 0.30))
        plate = False
    else:                 # мелкая метка слева сверху
        spr = text_sprite(lines, "mono", kw.get("size", 34), (255, 235, 120), stroke=0, step=42, align="l", pad=18, shadow=0)
        x, y, plate = 84, 74, "tag"
    return dict(kind=kind, spr=spr, x=x, y=y, t_in=kw.get("t_in", 0.0), t_out=kw.get("t_out", 9.9),
                plate=plate, bar_h=(spr.shape[0] - 8 if kind == "ni" else 0))


def risovat(frame, caps, t):
    """Накладывает подписи на кадр (RGB, np.uint8)."""
    for c in caps:
        if not (c["t_in"] <= t <= c["t_out"]):
            continue
        a = min(1.0, (t - c["t_in"]) / 0.3, (c["t_out"] - t) / 0.3) if c["t_out"] < 9 else min(1.0, (t - c["t_in"]) / 0.3)
        a = max(0.0, a)
        if c["plate"] is True:
            x0, y0 = c["x"] - 26, c["y"] - 8
            x1, y1 = c["x"] + c["spr"].shape[1] - 26, c["y"] + c["bar_h"]
            sub = frame[max(0, y0):y1, max(0, x0):x1].astype(np.float32)
            frame[max(0, y0):y1, max(0, x0):x1] = np.clip(sub * (1 - 0.58 * a) + 8 * 0.58 * a, 0, 255)
        elif c["plate"] == "tag":
            x0, y0 = c["x"] - 18, c["y"] - 12
            x1, y1 = c["x"] + c["spr"].shape[1] - 18, c["y"] + c["spr"].shape[0] - 12
            sub = frame[max(0, y0):y1, max(0, x0):x1].astype(np.float32)
            frame[max(0, y0):y1, max(0, x0):x1] = np.clip(sub * (1 - 0.45 * a) + 10 * 0.45 * a, 0, 255)
        V.over(frame, c["spr"], c["x"], c["y"], a)
    return frame


# ------------------------------------------------------------------ материал

def path(name):
    """Файл материала по началу имени."""
    for p in SRC.iterdir():
        if p.name.startswith(name) and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".mp4", ".mov"):
            return p
    raise FileNotFoundError(f"нет файла {name} в {SRC}")


def kadr_foto(name, w, h, fx=0.5, fy=0.5):
    """Готовый кадр w×h из фото: для вставок, которые режут картинку сами."""
    out = WORK / f"kadr_{name}_{w}x{h}_{fx}_{fy}.jpg"
    if not out.exists():
        im = Image.open(path(name)).convert("RGB")
        k = max(w / im.width, h / im.height)
        cw, ch = w / k, h / k
        x = max(0.0, min(fx * im.width - cw / 2, im.width - cw))
        y = max(0.0, min(fy * im.height - ch / 2, im.height - ch))
        im.resize((w, h), Image.LANCZOS, box=(x, y, x + cw, y + ch)).save(out, quality=95)
    return out


def razmer(p):
    with Image.open(p) as im:
        return im.size


def fit(w, h, box_w=W, box_h=H, cap=None):
    k = min(box_w / w, box_h / h)
    if cap:
        k = min(k, cap / max(w, h))
    return max(2, int(round(w * k)) // 2 * 2), max(2, int(round(h * k)) // 2 * 2)


def krug(path_maska, d, inset=None):
    """Круглая маска d×d: прячет белые углы у круглого видеосообщения."""
    inset = inset if inset is not None else max(3, round(0.023 * d))
    im = Image.new("L", (d, d), 0)
    ImageDraw.Draw(im).ellipse((inset, inset, d - inset - 1, d - inset - 1), fill=255)
    im.save(path_maska)


def kusok(sc):
    """Собирает кусок материала 1920x1080 25 к/с в WORK/seg."""
    out = WORK / "seg" / (sc["name"] + ".mp4")
    if out.exists() and out.stat().st_size > 20000 and not sc.get("pere") and not PERE:
        return out
    dur = sc["dur"]
    if sc["kind"] == "photo":
        p = path(sc["file"])
        w, h = razmer(p)
        fw, fh = fit(w, h, cap=sc.get("cap"))
        hh = fh * 2 if fh <= H else fh
        vf = (f"[0:v]split=2[b][f];"
              f"[b]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
              f"gblur=sigma=32,eq=brightness=-0.20:saturation=0.80,"
              f"zoompan=z='1.03+0.00025*on':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS}[bg];"
              f"[f]scale=-2:{hh},setsar=1,"
              f"zoompan=z='1.02+0.00055*on':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={fw}x{fh}:fps={FPS}[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v]")
        cmd = [FF, "-v", "error", "-y", "-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}", "-i", str(p),
               "-filter_complex", vf, "-map", "[v]", "-r", str(FPS),
               "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-video_track_timescale", "12800", str(out)]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            out.unlink(missing_ok=True)
            raise SystemExit(f"не удалось собрать кусок «{sc['name']}»")
        return out
    # ---------------------------------------------------------------- видео
    p = path(sc["file"])
    t0, tempo = sc.get("t0", 0.0), sc.get("slow", 1.0)
    fw, fh = sc.get("fit") or fit(*razmer_video(p))
    pts = f",setpts=(PTS-STARTPTS)/{tempo:.4f}" if tempo != 1.0 else ",setpts=PTS-STARTPTS"
    fg_fit = f"scale={fw}:{fh}:force_original_aspect_ratio=increase,crop={fw}:{fh}"
    plat = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"

    extras, chain, idx = [], [], 1
    if sc.get("bg") == "card":
        # ровный тёмный фон: круглое сообщение не должно лежать на размытом лице
        extras += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", f"color=c=0x141c24:s={W}x{H}:r={FPS}"]
        chain.append(f"[{idx}:v]setsar=1,format=yuv420p[bg]")
        idx += 1
        head = f"[0:v]fps={FPS}{pts},{fg_fit},setsar=1[fg]"
    else:
        head = (f"[0:v]fps={FPS},split=2[b][f];"
                f"[b]{plat},gblur=sigma=34,eq=brightness=-0.22:saturation=0.80{pts}[bg];"
                f"[f]{fg_fit}{pts},setsar=1[fg]")
    if sc.get("round"):
        mk = WORK / f"krug{sc['round']}.png"
        if not mk.exists():
            krug(mk, sc["round"])
        extras += ["-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}", "-i", str(mk)]
        chain.append(f"[{idx}:v]format=gray,setsar=1[mk]")
        chain.append("[fg][mk]alphamerge[fgm]")
        chain.append("[bg][fgm]overlay=(W-w)/2:(H-h)/2")
    else:
        chain.append("[bg][fg]overlay=(W-w)/2:(H-h)/2")
    vf = head + ";" + ";".join(chain) + ",setsar=1,format=yuv420p[v]"
    af = f"atempo={min(max(tempo,0.5),2.0):.4f},aformat=sample_rates={SR}:channel_layouts=stereo,volume=1.0"
    cmd = [FF, "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{dur * tempo:.3f}", "-i", str(p)] + extras + [
        "-filter_complex", vf + ";" + f"[0:a]{af}[a]",
        "-map", "[v]", "-map", "[a]", "-r", str(FPS),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-video_track_timescale", "12800",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2", str(out)]
    if os.environ.get("FILM_DEBUG"):
        print(" ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        out.unlink(missing_ok=True)
        raise SystemExit(f"не удалось собрать кусок «{sc['name']}»")
    return out


def razmer_video(p):
    out = subprocess.run([FF, "-hide_banner", "-i", str(p)], capture_output=True, text=True).stderr
    m = re.search(r"Video: .*?, (\d{2,5})x(\d{2,5})", out)
    return (int(m.group(1)), int(m.group(2))) if m else (1920, 1080)


# ------------------------------------------------------------------ звук

def uroven(x, porog=-50.0):
    """RMS в дБFS по громким местам: тишина в начале клипа не занижает оценку."""
    a = np.abs(x if x.ndim == 1 else x.mean(1))
    act = a[a > 10 ** (porog / 20)]
    if len(act) < 0.02 * len(a):
        return None
    return 20 * np.log10(np.sqrt((act ** 2).mean()) + 1e-9)


def sled_audio(seg, dur):
    """Звук куска материала: float32 stereo SR."""
    raw = subprocess.run([FF, "-v", "error", "-i", str(seg), "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
                          "-ar", str(SR), "-ac", "2", "-t", f"{dur:.3f}", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, "<f4").reshape(-1, 2).copy()
    n = int(dur * SR)
    x = np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]
    f = int(0.12 * SR)
    if len(x) > 2 * f:
        x[:f] *= np.linspace(0, 1, f)[:, None]
        x[-f:] *= np.linspace(1, 0, f)[:, None]
    return x


def muzyka(t_total, t_mem, file_a, file_b, out):
    """Музыкальная дорожка: трек A до мемориала, трек B после, с переходами."""
    fa, fb = MUSIC / file_a, MUSIC / file_b
    t_mem = min(max(t_mem, 0.0), t_total)
    a_only = ("[0:a]aformat=sample_rates={sr}:channel_layouts=stereo,atrim=0:{t:.3f},asetpts=N/SR/TB,"
              "volume=0.9,afade=t=in:st=0:d=1.2,afade=t=out:st={f:.3f}:d=3,apad[m]")
    if t_total - t_mem < 3.0:
        graph = a_only.format(sr=SR, t=t_total, f=max(0.0, t_total - 3))
        inputs = ["-stream_loop", "-1", "-i", str(fa)]
    else:
        graph = ("[0:a]aformat=sample_rates={sr}:channel_layouts=stereo,atrim=0:{a:.3f},asetpts=N/SR/TB,"
                 "volume=0.9,afade=t=in:st=0:d=1.2[a];"
                 "[1:a]aformat=sample_rates={sr}:channel_layouts=stereo,atrim=0:{b:.3f},asetpts=N/SR/TB,"
                 "volume=0.9[b];[a][b]acrossfade=d=2:c1=tri:c2=tri[ab];"
                 "[ab]atrim=0:{t:.3f},afade=t=out:st={f:.3f}:d=3,apad[m]"
                 ).format(sr=SR, a=t_mem + 1.2, b=t_total - t_mem + 1.2, t=t_total, f=max(0.0, t_total - 3))
        inputs = ["-stream_loop", "-1", "-i", str(fa), "-stream_loop", "-1", "-i", str(fb)]
    subprocess.run([FF, "-v", "error", "-y"] + inputs +
                   ["-filter_complex", graph, "-map", "[m]", "-t", f"{t_total:.3f}",
                    "-c:a", "pcm_s16le", str(out)], check=True)
    return out


def sobrat_zvuk(scs, starts, total, t_mem, out):
    """Речь с клипов, шумы вставок и музыка — в один файл."""
    n = int((total + 1) * SR)
    voice = np.zeros((n, 2), np.float32)
    for sc, st in zip(scs, starts):
        if sc["kind"] == "insert":
            continue
        if not sc.get("sound"):
            continue
        seg = kusok(sc)
        x = sled_audio(seg, sc["dur"])
        lv = uroven(x)
        k = sc.get("gain", 1.0)
        if lv is not None:
            k *= 10 ** (min(max(-21.0 - lv, -12.0), 12.0) / 20)  # речь — к удобной громкости
        i = int(st * SR)
        m = min(len(x), n - i)
        voice[i:i + m] += x[:m] * k
    # шумы вставок из готового набора vstavki
    def add(x, at, gain=1.0):
        i = int(at * SR)
        x = np.asarray(x, np.float32)
        if x.ndim == 1:
            x = np.stack([x, x], 1)
        m = min(len(x), n - i)
        if m > 0:
            voice[i:i + m] += x[:m] * gain
    for sc, st in zip(scs, starts):
        if sc["kind"] != "insert":
            continue
        if sc.get("name") == "leader":
            add(V.projector(sc["dur"] + 1.0), st, 0.16)
            for k in range(3):
                add(V.beep(), st + k * 0.8, 0.16)
        elif sc.get("name", "").startswith("chast"):
            add(V.whoosh(0.5), st + 0.1, 0.3)
        elif sc.get("name") == "kadr":
            add(V.shutter(), st + 0.05, 0.22)
    x = voice[:int(total * SR)]
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return out


def smiks(zvuk, mus, total, out):
    """Музыка под голосом приглушается, общая громкость — к -16 LUFS."""
    log = subprocess.run([FF, "-hide_banner", "-nostats", "-i", str(mus), "-af", "loudnorm=print_format=json",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    lm = float(json.loads(re.search(r"\{[^{}]*\}", log[log.rindex("Parsed_loudnorm"):]).group())["input_i"])
    graph = (f"[0:a]volume={-28.0 - lm:.1f}dB[m];"
             "[1:a]acompressor=threshold=0.08:ratio=3:attack=20:release=350:makeup=1[v0];[v0]asplit[v1][v2];"
             "[m][v1]sidechaincompress=threshold=0.035:ratio=5:attack=150:release=650:makeup=1[md];"
             "[md][v2]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.88:level=false[a]")
    subprocess.run([FF, "-v", "error", "-y", "-i", str(mus), "-i", str(zvuk), "-filter_complex", graph,
                    "-t", f"{total:.3f}", "-map", "[a]", "-c:a", "pcm_s16le", str(out)], check=True)
    log = subprocess.run([FF, "-hide_banner", "-nostats", "-i", str(out), "-af", "loudnorm=print_format=json",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    lufs = float(json.loads(re.search(r"\{[^{}]*\}", log[log.rindex("Parsed_loudnorm"):]).group())["input_i"])
    norm = out.with_name("mix_norm.wav")
    subprocess.run([FF, "-v", "error", "-y", "-i", str(out), "-af",
                    f"volume={-16.5 - lufs:.2f}dB,alimiter=limit=0.88:level=false",
                    "-c:a", "pcm_s16le", str(norm)], check=True)
    print(f"громкость до нормировки {lufs:.1f} LUFS")
    return norm


# ------------------------------------------------------------------ кадры

def generator(sc, caps):
    """Кадры сцены: RGB, np.uint8, 1920x1080."""
    dur = sc["dur"]
    n = int(round(dur * FPS))
    if sc["kind"] == "insert":
        fn = sc["gen"]()
        for i in range(n):
            yield fn(i / FPS, i)
        return
    seg = kusok(sc)
    cap = cv2.VideoCapture(str(seg))
    for i in range(n):
        ok, fr = cap.read()
        if not ok:
            if i == 0:
                raise SystemExit(f"кусок «{sc['name']}» не читается")
            break
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        if caps:
            risovat(fr, caps, i / FPS)
        yield V.film_look(fr, i, grain=1.1) if i % 1 == 0 else fr
    cap.release()


def montazh(scs, caps_list, out_video, report=None):
    """Склеивает сцены с перекрёстными затуханиями и пишет видео без звука."""
    enc = subprocess.Popen(
        [FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-profile:v", "high", "-level", "4.1",
         "-x264-params", "keyint=50:min-keyint=25", "-an", "-movflags", "+faststart", str(out_video)],
        stdin=subprocess.PIPE)
    F = int(round(XF * FPS))
    tail = []      # последние F кадров предыдущей сцены
    buf = []       # кадры текущей сцены, ещё не записанные
    written = 0
    for sc, caps in zip(scs, caps_list):
        i = 0
        for fr in generator(sc, caps):
            if i < F and tail:
                a = (i + 1) / (F + 1)
                old = tail[i] if i < len(tail) else tail[-1]
                fr = cv2.addWeighted(old, 1 - a, fr, a, 0)
                enc.stdin.write(fr.tobytes())
                written += 1
            else:
                buf.append(fr)
                if len(buf) > F:
                    enc.stdin.write(buf.pop(0).tobytes())
                    written += 1
            i += 1
            if report and written % 200 == 0:
                report(written)
        if i <= F:  # сцена короче перехода — досыпаем копиями
            while buf and len(buf) < F:
                buf.insert(0, buf[0])
        tail = buf[-F:]
        buf = []
    for fr in tail:
        enc.stdin.write(fr.tobytes())
        written += 1
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg не смог собрать видео")
    return written


# ------------------------------------------------------------------ сценарий

def sceny():
    """Порядок сцен, тексты, подписи, музыка. Меняйте здесь."""
    S = []
    A = S.append

    def ins(name, dur, gen):
        A(dict(kind="insert", name=name, dur=dur, gen=gen, caps=[]))

    def foto(file, dur, caps=(), **kw):
        A(dict(kind="photo", name=file, file=file, dur=dur, caps=list(caps), **kw))

    def klip(name, file, t0, dur, caps=(), sound=False, **kw):
        A(dict(kind="clip", name=name, file=file, t0=t0, dur=dur, caps=list(caps), sound=sound, **kw))

    def citatka(name, file, t0, dur, quote, film):
        """Вставка из настоящего фильма: кадр во весь экран, голос слышно, музыка уходит."""
        A(dict(kind="clip", name=name, file=file, t0=t0, dur=dur, sound=True, gain=1.0,
               fit=(W, H), bg="card",
               caps=[podpis("tag", "ИЗ КИНО", t_in=0.25, t_out=dur - 0.35),
                     podpis("ni", [quote, film], t_in=0.6, t_out=dur - 0.45)]))


    # --- начало
    ins("leader", 2.4, lambda: V.leader((3, 2, 1), 0.8))
    ins("title", 5.2, lambda: V.silent_card([
        ("СЕМЕЙНЫЙ АРХИВ", "cond", 128, 452, 0.20),
        ("Плёнка № 31", "italic", 92, 590, 0.95),
        ("Праздничный выпуск", "sans", 56, 700, 1.75),
        ("Восстановлено по фотографиям и обрывкам видео", "mono", 38, 812, 2.55)], 5.2))
    ins("kadr", 4.2, lambda: V.folder("Семейный архив", 31, "тогда", "сейчас", "В АРХИВ",
                                      kadr_foto("aacb2e37", 286, 286, 0.5, 0.42), 2.1))

    # --- часть первая: лето
    ins("chast1", 3.4, lambda: V.silent_card([
        ("Часть первая.", "cond_m", 62, 430, 0.15),
        ("ЛЕТО", "cond", 150, 588, 0.55),
        ("Съёмки начались внезапно и без предупреждения.", "italic", 62, 726, 1.35)], 3.4))
    foto("9ac3093d", 3.6, [podpis("ni", "Оператор тоже хотел в кадр.", t_in=0.6, t_out=3.4)])
    klip("plyazh", "22549442923202.mp4", 0.4, 13.6, sound=True, gain=1.0, round=720, fit=(720, 720), cap=720, bg="card",
         caps=[podpis("tag", "КРУЖОК ИЗ ОТПУСКА", t_in=0.2, t_out=13.4),
               podpis("ni", "Видеосообщение доставлено. Оператор — на пляже.", t_in=5.0, t_out=13.2)])
    klip("paddl", "22549443381954.mp4", 0.2, 3.2, caps=[
        podpis("ni", "Инструктор по йоге на воде. Стаж — четыре секунды.", t_in=0.5, t_out=3.1)])
    klip("povtor", "22549443381954.mp4", 2.4, 4.6, slow=0.5, sound=True, gain=0.8, caps=[
        podpis("tag", "ПОВТОР • 0,5×", t_in=0.0, t_out=4.5),
        podpis("big", "ТОТ ЖЕ РАКУРС.", t_in=0.6, t_out=2.4, y=140),
        podpis("big", "НО ТЕПЕРЬ С ЧУВСТВОМ.", t_in=2.4, t_out=4.4, y=140)])
    ins("pozzhe", 2.6, lambda: V.time_card(["Спустя сорок минут"]))
    klip("plyvet", "22549443381954.mp4", 4.6, 1.7)
    citatka("cit32", "cit_32.mp4", 10.3, 5.7, "«Обидно: ничего не сделал, только вошёл»", "Кавказская пленница, 1966")

    # --- часть вторая: дача
    ins("chast2", 3.4, lambda: V.silent_card([
        ("Часть вторая.", "cond_m", 62, 430, 0.15),
        ("ДАЧА", "cond", 150, 588, 0.55),
        ("Здесь снимали еду. Еда снимала нас.", "italic", 62, 726, 1.35)], 3.4))
    foto("7ede8c78", 3.8, [podpis("ni", "Урожай не поместился в кадр.", t_in=0.7, t_out=3.6)])
    klip("grib", "22550117485250 (1).mp4", 0.4, 10.4, sound=True, gain=0.85, caps=[
        podpis("ni", "Санитарная обработка урожая. Три свидетеля.", t_in=0.6, t_out=7.4),
        podpis("big", "СТОП. ОН ЗНАЕТ, ЧТО МЫ СНИМАЕМ.", t_in=7.6, t_out=10.2, y=150)])
    citatka("cit1918", "cit_1918.mp4", 1.5, 3.1, "«Вот что мы имеем на сегодняшний день»", "Операция «Ы», 1965")
    ins("novost", 6.2, lambda: V.news(
        kadr_foto("7ede8c78", 2110, 1187, 0.5, 0.52), "СРОЧНО", "УРОЖАЙ ПРЕВЫСИЛ РАЗМЕРЫ УЧАСТКА",
        "Специалисты советуют не трогать гриб руками",
        ["Сосед просит хотя бы шляпку", "Компост объявлен стратегическим запасом",
         "Ведро ушло на пенсию", "Грибник года определён без конкурса"],
        "18:40", ()))
    foto("9d11659d", 3.6, [podpis("ni", "Кулинарный цех. Рецепт семейный, поэтому в кадр не попал.", t_in=0.6, t_out=3.4)])
    klip("vafli", "22549451901634.mp4", 5.0, 11.6, sound=True, gain=0.85, caps=[
        podpis("ni", "Технология проверена поколениями. И мангалом.", t_in=0.5, t_out=5.6),
        podpis("big", "СЛОЙ. КРЕМ. СЛОЙ. КРЕМ.", t_in=6.2, t_out=9.0, y=150),
        podpis("big", "НИКТО НЕ УЙДЁТ ГОЛОДНЫМ.", t_in=9.2, t_out=11.4, y=150)])
    citatka("cit1900", "cit_1900.mp4", 15.3, 3.8, "«А компот?»", "Операция «Ы», 1965")
    foto("4399cc46", 3.8, [podpis("ni", "Через два часа. Все отрицают.", t_in=0.7, t_out=3.6)])
    citatka("cit928", "cit_928.mp4", 0.2, 6.5, "«Невиноватая я, он сам пришёл»", "Бриллиантовая рука, 1968")

    # --- часть третья: культурная программа
    ins("chast3", 3.4, lambda: V.silent_card([
        ("Часть третья.", "cond_m", 62, 430, 0.15),
        ("КУЛЬТУРНАЯ", "cond", 132, 570, 0.55),
        ("ПРОГРАММА", "cond", 132, 660, 0.75),
        ("Билеты были дешёвые. Теперь мы знаем почему.", "italic", 60, 776, 1.45)], 3.4))
    foto("264ba8f3", 3.6, [podpis("ni", "Экскурсия началась с дракона. Дракон был не в курсе.", t_in=0.6, t_out=3.4)])
    foto("3977ff88", 3.4, [podpis("ni", "Робот в шляпе. Шляпа его личная, он просил не трогать.", t_in=0.6, t_out=3.2)])
    foto("4261f21d", 3.4, [podpis("ni", "Многолапый. Позировал без гонорара.", t_in=0.6, t_out=3.2)])
    foto("6d0883ce", 3.6, [podpis("ni", "Кто-то задавал вопросы. Кто-то не отвечал.", t_in=0.6, t_out=3.4)])
    foto("7c3f8130", 3.4, [podpis("ni", "Дворец. Мы сказали, что свои. Поверили.", t_in=0.6, t_out=3.2)])
    citatka("cit1013", "cit_1013.mp4", 0.15, 6.45, "«А где царь?»", "Иван Васильевич меняет профессию, 1973")
    foto("61b7594b", 3.4, [podpis("ni", "Единственная, кто не готовился к съёмке, — и вышла лучше всех.", t_in=0.6, t_out=3.2)])
    foto("0b01d83a", 3.8, [podpis("big", "ПРОГРАММА ВЫПОЛНЕНА.", t_in=0.8, t_out=3.6, y=150)])

    # --- часть четвёртая: красота
    ins("chast4", 3.4, lambda: V.silent_card([
        ("Часть четвёртая.", "cond_m", 62, 430, 0.15),
        ("КРАСОТА", "cond", 150, 588, 0.55),
        ("Косметолог выехал на дом. Запись была за месяц.", "italic", 62, 726, 1.35)], 3.4))
    klip("maski", "22549479164610.mp4", 24.0, 9.0, sound=True, gain=0.75, caps=[
        podpis("ni", "Натуральные компоненты. Антиоксиданты. Никакой химии.", t_in=0.5, t_out=8.8)])
    citatka("cit2916", "cit_2916.mp4", 0.6, 3.6, "«Достаточно одной таблэтки»", "Бриллиантовая рука, 1968")
    klip("intervyu", "22549479164610.mp4", 67.0, 12.0, sound=True, gain=0.8, caps=[
        podpis("tag", "ИНТЕРВЬЮ", t_in=0.2, t_out=11.8),
        podpis("ni", "Мастер даёт показания. Простите, интервью.", t_in=0.6, t_out=11.6)])

    # --- часть пятая: зима
    ins("chast5", 3.4, lambda: V.silent_card([
        ("Часть пятая.", "cond_m", 62, 430, 0.15),
        ("ЗИМА", "cond", 150, 588, 0.55),
        ("Съёмки шли круглый год. Оператор мёрз.", "italic", 62, 726, 1.35)], 3.4))
    foto("35f57f5d", 3.6, [podpis("ni", "Съёмочная группа расширилась. Церковь не возражала.", t_in=0.6, t_out=3.4)])
    klip("sugrob", "22549943093954.mp4", 0.4, 8.6, sound=True, gain=0.5, caps=[
        podpis("ni", "Прыжок в сугроб. Оценки судей: 5,9.", t_in=0.6, t_out=5.4),
        podpis("big", "СУГРОБ ВЫДЕРЖАЛ.", t_in=6.0, t_out=8.4, y=150)])
    klip("vatrushka", "22549943093954.mp4", 9.4, 4.4, sound=True, gain=0.5, caps=[
        podpis("ni", "Транспорт: ватрушка. Водитель без прав, но с энтузиазмом.", t_in=0.4, t_out=4.2)])
    citatka("cit927", "cit_927.mp4", 1.9, 4.0, "«Наши люди в булочную на такси не ездят»", "Бриллиантовая рука, 1968")
    foto("a3ebf356", 3.6, [podpis("ni", "Снежный ангел. Вернее, снежная звезда.", t_in=0.6, t_out=3.4)])
    foto("dde05ef4", 3.6, [podpis("ni", "Снег по пояс. Настроение — по шляпу.", t_in=0.6, t_out=3.4)])

    # --- часть шестая: все вместе
    ins("chast6", 3.4, lambda: V.silent_card([
        ("Часть шестая.", "cond_m", 62, 430, 0.15),
        ("ВСЕ ВМЕСТЕ", "cond", 138, 588, 0.55),
        ("Главный кадр снимали долго. Кто-то моргал.", "italic", 62, 726, 1.35)], 3.4))
    foto("aacb2e37", 4.2, [podpis("ni", "Общий сбор. Все на месте, никто не смотрит в одну сторону.", t_in=0.8, t_out=4.0)])
    foto("4da891ee", 3.6, [podpis("ni", "Есть люди, которые умеют быть вместе на фото. Вот они.", t_in=0.6, t_out=3.4)])
    foto("b56ef9ee", 3.6, [podpis("ni", "Совет директоров. Обсуждали, что будет на ужин.", t_in=0.6, t_out=3.4)])
    foto("8c489c52", 3.8, [podpis("ni", "Тишина. Одна на всех.", t_in=0.6, t_out=3.6)])
    citatka("cit33", "cit_33.mp4", 5.6, 3.7, "«А хорошо жить — ещё лучше»", "Кавказская пленница, 1966")

    # --- второй альбом: семья Киселёвых
    ins("kiselevy", 4.4, lambda: V.silent_card([
        ("Альбом второй", "cond_m", 58, 396, 0.15),
        ("СЕМЬЯ КИСЕЛЁВЫХ", "cond", 112, 514, 0.55),
        ("Здесь не архив. Здесь — хроника.", "italic", 58, 656, 1.35),
        ("Горы, море, зима. По порядку.", "sans", 46, 736, 1.85)], 4.4))

    ins("chast7", 3.4, lambda: V.silent_card([
        ("Часть седьмая.", "cond_m", 62, 430, 0.15),
        ("ГОРЫ", "cond", 150, 588, 0.55),
        ("Три с половиной километра. Дышать — по желанию.", "italic", 56, 726, 1.35)], 3.4))
    foto("k37", 3.6, [podpis("ni", "Горы. Она в кадре, он в кепке. Всё как надо.", t_in=0.6, t_out=3.4)])
    foto("k38", 3.4, [podpis("ni", "Каски выдали. Инструктаж — потом.", t_in=0.6, t_out=3.2)])
    foto("k39", 3.4, [podpis("ni", "Тропа одна. Энтузиазм общий.", t_in=0.6, t_out=3.2)])
    foto("k40", 3.5, [podpis("ni", "Снаряжение по ГОСТу. Страховка по настроению.", t_in=0.6, t_out=3.3)])
    foto("k47", 3.9, [podpis("big", "3500.", t_in=0.6, t_out=2.3, y=140),
                      podpis("ni", "Рамка красная, лица довольные.", t_in=2.4, t_out=3.7)])
    foto("k44", 3.4, [podpis("ni", "Съёмочная группа в полном составе.", t_in=0.6, t_out=3.2)])
    foto("k46", 3.5, [podpis("ni", "Снег. Все согласились, что так и должно быть.", t_in=0.6, t_out=3.3)])
    foto("k48", 3.5, [podpis("ni", "Покорено. Формально.", t_in=0.6, t_out=3.3)])
    foto("k52", 3.5, [podpis("ni", "Транспорт повышенной ворсистости.", t_in=0.6, t_out=3.3)])
    foto("k53", 3.4, [podpis("ni", "Это не лошадь. Это отдельное мнение.", t_in=0.6, t_out=3.2)])
    citatka("cit27", "cit_27.mp4", 3.9, 4.0, "«Чей туфля? — Моё!»", "Кавказская пленница, 1966")
    foto("k51", 3.4, [podpis("ni", "Обратно ехали молча, но довольные.", t_in=0.6, t_out=3.2)])

    ins("chast8", 3.4, lambda: V.silent_card([
        ("Часть восьмая.", "cond_m", 62, 430, 0.15),
        ("МОРЕ И ГОРОДА", "cond", 124, 574, 0.55),
        ("Тут не работали. Тут снимались.", "italic", 58, 726, 1.35)], 3.4))
    foto("k32", 3.6, [podpis("ni", "Море приняло всех. Без записи.", t_in=0.6, t_out=3.4)])
    foto("k33", 3.4, [podpis("ni", "Позы отработаны годами.", t_in=0.6, t_out=3.2)])
    foto("k36", 3.5, [podpis("ni", "Сердце из металла. Ничего личного.", t_in=0.6, t_out=3.3)])
    citatka("cit131", "cit_131.mp4", 135.5, 5.0, "«Где-то на белом свете»", "Кавказская пленница, 1966")
    foto("k26", 3.6, [podpis("ni", "Закат выдали по расписанию.", t_in=0.6, t_out=3.4)])
    foto("k27", 3.4, [podpis("ni", "Капитан не знал, что мы снимаем.", t_in=0.6, t_out=3.2)])
    foto("k42", 3.6, [podpis("ni", "Казань ночью. Зонт — по традиции.", t_in=0.6, t_out=3.4)])
    foto("k34", 3.4, [podpis("ni", "Город светится. Мы тоже.", t_in=0.6, t_out=3.2)])
    foto("k12", 3.5, [podpis("ni", "Набережная, замок, скамейка. Классика.", t_in=0.6, t_out=3.3)])
    foto("k24", 3.4, [podpis("ni", "Переход, асфальт, любовь.", t_in=0.6, t_out=3.2)])
    foto("k22", 3.5, [podpis("ni", "Забег. Толпа. Все бегут.", t_in=0.6, t_out=3.3)])
    citatka("cit25", "cit_25.mp4", 0.6, 4.3, "«В районе эпидемия»", "Кавказская пленница, 1966")
    foto("k23", 3.4, [podpis("ni", "Номер на груди, поддержка в тылу.", t_in=0.6, t_out=3.2)])
    foto("k29", 3.4, [podpis("ni", "Монумент. Мы рядом. Мы маленькие.", t_in=0.6, t_out=3.2)])

    ins("chast9", 3.4, lambda: V.silent_card([
        ("Часть девятая.", "cond_m", 62, 430, 0.15),
        ("ЗИМА И ПРАЗДНИК", "cond", 118, 574, 0.55),
        ("Снимали всё, что блестит.", "italic", 58, 726, 1.35)], 3.4))
    foto("k03", 3.6, [podpis("ni", "Все свои. Все в шапках.", t_in=0.6, t_out=3.4)])
    foto("k05", 3.4, [podpis("ni", "Есть кресло, в котором снимаются все.", t_in=0.6, t_out=3.2)])
    foto("k06", 3.5, [podpis("ni", "Красиво. И немного клетка.", t_in=0.6, t_out=3.3)])
    foto("k07", 3.4, [podpis("ni", "Год на вывеске. Мы внутри.", t_in=0.6, t_out=3.2)])
    foto("k04", 3.4, [podpis("ni", "Горка. Город. Победа.", t_in=0.6, t_out=3.2)])
    foto("k09", 3.5, [podpis("ni", "Снегоход взят. Курс — вверх.", t_in=0.6, t_out=3.3)])
    foto("k10", 3.7, [podpis("ni", "Награду вручили. Что в бумаге — разберём дома.", t_in=0.6, t_out=3.5)])
    foto("k18", 3.4, [podpis("ni", "Цветёт даже у фонаря.", t_in=0.6, t_out=3.2)])
    foto("k35", 3.5, [podpis("ni", "Восток, ковёр, кресло. Почти трон.", t_in=0.6, t_out=3.3)])
    citatka("cit28", "cit_28.mp4", 7.6, 4.4, "«Если б я был султан»", "Кавказская пленница, 1966")
    foto("k58", 3.8, [podpis("ni", "Стол. Все на месте. Проверено.", t_in=0.6, t_out=3.6)])
    citatka("cit1919", "cit_1919.mp4", 2.9, 4.9, "«Всё уже украдено до нас»", "Операция «Ы», 1965")
    foto("k02", 3.4, [podpis("ni", "Стена памяти. В мелках.", t_in=0.6, t_out=3.2)])

    # --- без шуток
    ins("bez_shutok", 2.8, lambda: V.silent_card([("А теперь — без шуток.", "serif", 76, 570, 0.15)], 2.8))
    foto("93ae681b", 4.6, [podpis("ni", "1941–1944. Помним.", t_in=0.9, t_out=4.4)])
    foto("k43", 4.4, [podpis("ni", "Помним.", t_in=0.8, t_out=4.2)])
    foto("k59", 4.2, [])

    # --- финал
    ins("konec", 3.6, lambda: V.silent_card([
        ("Спасибо, что были в кадре.", "serif", 74, 520, 0.20),
        ("С праздником!", "script", 118, 690, 1.20)], 3.6))
    ins("titul", 7.0, lambda: V.silent_card([
        ("Смонтировано из ваших фото и видео", "sans", 50, 400, 0.15),
        ("Музыка: Loyalty Freak Music — Go to the Picnic, Hope and Love (CC0)", "mono", 32, 492, 0.70),
        ("Вставки, титры, звук: film/vstavki.py, film/film.py", "mono", 32, 552, 1.20),
        ("Цитаты из советского кино — citatyizfilmov.ru, для домашнего просмотра", "mono", 30, 606, 1.60),
        ("Все совпадения с реальными родственниками случайны", "italic", 52, 690, 1.80)], 7.0))

    total = sum(s["dur"] for s in S) - XF * (len(S) - 1)
    return S, total


def vremena(S):
    t, out = 0.0, []
    for s in S:
        out.append(t)
        t += s["dur"] - XF
    return out


def main():
    ap = argparse.ArgumentParser(description="Собирает фильм из фото и видео")
    ap.add_argument("--out", type=Path, default=HERE / "film.mp4")
    ap.add_argument("--kadry", help="секунды через запятую: сохранить кадры")
    ap.add_argument("--kadry-dir", type=Path, default=Path(tempfile.gettempdir()) / "kadry-film")
    ap.add_argument("--scenes", help="диапазон сцен, например 3:9")
    ap.add_argument("--pere", action="store_true", help="пересобрать куски материала")
    ap.add_argument("--muzyka-a", default="go-to-the-picnic.mp3")
    ap.add_argument("--muzyka-b", default="hope-and-love.mp3")
    ap.add_argument("--bez-muzyki", action="store_true")
    ap.add_argument("--crf", type=int, default=26, help="качество финального файла: меньше — лучше")
    ap.add_argument("--iz-master", action="store_true", help="взять готовое видео из FILM_WORK/master.mp4")
    args = ap.parse_args()
    global PERE
    PERE = args.pere
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "seg").mkdir(exist_ok=True)

    S, total = sceny()
    starts = vremena(S)
    names = [s["name"] for s in S]

    if args.kadry:
        args.kadry_dir.mkdir(parents=True, exist_ok=True)
        for s in args.kadry.split(","):
            t = float(s)
            k = max(i for i, st in enumerate(starts) if st <= t + 1e-6)
            sc = S[k]
            local = t - starts[k]
            caps = [c for c in sc["caps"]]
            gen = generator(sc, caps)
            want = int(round(local * FPS))
            fr = None
            for i, f in enumerate(gen):
                fr = f
                if i >= want:
                    break
            cv2.imwrite(str(args.kadry_dir / f"{t:06.2f}.png"), fr[..., ::-1])
            print(f"{t:7.2f} с — сцена {k} «{names[k]}», внутри {local:.2f} с")
        print("кадры:", args.kadry_dir)
        return

    sel = list(range(len(S)))
    if args.scenes:
        a, b = args.scenes.split(":")
        sel = list(range(int(a), min(int(b), len(S))))
    scs = [S[i] for i in sel]
    sts = [starts[i] - starts[sel[0]] for i in sel]
    tot = sum(s["dur"] for s in scs) - XF * (len(scs) - 1)

    print(f"сцен: {len(S)}, длина {total:.1f} с ({int(total // 60)}:{total % 60:04.1f})")
    for i, s in enumerate(S):
        print(f"  {i:2d} {starts[i]:7.1f}  {s['dur']:5.1f}  {s['kind']:5s}  {s['name']}")

    # звук: мемориальная часть — вторая музыка
    i_mem = names.index("bez_shutok")
    t_mem = starts[i_mem] - starts[sel[0]]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = sobrat_zvuk(scs, sts, tot, t_mem, tmp / "voice.wav")
        if args.bez_muzyki:
            tish = tmp / "tiche.wav"
            subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo",
                            "-t", f"{tot:.3f}", "-c:a", "pcm_s16le", str(tish)], check=True)
            zvuk = smiks(raw, tish, tot, tmp / "mix.wav")
        else:
            mus = muzyka(tot, t_mem, args.muzyka_a, args.muzyka_b, tmp / "music.wav")
            zvuk = smiks(raw, mus, tot, tmp / "mix.wav")
        print("звук готов", flush=True)

        master = WORK / "master.mp4"
        if args.iz_master and master.exists():
            print("кадры не рисуем: берём", master, flush=True)
        else:
            n = montazh(scs, [s["caps"] for s in scs], master,
                        report=lambda k: print(f"  кадров: {k}", flush=True))
            print(f"видео готово: {n} кадров (ожидалось {int(round(tot * FPS))})", flush=True)

        subprocess.run([FF, "-v", "error", "-y", "-i", str(master), "-i", str(zvuk),
                        "-map", "0:v", "-map", "1:a",
                        "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf), "-profile:v", "high",
                        "-level", "4.1", "-x264-params", "keyint=50:min-keyint=25",
                        "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", str(SR),
                        "-shortest", "-movflags", "+faststart", str(args.out)], check=True)
    print(f"готово: {args.out} ({args.out.stat().st_size / 1e6:.1f} МБ)")


PERE = False

if __name__ == "__main__":
    main()
