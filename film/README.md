# Фильм из ваших фото и видео

Два скрипта: `vstavki.py` рисует вставки (отсчёт плёнки, титры, карточку архива,
экстренные новости, «спустя сорок минут»), `film.py` собирает из них и вашего
материала готовый фильм — со склейками, подписями, музыкой и звуком с клипов.

## Что получилось

`film/film.mp4` — 1920×1080, 25 к/с, H.264 + AAC. Сцены идут по частям:
лето, дача, культурная программа, красота, зима, все вместе.

Все тексты — в функции `sceny()` в конце `film.py`. Там же порядок, длительности
и то, какой файл в какой сцене. Меняете строку — пересобираете фильм.

```python
foto("7ede8c78", 3.8, [podpis("ni", "Урожай не поместился в кадр.", t_in=0.7, t_out=3.6)])
klip("grib", "22550117485250 (1).mp4", 0.4, 10.4, sound=True, caps=[...])
ins("chast2", 3.4, lambda: V.silent_card([...]))
```

- `foto(файл, секунды, подписи)` — фото с медленным наездом на размытом фоне.
- `klip(имя, файл, с какой секунды, сколько секунд, подписи, sound=True)` — кусок
  видео; `slow=0.5` замедляет вдвое, `round=720` делает круглое сообщение.
- `ins(имя, секунды, генератор)` — рисованная вставка.
- `podpis("ni", текст, t_in, t_out)` — нижняя плашка; `"big"` — крупно по центру;
  `"tag"` — мелкая метка в углу.

## Запуск

```bash
pip install numpy scipy pillow opencv-python-headless uharfbuzz imageio-ffmpeg
npm install --prefix ~/.cache/film-fonts @expo-google-fonts/{oswald,old-standard-tt,pt-mono,caveat,pacifico,rubrik-distressed,golos-text}

python film/film.py                          # весь фильм -> film/film.mp4
python film/film.py --crf 24                 # лучше качество, файл больше
python film/film.py --kadry 12,80,150        # отдельные кадры для проверки
python film/film.py --scenes 3:9             # только часть сцен
python film/film.py --pere                   # пересобрать куски из исходников
```

Материал берётся из `~/film-src` (`FILM_SRC`), музыка — из `~/film-src/music`
(`FILM_MUSIC`), рабочие куски — в `/tmp/filmwork`. Исходники и готовый файл лежат
вне репозитория: репозиторий публичный, семейное видео туда не кладём.

## Музыка

- Loyalty Freak Music — «Go to the Picnic», «Hope and Love» (CC0, указывать автора
  не обязательно, но в титрах указан).
- Треки взяты из https://github.com/CommanderWaterford/cutpoet-music-mirror, там же
  лежит `manifest.toml` с лицензиями. Если захочется другой трек — положите mp3
  в `~/film-src/music` и укажите имя в `--muzyka-a` / `--muzyka-b`.
- Треки Kevin MacLeod из того же набора (Carefree, Sneaky Snitch, Fluffing a Duck)
  требуют строку об авторстве в титрах — CC BY 4.0.

## Звук

Речь с клипов идёт как есть: громкость каждого куска задаётся `gain`, музыка
автоматически приглушается под голосом (`sidechaincompress`), общая громкость
приводится к −16 LUFS.
