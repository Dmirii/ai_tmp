# Vault-Tec Desktop — персональный набор для Windows 11

Небольшой личный набор оформления в духе ретро-футуристических компьютерных терминалов Fallout 1/2: янтарно-зелёный моноширинный текст, панель-терминал, обои и простые иконки. Это неофициальный фанатский проект; игровые файлы и логотипы Fallout не включены.

## Состав

- `wallpaper/terminal.svg` — исходник обновлённых обоев; `wallpaper/terminal-4k.png` — готовая версия 3840×2160 с рамками под ярлыки.
- `rainmeter/VaultTerminal/VaultTerminal.ini` — виджет-панель для бесплатного Rainmeter.
- `rainmeter/AICStatus/AICStatus.ini` — прозрачный Rainmeter-индикатор AIC с мигающим LED.
- `windows-terminal/VaultTec.json` — фрагмент цветовой схемы Windows Terminal.
- `icons/` — исходники простых иконок в SVG.
- `docs/SETUP_RU.md` — установка и настройка рабочего стола, меню «Пуск» и значков.

## Быстрый старт

1. Установите Rainmeter и Windows Terminal из Microsoft Store или официальных источников.
2. Скопируйте папку `rainmeter/VaultTerminal` в `%USERPROFILE%\Documents\Rainmeter\Skins\` и загрузите `VaultTerminal.ini` через Rainmeter → Manage.
3. Скопируйте `windows-terminal/VaultTec.json` в `%LOCALAPPDATA%\Microsoft\Windows Terminal\Fragments\VaultTec\` (создайте папки, если их нет), полностью закройте и снова откройте Windows Terminal. Затем выберите схему `Vault-Tec Amber` в настройках профиля.
4. Назначьте `wallpaper/terminal-4k.png` фоном через **Параметры → Персонализация → Фон**.
5. Для мигающего индикатора AIC загрузите в Rainmeter `AICStatus/AICStatus.ini`; подробности по остальным настройкам — в `docs/SETUP_RU.md`.

Все изменения обратимы вручную. Набор не заменяет системные файлы и не требует прав администратора.
