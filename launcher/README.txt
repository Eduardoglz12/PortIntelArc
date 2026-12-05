Foxhound — Intel Arc Edition
============================

A compatibility layer that runs one Xbox Series title natively on Windows,
optimized for Intel Arc GPUs (Battlemage B580, Xe2-HPG, 12 GB) with full
Intel XeSS 2 support (XeSS-SR XMX + XeSS-FG + XeLL).
No game files or Intel DLLs are included: bring your own copy.

What you need
-------------
- Your own copy of the title (its folder with the .exe).
- Windows 11, 64-bit (or Windows 10 with the D3D12 Agility SDK), Intel Arc
  graphics card (B580 12 GB recommended) with Resizable BAR (ReBAR) enabled
  in BIOS and current Intel Arc Graphics drivers.
- 32 GB of RAM (keep Windows' page file enabled), an SSD for the title's files.
- 12 GB of video memory for the Series X profile at 1440p. Less: choose the
  Series S profile ("1080p class").
- For Intel XeSS 2 (XeSS-SR XMX, XeSS-FG 2x/3x/4x, XeLL): download the Intel
  XeSS SDK from https://github.com/intel/xess/releases, unpack its bin\ folder
  (libxess.dll, libxess_fg.dll, libxell.dll), and select it in the launcher's
  "XeSS 2 SDK folder" row (or place it in a `xess` folder beside Foxhound.exe).

Verified on: Intel Arc B580 Graphics (12 GB, Xe2-HPG, driver 32.0.101.9175),
Windows 11, 1440p Series X profile, Intel XeSS 2 (SR XMX + FG up to 4x + XeLL).

Start
-----
1. Unpack the .zip anywhere. Keep Foxhound.exe and victory.exe together.
2. Start Foxhound.exe. Windows may warn about an unknown publisher (the
   programs are not signed): "More info" > "Run anyway". You can build both
   programs yourself from the source instead (see the repository's README).
3. First start: choose the folder that holds your copy of the title. This is
   asked once. A shortcut "Foxhound" is put on the desktop.
   "Cache folder" (optional): where the translated shaders and compiled
   pipelines are kept (several GB). The default is on drive C:; choose a
   folder on another drive if C: is short of room. They are made again
   there on the next start.
4. Choose your settings and press Play.
   "Recommended settings" (top right) checks this PC: graphics card and
   its memory, monitor resolution and refresh rate, RAM, processor threads
   and Windows' GPU scheduling. It shows what it found and what it would
   set, and sets it only if you agree. Measured on one PC (RTX 4070 SUPER
   12 GB, 1440p); for other hardware its choices are rules, not tests.
   - First time, and after an update of Foxhound: the title's shaders are
     translated behind a loading screen (2 to 5 minutes).
   - Every time: the pipelines earlier runs asked for are compiled (seconds;
     minutes after an update of Foxhound or of the graphics driver).
   - The first time you reach a scene, its pipelines are compiled while you
     play (short hitches). They are remembered; the next start compiles them
     ahead.
5. While playing, F1 opens the settings. Each one says whether it takes
   effect "at once" or "after restart". "Controls", "Restart the game" and
   "Quit the game" are there too.

Controls
--------
A gamepad works. For keyboard and mouse, "Controls" in the launcher or the F1
menu gives every pad function two keys or mouse buttons and sets mouse look
(on/off, sensitivity, invert). Changes apply at once. Defaults: WASD move,
mouse or IJKL look, Enter or Space = A, Backspace = B, X = X, Y = Y,
Esc = Menu, Tab = View, Q/E = bumpers, right/left mouse button or Z/C =
left/right trigger, F or Shift = left stick press, H or middle button = right
stick press, arrow keys = d-pad.

Settings
--------
Resolution       1080p class = Series S profile (lightest);
                 1440p, 3440x1440 ultrawide, or 4K = Series X profile.
Intel XeSS-SR    Off / Native AA / Ultra Quality Plus / Ultra Quality /
                 Quality / Balanced / Performance (XMX hardware acceleration).
XeSS-FG FrameGen Off / Intel XeSS-FG 2x, 3x, 4x + XeLL / AMD FSR 3 / Lossless.
Intel XeLL       Auto (On with XeSS-FG) / Always On / On + Sleep / Off.
Display          Fullscreen (borderless) / borderless window / window.
VRAM limit       The most video memory the layer plans with. Auto = what
                 Windows reports for your card (12 GB on Arc B580).
Texture loading  All detail loaded (12 GB or more) / detail on demand.
Frame rate       The title's own 30 fps / 40 fps / 60 fps target.
Process priority Normal / above normal / high.
Further switches One NAME=value a line; see the repository's README.

Where things are
----------------
Settings   %LOCALAPPDATA%\foxhound\launcher.ini
Logs       %LOCALAPPDATA%\foxhound\logs   (attach the newest to a bug report)
Caches     %LOCALAPPDATA%\victory\cache   (shaders and pipelines; safe to delete)
Saves      %LOCALAPPDATA%\victory\data
Controls   %LOCALAPPDATA%\foxhound\controls.txt

Known problems are listed in the release notes and the repository's README.
