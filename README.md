# Auto chess player

## Files

- `play_chess.py` - the complete one-file player.
- `requirements.txt` - Python packages.
- `stockfish/stockfish/stockfish-windows-x86-64-universal.exe` - Stockfish 19, already downloaded.
- `output/calibration.json` - created after calibration.

## Edit these values at the top of `play_chess.py` if needed

- `ADB_PATH` - uses `ADB_PATH` env var, then `adb` on PATH, then the detected Android SDK path for this PC.
- `STOCKFISH_PATH` - defaults to the downloaded Stockfish 19 executable above.
- `MOVE_TIME` - engine search time per move in seconds, default `1.0`.
- `OUTPUT_DIR` - screenshots and calibration, default `output/`.

`APP_PACKAGE` is optional and can be used to record the app package name; it is not required by the player.

## Exact commands

From `D:\chess`:

```powershell
python -m pip install -r requirements.txt
& "C:\Users\neela\AppData\Local\Android\Sdk\platform-tools\adb.exe" devices
python play_chess.py --calibrate
python play_chess.py
```

If automatic corner detection fails, `--calibrate` asks you to type the four board corners from the saved screenshot. You can also supply them without prompting:

```powershell
python play_chess.py --calibrate --color white --corners "120 340 920 340 920 1140 120 1140"
```

Substitute your actual corner coordinates and color. Delete `output/calibration.json` or use `--calibrate` again to redo calibration.

## What to do on your phone

1. Connect the phone by USB and accept the USB-debugging prompt.
2. Open your chess app and start the match yourself.
3. Start from the initial board position for calibration.
4. Keep the app in the foreground, screen on, and do not touch the display.
5. Make sure the whole board is visible and no dialog, keyboard, or popup covers it.
6. The script waits for the opponent, then plays automatically with taps.
7. Say `start` in the chat to run `python play_chess.py`.

## Notes

- The script uses `adb exec-out screencap -p` and reads PNG bytes directly. It never saves screenshots to the phone.
- It keeps all piece types in a `python-chess` Board and infers moves from 64 downscaled square signatures; it does not classify piece images.
- Each move logs screenshot, warp, signature, engine, tap, verify, and total time.
- If a tap is rejected or the state slips, it resyncs from the screenshot and continues.
