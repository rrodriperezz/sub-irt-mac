# sub-irt-mac

live subtitles for whatever is playing on your mac.

it grabs the audio with blackhole, runs it through whisper and shows the text at the bottom of the screen.

## install

```
brew install blackhole-2ch ffmpeg uv
uv venv --python 3.12
uv pip install -r requirements.txt
```

restart the mac after installing blackhole.

in audio midi setup, create a multi-output device with your headphones and blackhole 2ch, then pick it as the output in system settings > sound. otherwise no audio reaches blackhole.

## run

```
.venv/bin/python transcribe.py
```

the first time it asks for microphone permission for the terminal, allow it.

`--language es` if everything is in one language. `--model turbo` if you want it more accurate.

## tests

```
uv pip install -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest
```
