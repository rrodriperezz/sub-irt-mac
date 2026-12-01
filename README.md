# sub-irt-mac

subtitulos en vivo de lo que suena en la mac. es una version chica de sub_irt.

agarra el audio con blackhole, lo pasa por whisper y lo muestra abajo en la pantalla.

## instalar

```
brew install blackhole-2ch ffmpeg uv
uv venv --python 3.12
uv pip install -r requirements.txt
```

despues de instalar blackhole hay que reiniciar la mac.

en configuracion de audio midi crear un dispositivo de salida multiple con los auriculares y blackhole 2ch, y ponerlo como salida en ajustes > sonido. si no, el audio no llega a blackhole.

## usar

```
.venv/bin/python transcribir.py
```

la primera vez pide permiso de microfono para la terminal, hay que darlo.

`--idioma es` si es todo en español. `--modelo turbo` si queres que sea mas preciso.

## tests

```
uv pip install -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest
```
