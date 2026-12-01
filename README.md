# sub-irt-mac

Versión mínima de SUB_IRT para macOS: lo que suena en la Mac aparece como subtítulos abajo al centro de la pantalla.

`transcribir.py` hace todo en un archivo: ffmpeg lee el audio de **BlackHole**, una placa de sonido virtual por donde pasa todo lo que suena. El audio se corta en bloques en cada pausa (o a los 8 s), faster-whisper los transcribe en CPU y una ventana sin bordes, siempre arriba, muestra el texto durante 6 s. Anda en Macs con chip M y en Intel.

## Instalación (una sola vez)

```bash
brew install blackhole-2ch ffmpeg uv
```

Después de instalar, reiniciar la Mac para que aparezca BlackHole. Para seguir escuchando el audio:

1. **Configuración de Audio MIDI** → **+** → **Crear dispositivo de salida múltiple**. Marcar los auriculares o parlantes y **BlackHole 2ch**.
2. **Ajustes → Sonido → Salida**: elegir ese dispositivo múltiple. Con él, las teclas de volumen no andan; el volumen se cambia en cada app.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

## Uso

```bash
.venv/bin/python transcribir.py              # --idioma es para fijar el idioma, --modelo turbo para más precisión
```

La primera vez, macOS pide permiso de **Micrófono** para la Terminal: sin él no se puede leer BlackHole. El modelo `small` (~500 MB) se descarga en el primer arranque.

- **No aparece nada:** revisar que la salida del sistema sea el dispositivo múltiple, y listar los dispositivos con `ffmpeg -f avfoundation -list_devices true -i ""`.
- **Pantalla completa nativa** (botón verde): el overlay no se ve encima, porque cada una de esas apps tiene su propio Space. En ventana sí se ve.

## Tests

```bash
uv pip install -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```

Cubren el corte en bloques, la lectura del audio de ffmpeg y la ubicación del overlay. No cargan Whisper. CI los corre en macOS y en Ubuntu.

En Linux la app se prueba con el monitor de PipeWire en lugar de BlackHole: `--formato pulse --entrada @DEFAULT_MONITOR@`.
