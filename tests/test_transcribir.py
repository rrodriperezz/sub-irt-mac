import io
import os
import subprocess

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from transcribir import FRAME, MAX_BLOQUE, PAUSA, Overlay, bloques, comando_ffmpeg, leer_frames

VOZ = np.full(FRAME, 0.5, np.float32)
SILENCIO = np.zeros(FRAME, np.float32)


def test_silencio_no_genera_bloques():
    assert list(bloques([SILENCIO] * 50)) == []


def test_la_pausa_cierra_el_bloque():
    resultado = list(bloques([VOZ] * 10 + [SILENCIO] * PAUSA + [VOZ] * 3))
    assert [len(b) // FRAME for b in resultado] == [10 + PAUSA, 3]


def test_voz_continua_se_corta_en_el_maximo():
    resultado = list(bloques([VOZ] * (MAX_BLOQUE + 5)))
    assert [len(b) // FRAME for b in resultado] == [MAX_BLOQUE, 5]


def test_leer_frames_descarta_el_resto_incompleto():
    pcm = (np.full(FRAME * 2 + 7, 16384, np.int16)).tobytes()
    frames = list(leer_frames(io.BytesIO(pcm)))
    assert len(frames) == 2
    assert frames[0].dtype == np.float32 and frames[0][0] == pytest.approx(0.5)


def test_ffmpeg_entrega_un_bloque_por_tono_seguido_de_silencio():
    # 2 s de tono y 1 s de silencio: el mismo camino que el audio de BlackHole
    cmd = comando_ffmpeg("lavfi", "sine=frequency=440:duration=2,apad=pad_dur=1")
    salida = subprocess.run(cmd, capture_output=True, check=True).stdout
    resultado = list(bloques(leer_frames(io.BytesIO(salida))))
    assert len(resultado) == 1
    assert 2.0 <= len(resultado[0]) / 16000 <= 2.0 + PAUSA / 10


def test_overlay_muestra_el_texto_abajo_al_centro():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    overlay = Overlay()
    overlay.mostrar("Hola, esto es una prueba")
    pantalla = app.primaryScreen().availableGeometry()
    assert overlay.isVisible() and overlay.text() == "Hola, esto es una prueba"
    assert abs(overlay.geometry().center().x() - pantalla.center().x()) <= 1
    assert overlay.geometry().bottom() < pantalla.bottom()
    assert overlay.ocultar.isActive()
