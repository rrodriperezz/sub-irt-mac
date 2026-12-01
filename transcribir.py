"""Subtitulos en vivo de lo que suena en la Mac: BlackHole -> ffmpeg -> Whisper -> overlay."""

import argparse
import signal
import subprocess
import sys
import threading

import numpy as np
from faster_whisper import WhisperModel
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter
from PySide6.QtWidgets import QApplication, QLabel

SR = 16000
FRAME = SR // 10  # 100 ms
UMBRAL = 0.01  # RMS bajo el cual un frame cuenta como silencio
PAUSA = 6  # 600 ms de silencio cierran el bloque
MAX_BLOQUE = 80  # 8 s: mas largo no entra comodo en dos lineas


def comando_ffmpeg(formato: str, entrada: str) -> list[str]:
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", formato, "-i", entrada,
        "-ac", "1", "-ar", str(SR), "-f", "s16le", "-",
    ]


def leer_frames(stream):
    while len(data := stream.read(FRAME * 2)) == FRAME * 2:
        yield np.frombuffer(data, np.int16).astype(np.float32) / 32768


def bloques(frames):
    """Junta frames en bloques que se cortan en cada pausa o a los 8 s."""
    bloque, silencio = [], 0
    for frame in frames:
        sonido = np.sqrt(np.mean(frame**2)) > UMBRAL
        if sonido or bloque:
            bloque.append(frame)
        silencio = 0 if sonido else silencio + 1
        if bloque and (silencio >= PAUSA or len(bloque) >= MAX_BLOQUE):
            yield np.concatenate(bloque)
            bloque, silencio = [], 0
    if bloque:
        yield np.concatenate(bloque)


class Overlay(QLabel):
    def __init__(self) -> None:
        super().__init__()
        # Sin Qt.Tool: en macOS esas ventanas se esconden cuando la app pierde el foco
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
            | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignCenter)
        self.setFont(QFont("Helvetica Neue", 26, QFont.DemiBold))
        self.setStyleSheet("color: white; padding: 12px 20px;")
        self.ocultar = QTimer(self, singleShot=True, interval=6000)
        self.ocultar.timeout.connect(self.hide)

    def paintEvent(self, evento) -> None:
        # Con WA_TranslucentBackground Qt no pinta el background del stylesheet en una ventana suelta
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(8, 8, 8, 190))
        p.drawRoundedRect(self.rect(), 12, 12)
        p.end()
        super().paintEvent(evento)

    def mostrar(self, texto: str) -> None:
        pantalla = QGuiApplication.primaryScreen().availableGeometry()
        ancho = int(pantalla.width() * 0.7)
        self.setText(texto)
        self.setFixedSize(ancho, self.heightForWidth(ancho))
        self.move(pantalla.center().x() - ancho // 2, pantalla.bottom() - self.height() - 60)
        self.show()
        self.ocultar.start()


class Puente(QObject):
    texto = Signal(str)
    fin = Signal()


def escuchar(args: argparse.Namespace, puente: Puente) -> None:
    modelo = WhisperModel(args.modelo, device="cpu", compute_type="int8")
    ffmpeg = subprocess.Popen(comando_ffmpeg(args.formato, args.entrada), stdout=subprocess.PIPE)
    print(f"Escuchando {args.entrada} (Ctrl+C para salir)", file=sys.stderr)
    for audio in bloques(leer_frames(ffmpeg.stdout)):
        # vad_filter evita que Whisper invente texto en bloques que son solo ruido
        segmentos, _ = modelo.transcribe(
            audio, language=args.idioma, beam_size=1, vad_filter=True,
            condition_on_previous_text=False,
        )
        texto = " ".join(s.text.strip() for s in segmentos)
        if texto:
            print(texto, flush=True)
            puente.texto.emit(texto)
    # Si CTranslate2 se destruye durante el cierre de Python, aborta con "terminate called"
    del modelo
    puente.fin.emit()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modelo", default="small", help="tiny, base, small, medium, turbo")
    p.add_argument("--idioma", help="es, en... (sin esto lo detecta solo)")
    p.add_argument("--formato", default="avfoundation", help="formato de entrada de ffmpeg")
    p.add_argument("--entrada", default=":BlackHole 2ch", help="dispositivo o archivo")
    args = p.parse_args()

    # Qt no deja pasar Ctrl+C a Python; ffmpeg lo recibe igual y se cierra solo
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app = QApplication(sys.argv)
    overlay = Overlay()
    puente = Puente()
    puente.texto.connect(overlay.mostrar)
    puente.fin.connect(app.quit)
    threading.Thread(target=escuchar, args=(args, puente), daemon=True).start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
