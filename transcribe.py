"""Live subtitles for whatever is playing on the Mac: BlackHole -> ffmpeg -> Whisper -> overlay."""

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
THRESHOLD = 0.01  # RMS below this counts as silence
PAUSE = 6  # 600 ms of silence closes a chunk
MAX_CHUNK = 80  # 8 s: longer text doesn't fit comfortably in two lines


def ffmpeg_command(fmt: str, source: str) -> list[str]:
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", fmt, "-i", source,
        "-ac", "1", "-ar", str(SR), "-f", "s16le", "-",
    ]


def read_frames(stream):
    while len(data := stream.read(FRAME * 2)) == FRAME * 2:
        yield np.frombuffer(data, np.int16).astype(np.float32) / 32768


def chunks(frames):
    """Group frames into chunks, split on each pause or every 8 s."""
    chunk, silence = [], 0
    for frame in frames:
        sound = np.sqrt(np.mean(frame**2)) > THRESHOLD
        if sound or chunk:
            chunk.append(frame)
        silence = 0 if sound else silence + 1
        if chunk and (silence >= PAUSE or len(chunk) >= MAX_CHUNK):
            yield np.concatenate(chunk)
            chunk, silence = [], 0
    if chunk:
        yield np.concatenate(chunk)


class Overlay(QLabel):
    def __init__(self) -> None:
        super().__init__()
        # No Qt.Tool: on macOS those windows hide when the app loses focus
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
        self.hide_timer = QTimer(self, singleShot=True, interval=6000)
        self.hide_timer.timeout.connect(self.hide)

    def paintEvent(self, event) -> None:
        # With WA_TranslucentBackground Qt skips the stylesheet background on a top-level window
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(8, 8, 8, 190))
        p.drawRoundedRect(self.rect(), 12, 12)
        p.end()
        super().paintEvent(event)

    def show_text(self, text: str) -> None:
        screen = QGuiApplication.primaryScreen().availableGeometry()
        width = int(screen.width() * 0.7)
        self.setText(text)
        self.setFixedSize(width, self.heightForWidth(width))
        self.move(screen.center().x() - width // 2, screen.bottom() - self.height() - 60)
        self.show()
        self.hide_timer.start()


class Bridge(QObject):
    text = Signal(str)
    done = Signal()


def listen(args: argparse.Namespace, bridge: Bridge) -> None:
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    ffmpeg = subprocess.Popen(ffmpeg_command(args.format, args.input), stdout=subprocess.PIPE)
    print(f"Listening to {args.input} (Ctrl+C to quit)", file=sys.stderr)
    for audio in chunks(read_frames(ffmpeg.stdout)):
        # vad_filter stops Whisper from hallucinating text on noise-only chunks
        segments, _ = model.transcribe(
            audio, language=args.language, beam_size=1, vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments)
        if text:
            print(text, flush=True)
            bridge.text.emit(text)
    # CTranslate2 aborts with "terminate called" if it's destroyed during interpreter shutdown
    del model
    bridge.done.emit()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="small", help="tiny, base, small, medium, turbo")
    p.add_argument("--language", help="es, en... (auto-detected if omitted)")
    p.add_argument("--format", default="avfoundation", help="ffmpeg input format")
    p.add_argument("--input", default=":BlackHole 2ch", help="device or file")
    args = p.parse_args()

    # Qt swallows Ctrl+C; ffmpeg gets it too and exits on its own
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app = QApplication(sys.argv)
    overlay = Overlay()
    bridge = Bridge()
    bridge.text.connect(overlay.show_text)
    bridge.done.connect(app.quit)
    threading.Thread(target=listen, args=(args, bridge), daemon=True).start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
