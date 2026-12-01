import io
import os
import subprocess

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from transcribe import FRAME, MAX_CHUNK, PAUSE, Overlay, chunks, ffmpeg_command, read_frames

VOICE = np.full(FRAME, 0.5, np.float32)
SILENCE = np.zeros(FRAME, np.float32)


def test_silence_yields_no_chunks():
    assert list(chunks([SILENCE] * 50)) == []


def test_pause_closes_the_chunk():
    result = list(chunks([VOICE] * 10 + [SILENCE] * PAUSE + [VOICE] * 3))
    assert [len(c) // FRAME for c in result] == [10 + PAUSE, 3]


def test_continuous_voice_is_split_at_max():
    result = list(chunks([VOICE] * (MAX_CHUNK + 5)))
    assert [len(c) // FRAME for c in result] == [MAX_CHUNK, 5]


def test_read_frames_drops_incomplete_tail():
    pcm = np.full(FRAME * 2 + 7, 16384, np.int16).tobytes()
    frames = list(read_frames(io.BytesIO(pcm)))
    assert len(frames) == 2
    assert frames[0].dtype == np.float32 and frames[0][0] == pytest.approx(0.5)


def test_ffmpeg_tone_then_silence_is_one_chunk():
    # 2 s tone + 1 s silence, through the same path as BlackHole audio
    cmd = ffmpeg_command("lavfi", "sine=frequency=440:duration=2,apad=pad_dur=1")
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    result = list(chunks(read_frames(io.BytesIO(out))))
    assert len(result) == 1
    assert 2.0 <= len(result[0]) / 16000 <= 2.0 + PAUSE / 10


def test_overlay_shows_text_bottom_center():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    overlay = Overlay()
    overlay.show_text("hello, this is a test")
    screen = app.primaryScreen().availableGeometry()
    assert overlay.isVisible() and overlay.text() == "hello, this is a test"
    assert abs(overlay.geometry().center().x() - screen.center().x()) <= 1
    assert overlay.geometry().bottom() < screen.bottom()
    assert overlay.hide_timer.isActive()
