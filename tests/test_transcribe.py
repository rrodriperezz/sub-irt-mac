import io
import os
import subprocess

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import queue

from transcribe import (
    FRAME, MAX_CHUNK, PARTIAL_EVERY, PAUSE, Overlay, Segmenter, chunks, drain,
    ffmpeg_command, read_frames, worth_transcribing,
)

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


def feed_all(frames):
    seg = Segmenter()
    events = [e for f in frames if (e := seg.feed(f))]
    return [(len(audio) // FRAME, final) for audio, final in events]


def test_partials_grow_every_500ms_while_talking():
    events = feed_all([VOICE] * (PARTIAL_EVERY * 3) + [SILENCE] * PAUSE)
    n = PARTIAL_EVERY
    assert events == [(n, False), (2 * n, False), (3 * n, False), (3 * n + PAUSE, True)]


def test_no_partials_during_silence():
    assert feed_all([SILENCE] * 50) == []


def test_partial_counter_restarts_after_final():
    short = PARTIAL_EVERY - 1  # too short for a partial of its own
    events = feed_all([VOICE] * short + [SILENCE] * PAUSE + [VOICE] * PARTIAL_EVERY)
    assert events == [(short + PAUSE, True), (PARTIAL_EVERY, False)]


def test_worth_transcribing_skips_outdated_partials():
    a, b, c, d = (np.zeros(1),) * 4
    events = [(a, False), (b, False), (c, True), (d, False)]
    assert [final for _, final in worth_transcribing(events)] == [True, False]
    assert worth_transcribing(events)[1][0] is d
    assert worth_transcribing([(a, False), (b, False)]) == [(b, False)]
    assert worth_transcribing([]) == []


def test_drain_takes_everything_queued():
    q = queue.Queue()
    for i in range(5):
        q.put(i)
    assert drain(q) == [0, 1, 2, 3, 4]
    assert q.empty()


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
