"""Tests for the pitch-preserving time stretch."""

import numpy as np
import pytest

from backend.timestretch import stretch_pcm

RATE = 24000


def _sine(seconds: float, freq: float = 440.0) -> bytes:
    t = np.arange(int(seconds * RATE)) / RATE
    return (np.sin(2 * np.pi * freq * t) * 12000).astype("<i2").tobytes()


def test_identity_factor_returns_input_unchanged():
    pcm = _sine(1.0)
    assert stretch_pcm(pcm, RATE, 1.0) == pcm


def test_speed_up_shortens_output():
    pcm = _sine(2.0)
    out = stretch_pcm(pcm, RATE, 1.5)
    assert len(out) == pytest.approx(len(pcm) / 1.5, rel=0.02)
    assert len(out) % 2 == 0


def test_slow_down_lengthens_output():
    pcm = _sine(2.0)
    out = stretch_pcm(pcm, RATE, 0.75)
    assert len(out) == pytest.approx(len(pcm) / 0.75, rel=0.02)


def test_stretch_preserves_pitch():
    pcm = _sine(2.0, freq=440.0)
    out = stretch_pcm(pcm, RATE, 1.6)
    samples = np.frombuffer(out, dtype="<i2").astype(np.float64)
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    freqs = np.fft.rfftfreq(len(samples), d=1 / RATE)
    peak = freqs[np.argmax(spectrum)]
    assert abs(peak - 440.0) < 10.0


def test_stretched_burst_keeps_its_position():
    # A 0.3 s burst followed by silence: after a 2x speed-up the burst must
    # still occupy the first part of the output and the tail must stay quiet.
    t = np.arange(RATE) / RATE
    burst = (np.sin(2 * np.pi * 220 * t) * 10000 * (t < 0.3)).astype("<i2")
    out = stretch_pcm(burst.tobytes(), RATE, 2.0)
    samples = np.frombuffer(out, dtype="<i2").astype(np.float64)
    assert len(samples) == pytest.approx(RATE / 2, rel=0.02)
    half = len(samples) // 2
    assert np.sum(samples[:half] ** 2) > 10 * np.sum(samples[half:] ** 2) + 1


def test_short_input_passes_through():
    pcm = _sine(0.005)  # 120 samples — shorter than one window
    assert stretch_pcm(pcm, RATE, 1.5) == pcm


def test_nonpositive_factor_raises():
    with pytest.raises(ValueError):
        stretch_pcm(_sine(0.5), RATE, 0.0)
