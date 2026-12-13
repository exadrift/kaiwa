"""Pitch-preserving time stretching of 16-bit PCM audio.

llama.cpp's Qwen3-TTS rejects the OpenAI ``speed`` parameter — any request
that sets ``speed`` fails with ``400 'speed' is not supported for speech`` —
so the speaking rate cannot be controlled natively. Instead,
:mod:`backend.tts` post-processes the synthesized audio with the WSOLA
(Waveform Similarity Overlap-Add) time-stretch algorithm implemented here,
which changes the duration of speech without shifting its pitch.

The stretch is applied to a whole utterance at once. Sentences are short and
the local Qwen3-TTS server synthesizes roughly three times faster than real
time, so buffering one sentence only adds a fraction of a second of latency.
"""

import numpy as np

# Window and synthesis-hop sizes in milliseconds. The synthesis hop is fixed
# while the analysis hop scales with the speed factor, so the overlap between
# consecutive output segments (window - synthesis hop) stays constant across
# the whole supported factor range and the overlap-add reconstruction stays
# uniform.
_WINDOW_MS = 45
_SYN_HOP_MS = 15
_MIN_WINDOW = 256


def stretch_pcm(pcm: bytes, sample_rate: int, factor: float) -> bytes:
    """Time-stretch 16-bit mono PCM so its duration is divided by ``factor``.

    Args:
        pcm: Raw signed 16-bit little-endian mono samples.
        sample_rate: Sample rate in Hz (e.g. 24000).
        factor: Speed multiplier; above 1 makes the audio shorter/faster,
            below 1 longer/slower. 1.0 returns ``pcm`` unchanged.

    Returns:
        The stretched audio as 16-bit little-endian mono PCM bytes.

    Raises:
        ValueError: If ``factor`` is not positive.
    """
    if factor <= 0:
        msg = f"Speed factor must be positive, got {factor}"
        raise ValueError(msg)
    if abs(factor - 1.0) < 1e-3:
        return pcm
    pcm = pcm[: len(pcm) & ~1]  # drop a trailing odd byte (incomplete sample)
    if len(pcm) < 2 * _MIN_WINDOW:
        return pcm  # too short to stretch meaningfully
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    stretched = _wsola(samples, sample_rate, factor)
    length = int(round(len(samples) / factor))
    return np.clip(stretched[:length], -32768, 32767).astype("<i2").tobytes()


def _wsola(x: np.ndarray, sample_rate: int, factor: float) -> np.ndarray:
    """Run WSOLA over ``x``; the output is about ``len(x) / factor`` samples long."""
    window = max(_MIN_WINDOW, int(sample_rate * _WINDOW_MS / 1000))
    syn_hop = max(64, int(sample_rate * _SYN_HOP_MS / 1000))
    # Every output segment advances by syn_hop while the input advances by
    # syn_hop * factor, so the output duration ends up len(x) / factor.
    ana_hop = max(1, min(int(round(syn_hop * factor)), window))
    overlap = window - syn_hop  # constant output overlap between segments
    # The search tolerance must cover the nominal offset syn_hop - ana_hop
    # (where the ideal match sits relative to the analysis grid), plus margin.
    tol = abs(syn_hop - ana_hop) + window // 4

    # Zero-pad the tail so the last window fits; the stretched tail is silence.
    padded = np.concatenate([x, np.zeros(window, dtype=np.float32)])
    n = len(padded)
    out_len = int(round((len(x) + window) / factor)) + window + 2 * syn_hop
    out = np.zeros(out_len, dtype=np.float32)
    win_sum = np.zeros(out_len, dtype=np.float32)
    hann = np.hanning(window + 1)[:window].astype(np.float32)  # periodic Hann

    # Cumulative sums of squared samples, so the alignment search below can
    # compute candidate window energies in O(1).
    energy = np.concatenate([[0.0], np.cumsum(padded * padded, dtype=np.float32)])

    prev: np.ndarray | None = None
    in_pos = 0
    out_pos = 0
    while in_pos + window <= n:
        offset = 0
        if prev is not None and overlap > 0:
            offset = _alignment_offset(padded, energy, prev, in_pos, window, syn_hop, tol)
        start = in_pos + offset
        out[out_pos : out_pos + window] += padded[start : start + window] * hann
        win_sum[out_pos : out_pos + window] += hann
        prev = padded[start : start + window]
        in_pos += ana_hop
        out_pos += syn_hop

    return out / np.maximum(win_sum, 1e-6)


def _alignment_offset(
    padded: np.ndarray,
    energy: np.ndarray,
    prev: np.ndarray,
    in_pos: int,
    window: int,
    syn_hop: int,
    tol: int,
) -> int:
    """Return the input offset (within ±``tol``) that best continues ``prev``.

    WSOLA picks, for every new segment, the shift whose overlap region with
    the previous segment is most similar (normalized cross-correlation). That
    keeps the overlap-add joints waveform-coherent, which is what avoids the
    phasiness and clicks of plain resampling.
    """
    overlap = window - syn_hop
    ref = prev[syn_hop : syn_hop + overlap]  # previous segment's tail in the shared region
    ref_len = len(ref)
    ref_energy = float(ref @ ref)
    lo = max(-tol, -in_pos)
    hi = min(tol, len(padded) - window - in_pos)
    if hi < lo:
        return 0
    starts = np.arange(in_pos + lo, in_pos + hi + 1)
    region = padded[int(starts[0]) : int(starts[-1]) + ref_len]
    dots = np.correlate(region, ref, mode="valid")  # one dot product per candidate
    cand_energy = energy[starts + ref_len] - energy[starts]
    scores = dots / np.sqrt(np.maximum(cand_energy * ref_energy, 1e-12))
    return int(starts[int(np.argmax(scores))] - in_pos)
