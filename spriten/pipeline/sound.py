"""Make a raw sound effect usable in a game: trimmed, faded and at an even volume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .music import SAMPLE_RATE, crossfade_loop, load_48k, loop_seam_metrics

SILENT_PEAK = 10 ** (-50 / 20)
PEAK_CEILING = 10 ** (-1 / 20)
MAX_GAIN = 10 ** (24 / 20)  # more would mostly raise noise
# Loudest 0.1 s of a one-shot, and of a loop, which plays under everything else.
ONE_SHOT_DB, LOOP_DB = -14.0, -22.0


class SilentSound(ValueError):
    pass


def loop_fade(seconds: float) -> float:
    return min(1.0, seconds / 4)


def request_seconds(seconds: float, loop: bool) -> float:
    """How much to generate: a loop needs a tail to blend, and margins to cut off."""
    return seconds + loop_fade(seconds) + 1.0 if loop else seconds


def _loudest_db(audio: np.ndarray) -> float:
    power = np.mean(np.asarray(audio, dtype=np.float64) ** 2, axis=1)
    window = min(len(power), SAMPLE_RATE // 10)
    total = np.concatenate(([0.0], np.cumsum(power)))
    return float(10 * np.log10(max(1e-12, np.max(total[window:] - total[:-window]) / window)))


def finish_sound(path: Path, *, seconds: float, loop: bool) -> tuple[np.ndarray, dict[str, Any]]:
    audio = load_48k(path)
    level = np.abs(audio).max(axis=1) if len(audio) else np.zeros(1)
    peak = float(level.max())
    if peak < SILENT_PEAK:
        raise SilentSound("the sound is silent")
    info: dict[str, Any] = {"trimmedStartMs": 0.0}
    if loop:
        margin = SAMPLE_RATE // 2
        target = round(seconds * SAMPLE_RATE)
        body = audio[margin:] if len(audio) > target + margin else audio
        audio = crossfade_loop(body, target, round(loop_fade(seconds) * SAMPLE_RATE))
    else:
        start = max(0, int(np.argmax(level > peak * 0.02)) - round(0.003 * SAMPLE_RATE))
        end = len(level) - int(np.argmax(level[::-1] > peak * 0.003)) + round(0.02 * SAMPLE_RATE)
        audio = audio[start : min(end, start + round(seconds * SAMPLE_RATE))].copy()
        info["trimmedStartMs"] = round(start / SAMPLE_RATE * 1000, 1)
        fade_in = min(len(audio), round(0.002 * SAMPLE_RATE))
        fade_out = min(len(audio), round(0.03 * SAMPLE_RATE))
        audio[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)[:, None]
        audio[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)[:, None]

    wanted = 10 ** (((LOOP_DB if loop else ONE_SHOT_DB) - _loudest_db(audio)) / 20)
    audio = audio * np.float32(min(wanted, MAX_GAIN, PEAK_CEILING / max(1e-9, float(np.abs(audio).max()))))
    info.update(
        durationSeconds=round(len(audio) / SAMPLE_RATE, 3),
        peakDb=round(20 * float(np.log10(max(1e-6, np.abs(audio).max()))), 1),
        loudnessDb=round(_loudest_db(audio), 1),
        loopSeam=loop_seam_metrics(audio, SAMPLE_RATE) if loop else None,
    )
    return audio, info
