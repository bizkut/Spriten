"""Music post-processing: bar-boundary loop trim + seam crossfade, metrics, format export."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SAMPLE_RATE = 48000
BEATS_PER_BAR = 4


def bar_duration_s(bpm: float) -> float:
    return BEATS_PER_BAR * 60.0 / float(bpm)


def loop_requirements(bpm: float, bars: int, sr: int = SAMPLE_RATE) -> dict[str, int]:
    """Return target sample count, crossfade length and required generated samples."""
    bar = bar_duration_s(bpm)
    target = int(round(bars * bar * sr))
    fade = min(int(round(0.5 * bar * sr)), max(1, target // 4))
    # Guard tiny loops.
    if target < 8:
        target = max(8, target)
    fade = max(1, min(fade, target // 4))
    return {"targetSamples": target, "fadeSamples": fade, "requiredSamples": target + fade, "samplesPerBar": int(round(bar * sr))}


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    if data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def make_loop(audio: np.ndarray, sr: int, bpm: float, bars: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Create an exact N-bar loop with an equal-power crossfade at the wrap seam.

    The extra tail generated beyond the loop point is faded *out* over the beginning
    while the original beginning is faded *in*, so the wrap adjacency equals the
    natural adjacency (sample N-1 -> sample N) of the source audio.
    """
    req = loop_requirements(bpm, bars, sr)
    target, fade = req["targetSamples"], req["fadeSamples"]
    needed = target + fade
    if len(audio) == 0:
        raise ValueError("empty audio for loop")
    if len(audio) < needed:
        # Repeat the material to reach the required length.
        reps = int(math.ceil(needed / len(audio)))
        audio = np.tile(audio, (reps, 1))
    a = audio[:needed].astype(np.float32, copy=True)
    out = a[:target].copy()
    if fade > 1:
        u = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        fade_in = np.sin(u * (math.pi / 2.0))[:, None]
        fade_out = np.cos(u * (math.pi / 2.0))[:, None]
        out[:fade] = a[:fade] * fade_in + a[target : target + fade] * fade_out
    # 2 ms declick micro-fade at both sides of the wrap: guarantees the seam
    # sample step is ~0 while keeping the crossfade musical continuity.
    declick = min(fade, max(1, int(round(0.002 * sr))))
    if declick > 1:
        ramp = np.linspace(0.0, 1.0, declick, endpoint=True, dtype=np.float32)[:, None]
        out[:declick] *= ramp
        out[-declick:] *= ramp[::-1]
    out = np.clip(out, -1.0, 1.0)
    seam = loop_seam_metrics(out, sr)
    seam.update(
        {
            "bpm": float(bpm),
            "bars": int(bars),
            "barDurationSeconds": round(bar_duration_s(bpm), 6),
            "targetSamples": target,
            "fadeSamples": fade,
            "fadeSeconds": round(fade / sr, 6),
            "declickSamples": declick,
            "declickSeconds": round(declick / sr, 6),
            "sampleRate": sr,
            "method": "extra-tail-equal-power-crossfade+declick",
        }
    )
    return out, seam


def loop_seam_metrics(loop_audio: np.ndarray, sr: int) -> dict[str, Any]:
    """Click/continuity metrics at the loop wrap seam (sample N-1 -> sample 0)."""
    x = np.asarray(loop_audio, dtype=np.float64)
    if len(x) < 4:
        return {"ok": False}
    adj = np.abs(np.diff(x, axis=0)).mean()
    seam = float(np.abs(x[0] - x[-1]).mean())
    # Typical first/second difference scale near the seam vs global.
    w = min(2048, max(2, len(x) // 8))
    head = x[:w]
    tail = x[-w:]
    head_rms = float(np.sqrt(np.mean(head**2)))
    tail_rms = float(np.sqrt(np.mean(tail**2)))
    local_head = np.abs(np.diff(head, axis=0)).mean(axis=1)
    local_tail = np.abs(np.diff(tail, axis=0)).mean(axis=1)
    local_adj = float(np.mean(np.concatenate([local_head, local_tail]))) if local_head.size else 0.0
    local_max = float(max(local_head.max() if local_head.size else 0.0, local_tail.max() if local_tail.size else 0.0))
    # A click is a seam step far above the natural local step scale around the seam
    # (musical transients at the downbeat raise local_adj/local_max; a broken seam does not).
    threshold = max(1e-4, 3.0 * max(adj, local_adj), 0.9 * local_max)
    ratio = seam / max(adj, 1e-9)
    # Second-difference spike at the wrap point compared to max interior second-diff.
    second = np.abs(x[2:] - 2 * x[1:-1] + x[:-2]).mean(axis=1) if len(x) > 3 else np.array([0.0])
    wrap_second = float(abs((x[0] - x[-1]) - (x[-1] - x[-2])).mean())
    interior_max_second = float(np.percentile(second, 99.9)) if second.size else 0.0
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    return {
        "seamDiff": round(seam, 7),
        "adjacentDiff": round(float(adj), 7),
        "localAdjacentDiff": round(float(local_adj), 7),
        "localMaxAdjacentStep": round(float(local_max), 7),
        "ratio": round(float(ratio), 4),
        "clickThreshold": round(float(threshold), 7),
        "wrapSecondDiff": round(wrap_second, 7),
        "interiorP999SecondDiff": round(interior_max_second, 7),
        "headRms": round(head_rms, 6),
        "tailRms": round(tail_rms, 6),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "ok": bool(seam <= threshold),
        "thresholdRule": "seamDiff <= max(1e-4, 3 * max(globalMeanAdjacentDiff, localMeanAdjacentDiff), 0.9 * localMaxAdjacentStep)",
    }


def trim_or_pad(audio: np.ndarray, sr: int, duration_s: float) -> np.ndarray:
    n = int(round(duration_s * sr))
    if len(audio) >= n:
        return audio[:n].copy()
    if len(audio) == 0:
        return np.zeros((n, 2), dtype=np.float32)
    reps = int(math.ceil(n / len(audio)))
    tiled = np.tile(audio, (reps, 1))
    return tiled[:n].astype(np.float32, copy=True)


def write_formats(audio: np.ndarray, sr: int, out_dir: Path, base_name: str = "music") -> dict[str, Path]:
    """Write WAV (24-bit PCM), FLAC and OGG Vorbis; 48 kHz stereo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{base_name}.wav"
    flac_path = out_dir / f"{base_name}.flac"
    ogg_path = out_dir / f"{base_name}.ogg"
    audio32 = np.asarray(audio, dtype=np.float32)
    sf.write(str(wav_path), audio32, sr, subtype="PCM_24")
    sf.write(str(flac_path), audio32, sr, format="FLAC", subtype="PCM_24")
    sf.write(str(ogg_path), audio32, sr, format="OGG", subtype="VORBIS")
    return {"wav": wav_path, "flac": flac_path, "ogg": ogg_path}


def audio_stats(audio: np.ndarray, sr: int) -> dict[str, Any]:
    x = np.asarray(audio, dtype=np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    return {
        "samples": int(len(x)),
        "durationSeconds": round(len(x) / sr, 6),
        "sampleRate": sr,
        "channels": int(x.shape[1]) if x.ndim == 2 else 1,
        "peak": round(peak, 6),
        "rms": round(rms, 6),
    }
