"""Deterministic procedural music engine (no local LLM).

Per the user directive "skip local LLM", Phase 3 music uses a lightweight
software synthesizer instead of ACE-Step 1.5 MLX. The engine is deterministic
(prompt + seed) and renders 48 kHz stereo WAV at the requested duration.
The ACE-Step runner can be reinstated behind the same ``MusicEngine`` interface
when a compatible MLX checkpoint loader is available.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf

SAMPLE_RATE = 48000

NOTE_OFFSETS = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
MAJOR_PROG = [0, 4, 5, 3]  # I V vi IV (scale degrees)
MINOR_PROG = [0, 5, 2, 6]  # i VI III VII


@dataclass
class MusicRequest:
    prompt: str
    out_path: Path
    duration_s: float
    bpm: float = 100.0
    key: str | None = None
    loop: bool = False
    bars: int | None = None
    seed: int = 0
    project_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RawMusic:
    path: Path
    engine: str
    model: str | None
    sample_rate: int
    channels: int
    duration_s: float
    meta: dict[str, Any] = field(default_factory=dict)


class MusicEngine(Protocol):
    name: str

    def generate(self, req: MusicRequest) -> RawMusic: ...


def _midi_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _parse_key(key: str | None) -> tuple[int, str]:
    if not key:
        return 0, "major"
    k = key.strip()
    minor = False
    lower = k.lower()
    if "minor" in lower or lower.endswith("m") and not lower.endswith("maj"):
        minor = True
    token = k.split()[0].strip()
    if token.lower().endswith("minor"):
        token = token[:-5]
    elif token.lower().endswith("m") and len(token) > 1:
        token = token[:-1]
    token = token.strip().capitalize()
    root = NOTE_OFFSETS.get(token, NOTE_OFFSETS.get(token[:1] + ("#" if "#" in token else ""), None))
    if root is None:
        root = NOTE_OFFSETS.get(token[0].upper(), 0)
    return int(root), ("minor" if minor else "major")


def _style_from_prompt(prompt: str) -> dict[str, Any]:
    p = prompt.lower()
    if any(w in p for w in ("battle", "combat", "boss", "epic", "war")):
        return {"name": "battle", "drive": 1.0, "pad": 0.35, "arp": 0.55, "lead": 0.85, "kick": 1.0, "snare": 0.9, "hat": 0.6}
    if any(w in p for w in ("village", "medieval", "fantasy", "tavern", "forest", "acoustic", "folk")):
        return {"name": "fantasy", "drive": 0.55, "pad": 0.4, "arp": 0.65, "lead": 0.7, "kick": 0.45, "snare": 0.35, "hat": 0.3}
    if any(w in p for w in ("ambient", "calm", "relax", "sleep", "underwater", "mystic", "mystery", "cave")):
        return {"name": "ambient", "drive": 0.3, "pad": 0.75, "arp": 0.35, "lead": 0.35, "kick": 0.15, "snare": 0.0, "hat": 0.15}
    if any(w in p for w in ("dance", "electronic", "synth", "club", "edm", "techno", "arcade")):
        return {"name": "electronic", "drive": 0.9, "pad": 0.45, "arp": 0.85, "lead": 0.75, "kick": 1.0, "snare": 0.8, "hat": 0.85}
    return {"name": "chill", "drive": 0.6, "pad": 0.55, "arp": 0.6, "lead": 0.6, "kick": 0.55, "snare": 0.45, "hat": 0.45}


def _tri(freq: float, t: np.ndarray) -> np.ndarray:
    phase = (t * freq) % 1.0
    return 4.0 * np.abs(phase - 0.5) - 1.0


def _add(buf: np.ndarray, start: int, mono: np.ndarray, pan: float, gain: float) -> None:
    n = len(mono)
    if start >= len(buf) or start + n <= 0:
        return
    s0 = max(0, start)
    s1 = min(len(buf), start + n)
    seg = mono[s0 - start : s1 - start] * gain
    # Equal-power pan: pan -1..1
    ang = (pan + 1.0) * math.pi / 4.0
    buf[s0:s1, 0] += seg * math.cos(ang)
    buf[s0:s1, 1] += seg * math.sin(ang)


def _pad_note(freq: float, dur_s: float, sr: int) -> np.ndarray:
    n = max(1, int(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur_s - t) / 0.15)
    env = np.clip(env, 0.0, 1.0)
    wave = (
        0.55 * _tri(freq, t)
        + 0.22 * np.sin(2 * math.pi * freq * 1.003 * t)
        + 0.12 * np.sin(2 * math.pi * freq * 2.0 * t)
        + 0.06 * np.sin(2 * math.pi * freq * 3.0 * t)
    )
    return (wave * env).astype(np.float32)


def _pluck_note(freq: float, dur_s: float, sr: int) -> np.ndarray:
    n = max(1, int(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    env = np.exp(-t * 7.5) * np.minimum(1.0, t / 0.004)
    wave = 0.6 * _tri(freq, t) + 0.4 * np.sin(2 * math.pi * freq * t) + 0.15 * np.sin(2 * math.pi * freq * 2.0 * t)
    return (wave * env).astype(np.float32)


def _lead_note(freq: float, dur_s: float, sr: int, vib: float = 0.004) -> np.ndarray:
    n = max(1, int(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    fm = freq * (1.0 + vib * np.sin(2 * math.pi * 5.2 * t) * np.minimum(1.0, t / 0.18))
    phase = 2 * math.pi * np.cumsum(fm) / sr
    env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (dur_s - t) / 0.06)
    wave = 0.7 * np.sin(phase) + 0.22 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)
    return (wave * np.clip(env, 0, 1)).astype(np.float32)


def _bass_note(freq: float, dur_s: float, sr: int) -> np.ndarray:
    n = max(1, int(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    env = np.minimum(1.0, t / 0.008) * np.minimum(1.0, (dur_s - t) / 0.04)
    wave = 0.75 * np.sin(2 * math.pi * freq * t) + 0.25 * _tri(freq, t)
    return (wave * np.clip(env, 0, 1)).astype(np.float32)


def _kick(sr: int) -> np.ndarray:
    n = int(0.16 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    freq = 120.0 * np.exp(-t * 22.0) + 42.0
    phase = 2 * math.pi * np.cumsum(freq) / sr
    env = np.exp(-t * 16.0)
    return (np.sin(phase) * env).astype(np.float32)


def _snare(sr: int, seed: int) -> np.ndarray:
    n = int(0.14 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    # cheap highpass via first difference
    noise = np.diff(noise, prepend=0.0)
    env = np.exp(-t * 24.0)
    return ((noise * 0.45 + np.sin(2 * math.pi * 185 * t) * 0.5) * env).astype(np.float32)


def _hat(sr: int, seed: int, open_hat: bool = False) -> np.ndarray:
    n = int((0.12 if open_hat else 0.045) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(seed)
    noise = np.diff(rng.standard_normal(n).astype(np.float32), prepend=0.0)
    env = np.exp(-t * (24.0 if open_hat else 70.0))
    return (noise * env).astype(np.float32)


def _add_delay(buf: np.ndarray, sr: int, delay_s: float, feedback: float = 0.25, wet: float = 0.18) -> None:
    """Simple stereo ping-pong echo mixed into buf."""
    d = max(1, int(delay_s * sr))
    if d >= len(buf) - 1:
        return
    out = buf.copy()
    n = len(buf) - d
    out[d:, 0] += buf[:n, 1] * wet * feedback
    out[d:, 1] += buf[:n, 0] * wet * feedback
    d2 = d + d // 2
    if d2 < len(buf):
        n2 = len(buf) - d2
        out[d2:, 0] += buf[:n2, 0] * wet * feedback * 0.45
        out[d2:, 1] += buf[:n2, 1] * wet * feedback * 0.45
    buf[:] = out


def synthesize(
    *,
    prompt: str,
    duration_s: float,
    bpm: float,
    key: str | None,
    seed: int,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Return float32 stereo samples [n, 2] at 48 kHz for the requested duration."""
    duration_s = max(0.5, float(duration_s))
    n_total = int(round(duration_s * sr))
    buf = np.zeros((n_total, 2), dtype=np.float32)
    seed_int = int(hashlib.sha256(f"{prompt}|{key}|{seed}".encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF
    rng = random.Random(seed_int)
    style = _style_from_prompt(prompt)
    root, mode = _parse_key(key)
    scale = MINOR if mode == "minor" else MAJOR
    prog = MINOR_PROG if mode == "minor" else MAJOR_PROG
    if style["name"] in ("battle", "electronic") and mode == "minor":
        prog = [0, 5, 3, 6]
    beat_s = 60.0 / max(20.0, float(bpm))
    bar_s = beat_s * 4.0
    n_bars = max(1, int(math.ceil(duration_s / bar_s)))
    base_midi = 48 + root  # C3-ish root

    def degree_midi(deg: int, octave: int = 0) -> int:
        return base_midi + scale[deg % 7] + 12 * (deg // 7 + octave)

    kick = _kick(sr)
    snare = _snare(sr, seed_int + 1)
    hat_closed = _hat(sr, seed_int + 2, False)
    hat_open = _hat(sr, seed_int + 3, True)
    melody_pattern = [rng.choice([0, 2, 4, 5, 7, 9, 11]) for _ in range(8)]

    for bar in range(n_bars):
        bar_start = bar * bar_s
        if bar_start >= duration_s:
            break
        chord_deg = prog[bar % len(prog)]
        # Pad chord (3 notes) spanning the bar.
        for j, add in enumerate((0, 2, 4)):
            midi = degree_midi(chord_deg + add, 0)
            start = int(bar_start * sr)
            _add(buf, start, _pad_note(_midi_freq(midi), bar_s + 0.1, sr), pan=(-0.45 if j == 0 else 0.45 if j == 2 else 0.0), gain=0.085 * style["pad"])
            _add(buf, start, _pad_note(_midi_freq(midi + 12), bar_s + 0.1, sr), pan=(0.3 if j == 0 else -0.3), gain=0.035 * style["pad"])
        # Bass: beats 1 and 3 (or every beat for driving styles).
        bass_midi = degree_midi(chord_deg, -1)
        bass_steps = [0, 2] if style["drive"] < 0.8 else [0, 1, 2, 3]
        for b in bass_steps:
            start = int((bar_start + b * beat_s) * sr)
            _add(buf, start, _bass_note(_midi_freq(bass_midi), beat_s * 0.92, sr), pan=0.0, gain=0.24)
            if style["drive"] >= 0.8:
                _add(buf, start + int(beat_s * 0.5 * sr), _bass_note(_midi_freq(bass_midi), beat_s * 0.4, sr), pan=0.0, gain=0.12)
        # Arpeggio: 8th notes cycling chord tones.
        arp_notes = [chord_deg, chord_deg + 2, chord_deg + 4, chord_deg + 2, chord_deg + 7, chord_deg + 4, chord_deg + 2, chord_deg + 4]
        for i in range(8):
            t = bar_start + i * (beat_s / 2.0)
            if t >= duration_s:
                break
            midi = degree_midi(arp_notes[i], 1)
            _add(
                buf,
                int(t * sr),
                _pluck_note(_midi_freq(midi), beat_s * 0.55, sr),
                pan=(-0.55 if i % 2 == 0 else 0.55),
                gain=0.11 * style["arp"],
            )
        # Lead melody (mostly on even bars to leave room).
        if bar % 2 == 0 or style["name"] == "battle":
            pos = 0.0
            idx = 0
            while pos < 4.0 - 1e-6:
                dur_beats = rng.choice([0.5, 0.5, 1.0, 1.0, 1.5])
                if pos + dur_beats > 4.0:
                    dur_beats = 4.0 - pos
                t = bar_start + pos * beat_s
                if t < duration_s:
                    semi = melody_pattern[idx % len(melody_pattern)]
                    midi = base_midi + 12 + semi
                    _add(
                        buf,
                        int(t * sr),
                        _lead_note(_midi_freq(midi), dur_beats * beat_s * 0.95, sr),
                        pan=0.15 if idx % 2 else -0.15,
                        gain=0.105 * style["lead"],
                    )
                pos += dur_beats
                idx += 1
        # Drums.
        for b in range(4):
            beat_start = int((bar_start + b * beat_s) * sr)
            if b in (0, 2) and style["kick"] > 0:
                _add(buf, beat_start, kick, 0.0, 0.36 * style["kick"])
            elif b in (1, 3) and style["snare"] > 0:
                _add(buf, beat_start, snare, 0.05, 0.26 * style["snare"])
            if style["hat"] > 0:
                for sub in (0.0, 0.5):
                    _add(
                        buf,
                        int((bar_start + (b + sub) * beat_s) * sr),
                        hat_open if (sub == 0.5 and b == 3) else hat_closed,
                        pan=0.35,
                        gain=0.085 * style["hat"] * (1.0 if sub == 0.0 else 0.65),
                    )
    # Subtle dotted-eighth echo for depth.
    _add_delay(buf, sr, delay_s=beat_s * 0.75, feedback=0.22, wet=0.10)
    # Gentle stereo widening via short delay on one channel.
    d = int(0.012 * sr)
    if d < len(buf):
        buf[d:, 1] += buf[:-d, 0] * 0.08
        buf[d:, 0] += buf[:-d, 1] * 0.08
    # Soft clip + peak normalize.
    buf = np.tanh(buf * 1.4).astype(np.float32)
    peak = float(np.max(np.abs(buf))) if buf.size else 0.0
    if peak > 0:
        buf *= 0.86 / peak
    return buf.astype(np.float32)


class ProceduralMusicEngine:
    """Local software synthesizer (no model, no credits, deterministic)."""

    name = "procedural-synth"

    def generate(self, req: MusicRequest) -> RawMusic:
        audio = synthesize(
            prompt=req.prompt,
            duration_s=req.duration_s,
            bpm=req.bpm,
            key=req.key,
            seed=req.seed,
        )
        req.out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(req.out_path), audio, SAMPLE_RATE, subtype="FLOAT")
        return RawMusic(
            path=req.out_path,
            engine=self.name,
            model=None,
            sample_rate=SAMPLE_RATE,
            channels=2,
            duration_s=float(len(audio)) / SAMPLE_RATE,
            meta={
                "engine": self.name,
                "model": None,
                "notes": "procedural synthesizer; ACE-Step 1.5 local LLM skipped per user directive",
                "aceStepAvailable": False,
                "seed": req.seed,
                "bpm": req.bpm,
                "key": req.key,
            },
        )


def default_music_engine() -> ProceduralMusicEngine:
    return ProceduralMusicEngine()
