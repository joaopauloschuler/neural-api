#!/usr/bin/env python3
"""Reference data for the Pascal Synth (tasklist Synth, S1) from the original
Python synthesizer of schu-video-generator (MIT, same authors).

Writes to tests/fixtures/synth/ (--out; each file records the source commit; the
README there says what each holds and which comparison the Pascal side makes):
  dsp.json          filters, tone, fades, band sweep, K-weighting, loudness,
                    finishing steps and the WAV sample rule, on inputs given as
                    formulas (no stored input), outputs stored: within a tolerance.
  parsed/<group>/<name>.json  for every converted score in scores/: the parsed
                    structure and the note events: equal.
  instruments-table.json  the 44 instruments' settings (default, range,
                    choices) and the effects' fields: equal.
  sounds.json       the 41 built-in sound effects (3 settings each) and
  instruments.json  the 44 instruments (one note or hit each): measures (length,
                    peak, RMS, loudness, band shares, centroid, energy per
                    quarter); for one that uses numpy's random generator the
                    range over 9 seeds, checked here against 4 further seeds
                    (orchestral ones: 24 seeds and an allowance per measure,
                    checked against 12 further seeds).
Run tools/synth_score_to_json.py --all first (it writes scores/). Then:
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_fixture.py )
--source: the schu-video-generator checkout (default: ../schu-video-generator).
Needs numpy and PyYAML (the original's own needs).
"""
import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys
import zlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO), "schu-video-generator")
OUT = os.path.join(REPO, "tests", "fixtures", "synth")
PINNED_COMMIT = "d809763"
RATE = 48000
#: Band edges (Hz) of the band shares: octaves from 63 Hz, open at both ends.
BAND_EDGES = (63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0)
#: Seeds the ranges of a random sound come from (besides the original's), and the further
#: seeds the tool checks against the widened ranges.
RANGE_SEEDS, CHECK_SEEDS = 8, 4
#: The same for the orchestral instruments (seeded, or percussion): a section of players spreads its
#: measures wider, so their range comes from more seeds and carries its own allowance per measure.
ORCHESTRAL_RANGE_SEEDS, ORCHESTRAL_CHECK_SEEDS = 23, 12
#: An orchestral allowance: max(RANGE_WIDENING x width, SPREAD_SDS x the seeds' standard deviation) + the margin.
SPREAD_SDS = 3.0
#: How far the Pascal side may stand outside a random sound's observed range.
RANGE_WIDENING = 0.5
MARGINS = {"peak_db": 1.5, "rms_db": 1.0, "lufs": 0.5, "band_share": 0.03, "centroid_ratio": 0.1, "energy_quarter": 0.05}
#: The comparison of a sound that draws no random numbers (sounds are float32 out of sfx._finish).
EXACT_RULE = {"samples": "equal", "peak, rms, centroid_hz": "relative 1e-5", "loudest_400ms_lufs": "absolute 1e-4",
              "band_shares, energy_quarters": "absolute 1e-6"}


def short(x):
    """A float with 12 significant digits (the JSON stays small; tolerances are far wider)."""
    return float(f"{float(x):.12g}")


def floats(a):
    return [short(v) for v in np.asarray(a, dtype=np.float64).ravel()]


def maybe_inf(x):
    """-inf (silence) as null in JSON."""
    return None if math.isinf(x) else short(x)


def make_signal(spec):
    """The input described by ``spec`` (README: input formulas): (n,) or (n, channels) float64."""
    n, channels = spec["n"], spec.get("channels", 1)
    x = np.zeros((n, channels))
    if spec["kind"] == "impulse":
        x[spec["at"], :] = spec["amp"]
    else:
        i = np.arange(n, dtype=np.float64)
        for p in spec["parts"]:
            lo, hi = p.get("from", 0), p.get("to", n)
            x[lo:hi, p.get("ch", 0)] += p["amp"] * np.sin(2 * np.pi * p["hz"] * i[lo:hi] / RATE + p.get("phase", 0.0))
    return x[:, 0] if channels == 1 else x


def sines(n, parts, channels=1):
    return {"kind": "sines", "n": n, "channels": channels, "parts": parts}


def ramp(n, first, last):
    """numpy.linspace(first, last, n) as written in the fixture."""
    return {"kind": "linspace", "n": n, "from": first, "to": last}


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


# ----- dsp.json ---------------------------------------------------------------------------------


def dsp_cases(sfx, music, loudness):
    out = {}
    grid = [0.0, 10.0, 20.0, 25.0, 31.5, 40.0, 63.0, 100.0, 120.0, 250.0, 500.0, 997.0, 1000.0, 1500.0, 2000.0, 4000.0,
            4500.0, 8000.0, 12000.0, 16000.0, 20000.0, 23999.0, 24000.0]
    f = np.array(grid)
    responses = []
    for kind, cutoff, order in (("lowpass", 1000.0, 2), ("lowpass", 4500.0, 3), ("lowpass", 9000.0, 4),
                                ("highpass", 25.0, 2), ("highpass", 120.0, 2), ("highpass", 40.0, 4)):
        fn = sfx._lowpass if kind == "lowpass" else sfx._highpass
        responses.append({"kind": kind, "cutoff": cutoff, "order": order, "gain": floats(fn(f, cutoff, order))})
    for center, width in ((1000.0, 0.5), (2600.0, 0.7), (380.0, 1.2)):
        responses.append({"kind": "band", "center": center, "width": width, "gain": floats(sfx._band(f, center, width))})
    responses.append({"kind": "k_weighting", "gain": floats(sfx._k_weighting(f))})
    out["responses"] = {"freqs": grid, "cases": responses,
                        "compare": "relative 1e-9 (band: absolute 1e-12 where the gain is below 1e-3)"}

    # sfx._filtered: zero-padded to a power of two (no wrap)
    filtered = []
    for name, signal, gain_spec in (
        ("impulse_lowpass", {"kind": "impulse", "n": 1000, "at": 100, "amp": 1.0}, {"kind": "lowpass", "cutoff": 2000.0, "order": 2}),
        ("sines_highpass", sines(1001, [{"hz": 50.0, "amp": 0.8}, {"hz": 700.0, "amp": 0.3, "phase": 0.5}]), {"kind": "highpass", "cutoff": 300.0, "order": 2}),
        ("sines_band", sines(777, [{"hz": 300.0, "amp": 0.5}, {"hz": 1500.0, "amp": 0.5}, {"hz": 6000.0, "amp": 0.5, "phase": 1.0}]), {"kind": "band", "center": 1500.0, "width": 0.4}),
        ("impulse_k_weighting", {"kind": "impulse", "n": 512, "at": 256, "amp": 1.0}, {"kind": "k_weighting"}),
    ):
        x = make_signal(signal)
        g = gain_spec
        if g["kind"] == "lowpass":
            y = sfx._filtered(x, lambda fr: sfx._lowpass(fr, g["cutoff"], g["order"]))
        elif g["kind"] == "highpass":
            y = sfx._filtered(x, lambda fr: sfx._highpass(fr, g["cutoff"], g["order"]))
        elif g["kind"] == "band":
            y = sfx._filtered(x, lambda fr: sfx._band(fr, g["center"], g["width"]))
        else:
            y = sfx._filtered(x, sfx._k_weighting)
        filtered.append({"name": name, "input": signal, "filter": g, "output": floats(y)})
    out["filtered_pow2"] = {"routine": "vidgen.sfx._filtered", "cases": filtered, "compare": "absolute 1e-9 of the input's peak"}

    # music._tone_filter: circular over the buffer, any length (stereo)
    circular = []
    for name, n, low, high in (("odd_999", 999, 4500.0, 32.0), ("prime_1009", 1009, 1000.0, 200.0)):
        signal = sines(n, [{"ch": 0, "hz": 20.0, "amp": 0.5}, {"ch": 0, "hz": 3000.0, "amp": 0.5, "phase": 0.3},
                           {"ch": 1, "hz": 440.0, "amp": 0.7}, {"ch": 1, "hz": 9000.0, "amp": 0.2}], channels=2)
        y = music._tone_filter(make_signal(signal), low, high)
        circular.append({"name": name, "input": signal, "lowpass": low, "highpass": high, "output": [floats(y[:, 0]), floats(y[:, 1])]})
    out["tone_filter_circular"] = {"routine": "vidgen.music._tone_filter (highpass order 2 times lowpass order 2, circular)",
                                   "cases": circular, "compare": "absolute 1e-9"}

    # sfx._tone: phase from a frequency (constant or per sample)
    tones = []
    for name, freq in (("constant_440", 440.0), ("ramp_200_800", ramp(500, 200.0, 800.0))):
        hz = freq if isinstance(freq, float) else np.linspace(freq["from"], freq["to"], freq["n"])
        tones.append({"name": name, "n": 500, "hz": freq, "phase": floats(sfx._tone(hz, 500))})
    out["tone"] = {"routine": "vidgen.sfx._tone (radians: 2 pi cumsum(hz) / 48000)", "cases": tones, "compare": "absolute 1e-9"}

    fades = []
    for n, fade_in, fade_out in ((1200, 0.002, 0.01), (100, 0.01, 0.01), (3, 0.002, 0.01), (960, 0.0, 0.004)):
        fades.append({"n": n, "fade_in": fade_in, "fade_out": fade_out, "envelope": floats(sfx._fades(n, fade_in, fade_out))})
    out["fades"] = {"routine": "vidgen.sfx._fades", "cases": fades, "compare": "absolute 1e-12"}

    # sfx._sweep: band-pass with a moving centre (STFT); centres geometric from lo to hi over u
    sweeps = []
    for name, n, lo, hi, width in (("rising", 2400, 400.0, 4000.0, 0.5), ("falling_short", 700, 2700.0, 380.0, 0.35)):
        signal = sines(n, [{"hz": h, "amp": 0.2, "phase": 0.1 * k} for k, h in enumerate((250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0))])
        y = sfx._sweep(make_signal(signal), lambda u: lo * (hi / lo) ** u, width)
        sweeps.append({"name": name, "input": signal, "centers": {"from": lo, "to": hi, "rule": "from * (to / from) ** u"}, "width": width, "output": floats(y)})
    out["band_sweep"] = {"routine": "vidgen.sfx._sweep", "cases": sweeps, "compare": "absolute 1e-9"}

    # loudness: sfx.loudness (loudest 400 ms) and loudness.integrated_loudness (BS.1770 gated)
    momentary = []
    for name, signal in (
        ("mono_1s", sines(48000, [{"hz": 1000.0, "amp": 0.1}])),
        ("mono_click_2400", sines(2400, [{"hz": 3000.0, "amp": 0.5, "from": 0, "to": 480}])),
        ("stereo_0_6s", sines(28800, [{"ch": 0, "hz": 100.0, "amp": 0.3}, {"ch": 1, "hz": 5000.0, "amp": 0.05}, {"ch": 1, "hz": 60.0, "amp": 0.4, "from": 9600, "to": 19200}], channels=2)),
        ("silence", sines(4800, [])),
    ):
        momentary.append({"name": name, "input": signal, "lufs": maybe_inf(sfx.loudness(make_signal(signal)))})
    out["loudness_momentary"] = {"routine": "vidgen.sfx.loudness", "cases": momentary, "compare": "absolute 1e-6 LU; null is -inf"}
    integrated = []
    for name, signal in (
        ("stereo_3s_gated", sines(144000, [{"ch": 0, "hz": 997.0, "amp": 0.3, "to": 72000}, {"ch": 1, "hz": 440.0, "amp": 0.3, "to": 72000},
                                           {"ch": 0, "hz": 997.0, "amp": 0.003, "from": 72000}, {"ch": 1, "hz": 80.0, "amp": 0.01, "from": 72000}], channels=2)),
        ("mono_2s_minus20", sines(96000, [{"hz": 1000.0, "amp": 0.1}])),
        ("stereo_12s_blocks", sines(576000, [{"ch": 0, "hz": 220.0, "amp": 0.2}, {"ch": 1, "hz": 3500.0, "amp": 0.1}, {"ch": 0, "hz": 60.0, "amp": 0.5, "from": 470000, "to": 500000}], channels=2)),
        ("mono_0_3s_short", sines(14400, [{"hz": 1000.0, "amp": 0.5}])),
    ):
        integrated.append({"name": name, "input": signal, "lufs": maybe_inf(loudness.integrated_loudness(make_signal(signal)))})
    out["loudness_integrated"] = {"routine": "vidgen.loudness.integrated_loudness", "cases": integrated, "compare": "absolute 1e-6 LU; null is -inf"}

    # finishing steps
    finishes = []
    for name, signal, intensity, fade_out in (
        ("plain_0_05s", sines(2400, [{"hz": 30.0, "amp": 0.2}, {"hz": 800.0, "amp": 0.3}, {"hz": 2500.0, "amp": 0.1, "phase": 0.7}]), 0.5, 0.01),
        ("peak_limited_0_02s", sines(960, [{"hz": 1200.0, "amp": 1.0, "from": 0, "to": 200}, {"hz": 60.0, "amp": 0.01}]), 1.0, 0.0125),
    ):
        y = sfx._finish(make_signal(signal), intensity, fade_out=fade_out)
        finishes.append({"name": name, "input": signal, "intensity": intensity, "fade_in": 0.002, "fade_out": fade_out, "output": floats(y),
                         "lufs": short(sfx.loudness(y)), "peak_db": short(sfx.peak_db(y))})
    out["finish_sound"] = {"routine": "vidgen.sfx._finish (output float32)", "cases": finishes,
                           "compare": "absolute 2e-7 of the output's peak (float32 output)"}
    music_finish = []
    signal = sines(96000, [{"ch": 0, "hz": 110.0, "amp": 0.4}, {"ch": 1, "hz": 660.0, "amp": 0.2}, {"ch": 1, "hz": 2000.0, "amp": 0.05, "from": 30000}], channels=2)
    x = make_signal(signal)
    gain = music._level_gain(x)
    y = music._finish(x)
    music_finish.append({"name": "stereo_2s", "input": signal, "gain": short(gain), "lufs_after": short(loudness.integrated_loudness(y)),
                         "first_samples": [floats(y[:8, 0]), floats(y[:8, 1])]})
    out["finish_music"] = {"routine": "vidgen.music._finish (gain to -28 LUFS integrated, output float32 = input * gain)",
                           "cases": music_finish, "compare": "gain relative 1e-9; lufs_after absolute 1e-4"}

    halves = [h / 32767 for h in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5)]  # x * 32767 is exactly the half: rounds to even
    assert all(x * 32767 in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5) for x in halves)
    samples = np.array([[-1.2, 1.5], [-1.0, 1.0], [-0.5, 0.99999], [0.0, 1e-5], [0.25, -0.25], [-3e-5, 4.5e-5]] + [halves[k : k + 2] for k in (0, 2, 4)])
    raw = sfx.wav_bytes(samples)
    out["wav_samples"] = {"routine": "vidgen.sfx.wav_bytes: clip(round(x * 32767), -32768, 32767) as little-endian int16, interleaved; "
                                     "round is half to even (the last three rows: x * 32767 is exactly +-0.5, 1.5, 2.5)",
                          "input": samples.tolist(), "int16": np.frombuffer(raw[44:], dtype="<i2").tolist(), "header_bytes": len(raw) - samples.size * 2,
                          "compare": "equal"}
    return out


# ----- parsed scores -----------------------------------------------------------------------------


def plain(value):
    """A parsed score's value as JSON: dataclasses as objects (an instrument by its name),
    tuples as lists, floats shortened."""
    from vidgen.studio.instruments import Instrument
    from vidgen.studio.patterns import Step

    if isinstance(value, Instrument):
        return value.name
    if isinstance(value, Step):
        raise TypeError("steps are summarised by step_counts")
    if dataclasses.is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float):
        return short(value)
    return value


def part_json(part):
    """A track part: its fields but those at null or 0 (left out), the step patterns as
    their steps per bar."""
    out = {}
    for f in dataclasses.fields(part):
        value = getattr(part, f.name)
        if value is None or (f.name in ("transpose", "volume_db", "pan", "spread") and value == 0):
            continue
        if f.name == "steps":
            out["step_counts"] = None if value is None else [len(bar) for bar in value]
        elif f.name == "gate" and value is not None:
            out["gate"] = {"step_counts": [len(bar) for bar in value.steps], "duty": short(value.duty), "floor": short(value.floor)}
        else:
            out[f.name] = plain(value)
    return out


EVENT_COLUMNS = ["start", "length", "pitches", "dynamic", "dynamic_end", "gain", "stroke", "slur"]
EVENT_DEFAULTS = [None, None, [], 0.0, 0.0, 1.0, None, False]


def trimmed(row):
    """An event row without its trailing columns that hold their default."""
    while len(row) > 2 and row[-1] == EVENT_DEFAULTS[len(row) - 1] and type(row[-1]) is type(EVENT_DEFAULTS[len(row) - 1]):
        row.pop()
    return row


def parsed_score(score_file, events, data, commit, origin):
    score = score_file.parse_music_score(data, "score")
    structure = {
        "title": score.title, "description": score.description, "key": plain(score.key), "tempo": short(score.tempo),
        "time": list(score.time), "seed": score.seed, "loop": score.loop, "beat": score.beat, "bar": score.bar,
        "bars": score.bars, "samples": score.samples, "lowpass": short(score.lowpass), "highpass": short(score.highpass),
        "sections": [{"name": s.name, "first_bar": s.first_bar, "bars": s.bars, "key": plain(s.key),
                      "chords": [{"chord": plain(c.chord), "key": c.key.name, "start": c.start, "length": c.length,
                                  "notes": plain(c.notes), "bass_note": c.bass_note} for c in s.chords]} for s in score.sections],
        "tracks": [{"name": t.name, "instrument": t.instrument.name, "play_chords": t.play_chords,
                    "parts": {name: part_json(p) for name, p in t.parts.items()}} for t in score.tracks],
    }
    rows = {}
    for track, evs in events.score_events(score).items():
        rows[track] = [trimmed([round(e.time * RATE), round(e.duration * RATE), list(e.pitches), short(e.dynamic), short(e.dynamic_end),
                                short(e.gain), e.stroke, e.slur]) for e in evs]
    return {"source": commit, "origin": origin, "structure": structure, "event_columns": EVENT_COLUMNS, "events": rows,
            "compare": "structure and events equal (floats relative 1e-9)"}


# ----- measures of random signals ----------------------------------------------------------------


def measures(x):
    """Length, peak, RMS, band shares, centroid and energy per quarter of ``x`` ((n,) or
    (n, c)); defined in the README (measures of a signal)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    power = np.zeros(n // 2 + 1)
    for c in range(x.shape[1]):
        power += np.abs(np.fft.rfft(x[:, c])) ** 2
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    total = float(power.sum()) or 1.0
    edges = (0.0,) + BAND_EDGES + (RATE,)  # the last band takes the Nyquist bin
    shares = [float(power[(freqs >= lo) & (freqs < hi)].sum()) / total for lo, hi in zip(edges, edges[1:])]
    energy = np.sum(x ** 2, axis=1)
    bounds = [round(k * n / 4) for k in range(5)]
    whole = float(energy.sum()) or 1.0
    quarters = [float(energy[a:b].sum()) / whole for a, b in zip(bounds, bounds[1:])]
    return {"samples": n, "channels": x.shape[1], "peak": short(np.max(np.abs(x))), "rms": short(np.sqrt(np.mean(x ** 2))),
            "band_shares": [short(v) for v in shares], "centroid_hz": short(float((freqs * power).sum()) / total),
            "energy_quarters": [short(v) for v in quarters]}


def clear_caches():
    """Empties every lru_cache of the original, so a cached noise cannot hide a draw (also
    the ones inside closures: additive.remembered keeps each seeded instrument's notes)."""
    for name, module in list(sys.modules.items()):
        if name.startswith("vidgen"):
            for value in list(vars(module).values()):
                held = [value] + [cell.cell_contents for cell in (getattr(value, "__closure__", None) or ())]
                for item in held:
                    if callable(getattr(item, "cache_clear", None)):
                        item.cache_clear()


class SeedShift:
    """Within it, numpy.random.default_rng(seed) draws from (seed, shift) instead: every
    random number of the original changes, nothing else does (shift 0: the original's)."""

    def __init__(self, shift):
        self.shift = shift

    def __enter__(self):
        clear_caches()
        self._real = real = np.random.default_rng
        shift = self.shift
        np.random.default_rng = lambda seed=None, *a, **k: real([int(seed), shift] if shift and seed is not None else seed, *a, **k)
        return self

    def __exit__(self, *exc):
        np.random.default_rng = self._real
        clear_caches()


def sound_render(sfx, name, pitch, intensity):
    """sfx._builtin of the original (the same samples at shift 0), uncached."""
    sound = sfx.BUILTIN_SOUNDS[name]
    n = max(int(round(sound.duration * RATE)), 64)
    rng = np.random.default_rng(zlib.crc32(name.encode("utf-8")))
    raw = sound.generate(sfx.Synth(n, 2 ** (pitch / 12), intensity, rng))
    fade_out = 0.04 if name == "riser" else min(0.01, sound.duration / 4)
    return sfx._finish(raw, intensity, fade_out=fade_out)


def with_lufs(sfx, y):
    return {"loudest_400ms_lufs": maybe_inf(sfx.loudness(y)), **measures(y)} if sfx is not None else measures(y)


def observed_range(found):
    """Per measure, [min, max] over the renders' measures (lists: per element)."""
    out = {}
    for key, first in found[0].items():
        if key in ("samples", "channels"):
            continue
        if isinstance(first, list):
            out[key] = [[short(min(m[key][k] for m in found)), short(max(m[key][k] for m in found))] for k in range(len(first))]
        else:
            out[key] = [short(min(m[key] for m in found)), short(max(m[key] for m in found))]
    return out


def allowed(lo, hi, margin):
    """The observed range [lo, hi] widened by half its width and by ``margin`` on each side."""
    extra = margin + RANGE_WIDENING * (hi - lo)
    return lo - extra, hi + extra


def _db(v):
    return 20 * math.log10(max(v, 1e-30))


#: Per checked measure: its unit (peak and rms in dB, the centroid in octaves) and fixed margin.
MEASURE_RULES = {"peak": (_db, MARGINS["peak_db"]), "rms": (_db, MARGINS["rms_db"]),
                 "centroid_hz": (lambda v: math.log2(max(v, 1e-30)), math.log2(1 + MARGINS["centroid_ratio"])),
                 "loudest_400ms_lufs": (lambda v: v, MARGINS["lufs"]), "band_shares": (lambda v: v, MARGINS["band_share"]),
                 "energy_quarters": (lambda v: v, MARGINS["energy_quarter"])}


def allowances(found):
    """Per measure (lists: per element), in its unit: max(RANGE_WIDENING x the observed width,
    SPREAD_SDS x the standard deviation over ``found``) + its margin."""
    def one(values, unit, margin):
        u = [unit(v) for v in values]
        return short(max(RANGE_WIDENING * (max(u) - min(u)), SPREAD_SDS * float(np.std(u, ddof=1))) + margin)
    out = {}
    for key, (unit, margin) in MEASURE_RULES.items():
        if key not in found[0]:
            continue
        if isinstance(found[0][key], list):
            out[key] = [one([m[key][k] for m in found], unit, margin) for k in range(len(found[0][key]))]
        else:
            out[key] = one([m[key] for m in found], unit, margin)
    return out


def outside(m, rng, ref, allowance=None):
    """The measures of ``m`` outside ``rng`` widened as the README says (the Pascal check): by
    ``allowance`` where given, else by the margin plus RANGE_WIDENING x the width."""
    bad = [k for k in ("samples", "channels") if m[k] != ref[k]]
    for key, (unit, margin) in MEASURE_RULES.items():
        if key not in rng:
            continue
        pairs = list(enumerate(rng[key])) if isinstance(m[key], list) else [(None, rng[key])]
        for k, (a, b) in pairs:
            lo, hi, value = unit(a), unit(b), unit(m[key] if k is None else m[key][k])
            extra = (allowance[key] if k is None else allowance[key][k]) if allowance else margin + RANGE_WIDENING * (hi - lo)
            if not lo - extra <= value <= hi + extra:
                bad.append(key if k is None else f"{key}[{k}]")
    return bad


def seeded_case(render, with_measures, failures, label, orchestral=False):
    """The reference measures, whether ``render`` draws random numbers, and for one that
    does the observed range over RANGE_SEEDS seeds, checked against CHECK_SEEDS more;
    ``orchestral``: over ORCHESTRAL_RANGE_SEEDS, with an ``allowance`` per measure."""
    range_seeds, check_seeds = (ORCHESTRAL_RANGE_SEEDS, ORCHESTRAL_CHECK_SEEDS) if orchestral else (RANGE_SEEDS, CHECK_SEEDS)
    with SeedShift(0):
        reference = render()
    with SeedShift(1):
        uses_random = not np.array_equal(reference, render())
    out = {"uses_random": uses_random, "reference": with_measures(reference)}
    if not uses_random:
        return out
    found = [out["reference"]]
    for shift in range(1, range_seeds + 1):
        with SeedShift(shift):
            found.append(with_measures(render()))
    out["range"] = observed_range(found)
    if orchestral:
        out["range_seeds"] = range_seeds + 1
        out["allowance"] = allowances(found)
    for shift in range(range_seeds + 1, range_seeds + check_seeds + 1):
        with SeedShift(shift):
            bad = outside(with_measures(render()), out["range"], out["reference"], out.get("allowance"))
        if bad:
            failures.append(f"{label} seed shift {shift}: {', '.join(bad)}")
    return out


def sound_cases(sfx, failures):
    cases = []
    for name, sound in sfx.BUILTIN_SOUNDS.items():
        with SeedShift(0):
            assert np.array_equal(sound_render(sfx, name, 0.0, 0.5), sfx.synthesize(name)), name
        renders = []
        for pitch, intensity in ((0.0, 0.5), (12.0, 0.5), (0.0, 1.0)):
            case = seeded_case(lambda: sound_render(sfx, name, pitch, intensity), lambda y: with_lufs(sfx, y), failures, f"{name} {pitch:+g} {intensity:g}")
            renders.append({"pitch": pitch, "intensity": intensity, **case})
        uses_random = any(r["uses_random"] for r in renders)
        cases.append({"name": name, "duration": sound.duration, "duration_range": list(sound.duration_range), "uses_random": uses_random,
                      "compare": "range" if uses_random else "exact", "renders": renders})
    return cases


def instrument_call(inst, music, render):
    """(description, render) of the one note or hit an instrument plays for the fixture."""
    settings = {k: s.default for k, s in inst.settings.items()}
    held, note = 0.5, 57  # A3, 220 Hz
    if inst.kind == "drum":
        return f"make(defaults, {held})", lambda: inst.make(settings, held)
    if inst.kind == "note":
        n = int((held + settings.get("ring", 0.0)) * RATE)
        if inst.seeded:
            return (f"make(_hz({note}), {n}, defaults, 'studio:1:fixture')",
                    lambda: inst.make(music._hz(note), n, settings, "studio:1:fixture"))
        return f"make(_hz({note}), {n}, defaults)", lambda: inst.make(music._hz(note), n, settings)
    return ("render._pad_layers(defaults, notes (57, 60, 64), sub 45, seed 'studio:1:fixture'): the PAD_TABLE wave, stereo",
            lambda: render._pad_layers(inst, settings, (57, 60, 64), 45, "studio:1:fixture")[0])


def instrument_cases(instruments, render, music, failures):
    cases = []
    for name, inst in instruments.INSTRUMENTS.items():
        call, make = instrument_call(inst, music, render)
        case = seeded_case(make, lambda y: with_lufs(None, y), failures, name, inst.seeded or inst.group == "percussion")
        cases.append({"name": name, "kind": inst.kind, "call": call, "compare": "range" if case["uses_random"] else "exact", **case})
    return cases


def setting_json(s):
    out = {"default": short(s.default), "low": short(s.low), "high": short(s.high), "words": s.words}
    if s.choices:
        out["choices"] = list(s.choices)
    if s.read is not None:
        out["own_notation"] = True
    return out


def instrument_table(instruments, effects):
    table = []
    for name, inst in instruments.INSTRUMENTS.items():
        table.append({"name": name, "kind": inst.kind, "group": inst.group, "words": inst.words, "level": short(inst.level),
                      "octave": inst.octave, "harmonics": [short(h) for h in inst.harmonics], "seeded": inst.seeded,
                      "range": list(inst.range) if inst.range else None, "responds_to_dynamics": inst.respond is not None,
                      "slurs": inst.slurs is not None, "settings": {k: setting_json(s) for k, s in inst.settings.items()}})
    fields = {e.name: {"words": e.words, "example": e.example,
                       "fields": {k: {"default": f.default, "low": f.low, "high": f.high, "words": f.words} for k, f in e.fields.items()}}
              for e in effects.EFFECTS.values()}
    return {"instruments": table, "effects": fields, "off_values": [None, False, "none", "off"],
            "off_applies_to": list(effects.BUS_EFFECTS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="the schu-video-generator checkout")
    parser.add_argument("--out", default=OUT, help="the fixture folder (holds scores/ from the converter)")
    args = parser.parse_args()
    out = args.out
    head = subprocess.run(["git", "-C", args.source, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", args.source, "status", "--porcelain", "--", "src"], capture_output=True, text=True, check=True).stdout.strip())
    if not head.startswith(PINNED_COMMIT) or dirty:
        print(f"warning: the source is at {head}{' with changes' if dirty else ''}, the port is pinned to {PINNED_COMMIT}")
    commit = head + (" (changed files)" if dirty else "")
    sys.path.insert(0, os.path.join(args.source, "src"))
    from vidgen import loudness, music, sfx
    from vidgen.studio import effects, events, instruments, render, score_file

    write_json(os.path.join(out, "dsp.json"), {"source": commit, "rate": RATE, **dsp_cases(sfx, music, loudness)})
    print("dsp.json written")

    with open(os.path.join(out, "scores", "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    for entry in manifest["scores"]:
        with open(os.path.join(out, "scores", entry["file"]), encoding="utf-8") as f:
            data = json.load(f)
        write_json(os.path.join(out, "parsed", entry["file"]), parsed_score(score_file, events, data, commit, "scores/" + entry["file"]))
    print(f"parsed/: {len(manifest['scores'])} scores")

    write_json(os.path.join(out, "instruments-table.json"), {"source": commit, **instrument_table(instruments, effects)})
    failures = []
    common = {"source": commit, "rate": RATE, "band_edges_hz": list(BAND_EDGES), "exact_rule": EXACT_RULE, "range_margins": MARGINS, "range_widening": RANGE_WIDENING,
              "range_seeds": RANGE_SEEDS + 1}
    write_json(os.path.join(out, "sounds.json"), {**common, "routine": "vidgen.sfx.synthesize(name, None, pitch, intensity)", "sounds": sound_cases(sfx, failures)})
    cases = instrument_cases(instruments, render, music, failures)
    write_json(os.path.join(out, "instruments.json"), {**common, "instruments": cases})
    print(f"sounds.json, instruments.json ({len(cases)} instruments), instruments-table.json written")
    print(f"further seeds outside the widened ranges: {len(failures)}")
    for line in failures:
        print("  " + line)


if __name__ == "__main__":
    main()
