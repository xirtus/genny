#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Universal stdlib face-mocap harvester for Genny v5 (`FPFACE01`).

Normalizes heterogeneous facial capture sources into canonical 52-column
Apple LiveLink ARKit CSV files ready for `genny-v5 train-face-pack --arkit-csv`:
  - `from-beat2`   : BEAT2 named-dict or 52-float JSON sequences
  - `from-openface`: OpenFace / Py-Feat `AU01_r`..`AU45_r` intensity CSV
  - `from-wav`     : PCM16 WAV -> RMS/ZCR speech viseme ARKit CSV (pure stdlib)
  - `from-video`   : MP4 -> ARKit CSV via optional `mediapipe` + `cv2`
  - `from-blender` : Emits (or runs with `--run`) Blender shape-key extractor
  - `merge-dir`    : Summarizes mixed `.csv`/`.json` folder into `manifest.json`
  - `--self-test`  : Pure-stdlib end-to-end verification in a temp directory
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Canonical 52 ARKit blendshapes matching `foreplay-motion/src/face_instinct.rs` (`ARKIT_52_NAMES`).
ARKIT_52: Tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

ARKIT_LOWER_MAP: Dict[str, str] = {name.lower(): name for name in ARKIT_52}
CSV_HEADER: List[str] = ["Timecode", "Frame", *ARKIT_52]

# OpenFace / Py-Feat AU intensity (`0..5`) -> ARKit 52 target columns.
AU_TO_ARKIT: Dict[str, Tuple[str, ...]] = {
    "au01_r": ("browInnerUp",),
    "au02_r": ("browOuterUpLeft", "browOuterUpRight"),
    "au04_r": ("browDownLeft", "browDownRight"),
    "au05_r": ("eyeWideLeft", "eyeWideRight"),
    "au06_r": ("cheekSquintLeft", "cheekSquintRight"),
    "au07_r": ("eyeSquintLeft", "eyeSquintRight"),
    "au09_r": ("noseSneerLeft", "noseSneerRight"),
    "au10_r": ("mouthUpperUpLeft", "mouthUpperUpRight"),
    "au12_r": ("mouthSmileLeft", "mouthSmileRight"),
    "au14_r": ("mouthDimpleLeft", "mouthDimpleRight"),
    "au15_r": ("mouthFrownLeft", "mouthFrownRight"),
    "au17_r": ("mouthShrugLower",),
    "au20_r": ("mouthStretchLeft", "mouthStretchRight"),
    "au23_r": ("mouthPressLeft", "mouthPressRight"),
    "au25_r": ("mouthLowerDownLeft", "mouthLowerDownRight"),
    "au26_r": ("jawOpen",),
    "au45_r": ("eyeBlinkLeft", "eyeBlinkRight"),
}


def clamp_unit(val: object) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(x):
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def format_timecode(frame_idx: int, fps: float) -> str:
    safe_fps = fps if math.isfinite(fps) and fps > 0.0 else 30.0
    total_s = max(0.0, frame_idx / safe_fps)
    hh = int(total_s // 3600)
    mm = int((total_s % 3600) // 60)
    ss = int(total_s % 60)
    ms = int(round((total_s - math.floor(total_s)) * 1000.0))
    if ms >= 1000:
        ms = 999
    return f"{hh:02d}:{mm:02d}:{ss:02d}.{ms:03d}"


def empty_arkit_row() -> Dict[str, float]:
    return {k: 0.0 for k in ARKIT_52}


def write_arkit_csv(out_path: Path, rows: Sequence[Dict[str, float]], fps: float = 30.0) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for i, row in enumerate(rows):
            vals = [f"{clamp_unit(row.get(k, 0.0)):.6f}" for k in ARKIT_52]
            writer.writerow([format_timecode(i, fps), i, *vals])
    return len(rows)


def _normalize_beat2_frame(frame: object, names: Optional[Sequence[str]]) -> Dict[str, float]:
    out = empty_arkit_row()
    if isinstance(frame, dict):
        if "blendshapes" in frame and isinstance(frame["blendshapes"], (dict, list)):
            return _normalize_beat2_frame(frame["blendshapes"], names)
        if "weights" in frame and isinstance(frame["weights"], (dict, list)):
            return _normalize_beat2_frame(frame["weights"], names)
        for k, v in frame.items():
            canon = ARKIT_LOWER_MAP.get(str(k).strip().lower())
            if canon is not None:
                out[canon] = clamp_unit(v)
        return out
    if isinstance(frame, list):
        col_names = names if names and len(names) == len(frame) else ARKIT_52
        for k, v in zip(col_names, frame):
            canon = ARKIT_LOWER_MAP.get(str(k).strip().lower())
            if canon is not None:
                out[canon] = clamp_unit(v)
        return out
    return out


def convert_beat2(in_path: Path, out_path: Path, fps_override: Optional[float] = None) -> int:
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    fps = fps_override or 30.0
    names: Optional[List[str]] = None
    raw_frames: object = []

    if isinstance(payload, dict):
        if "fps" in payload:
            try:
                parsed_fps = float(payload["fps"])
                if fps_override is None and math.isfinite(parsed_fps) and parsed_fps > 0.0:
                    fps = parsed_fps
            except (TypeError, ValueError):
                pass
        for name_key in ("names", "blendshape_names", "arkit_names"):
            if isinstance(payload.get(name_key), list):
                names = [str(n) for n in payload[name_key]]
                break
        for key in ("blendshapes", "expressions", "arkit", "frames", "data"):
            if isinstance(payload.get(key), list):
                raw_frames = payload[key]
                break
        else:
            # Single named dict frame fallback.
            if any(str(k).strip().lower() in ARKIT_LOWER_MAP for k in payload):
                raw_frames = [payload]
    elif isinstance(payload, list):
        raw_frames = payload
    else:
        raise ValueError(f"Unsupported BEAT2 JSON root type: {type(payload).__name__}")

    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError(f"No BEAT2 frames found in {in_path}")

    rows = [_normalize_beat2_frame(fr, names) for fr in raw_frames]
    return write_arkit_csv(out_path, rows, fps=fps)


def convert_openface(in_path: Path, out_path: Path, fps: float = 30.0) -> int:
    rows: List[Dict[str, float]] = []
    with in_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"OpenFace CSV is empty: {in_path}")
        stripped_map = {h: h.strip().lower() for h in reader.fieldnames if h is not None}
        au_cols = [h for h, low in stripped_map.items() if low in AU_TO_ARKIT]
        direct_cols = [h for h, low in stripped_map.items() if low in ARKIT_LOWER_MAP]
        if not au_cols and not direct_cols:
            raise ValueError(f"No OpenFace AU*_r or ARKit columns found in {in_path}")

        for rec in reader:
            row = empty_arkit_row()
            for col in au_cols:
                low = stripped_map[col]
                try:
                    au_val = float(str(rec.get(col, "0")).strip())
                except ValueError:
                    au_val = 0.0
                norm = clamp_unit(au_val / 5.0 if math.isfinite(au_val) else 0.0)
                for target in AU_TO_ARKIT[low]:
                    row[target] = max(row[target], norm)
            for col in direct_cols:
                canon = ARKIT_LOWER_MAP[stripped_map[col]]
                row[canon] = clamp_unit(str(rec.get(col, "0")).strip())
            rows.append(row)

    if not rows:
        raise ValueError(f"OpenFace CSV has header but zero frames: {in_path}")
    return write_arkit_csv(out_path, rows, fps=fps)


def _read_wav_pcm16_mono(wav_path: Path) -> Tuple[int, List[float]]:
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        samp_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        if samp_width != 2:
            raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {samp_width}")
        if n_channels < 1 or sample_rate <= 0:
            raise ValueError("Invalid WAV channel count or sample rate")
        raw = wf.readframes(n_frames)

    total_samples = len(raw) // 2
    if total_samples == 0:
        return sample_rate, []
    ints = struct.unpack(f"<{total_samples}h", raw[: total_samples * 2])
    inv = 1.0 / 32768.0
    if n_channels == 1:
        return sample_rate, [s * inv for s in ints]
    mono: List[float] = []
    for i in range(0, total_samples - n_channels + 1, n_channels):
        acc = 0.0
        for c in range(n_channels):
            acc += ints[i + c]
        mono.append((acc / n_channels) * inv)
    return sample_rate, mono


def convert_wav(in_path: Path, out_path: Path, fps: float = 30.0) -> int:
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"Invalid --fps: {fps}")
    sample_rate, samples = _read_wav_pcm16_mono(in_path)
    if not samples:
        raise ValueError(f"WAV contains zero audio samples: {in_path}")

    n_frames = max(1, int(round(len(samples) * fps / sample_rate)))
    rows: List[Dict[str, float]] = []
    prev_rms = 0.0
    blink_period = max(1, int(round(fps * 3.2)))

    for fi in range(n_frames):
        s0 = int(round(fi * sample_rate / fps))
        s1 = int(round((fi + 1) * sample_rate / fps))
        seg = samples[s0:max(s0 + 1, min(len(samples), s1))]
        if not seg:
            break
        sq = sum(x * x for x in seg)
        rms = math.sqrt(sq / len(seg))
        zc = 0
        for a, b in zip(seg, seg[1:]):
            if (a >= 0.0) != (b >= 0.0):
                zc += 1
        zcr = zc / max(1, len(seg) - 1)

        # Gentle nonlinear compression for typical speech RMS (0.01..0.35).
        energy = clamp_unit(rms * 4.5)
        smooth_e = 0.55 * energy + 0.45 * prev_rms
        prev_rms = smooth_e

        # High ZCR favors unvoiced fricatives/sibilants (wider, flatter mouth);
        # low ZCR favors voiced vowels (open jaw / funnel).
        fricative = clamp_unit(zcr * 2.4)
        vowel = clamp_unit(1.0 - fricative * 0.85)

        row = empty_arkit_row()
        jaw = clamp_unit(smooth_e * (0.28 + 0.72 * vowel))
        row["jawOpen"] = jaw
        row["mouthFunnel"] = clamp_unit(smooth_e * vowel * 0.42)
        row["mouthPucker"] = clamp_unit(smooth_e * (1.0 - fricative) * 0.25)
        row["mouthStretchLeft"] = clamp_unit(smooth_e * fricative * 0.45)
        row["mouthStretchRight"] = clamp_unit(smooth_e * fricative * 0.45)
        row["mouthUpperUpLeft"] = clamp_unit(smooth_e * 0.22)
        row["mouthUpperUpRight"] = clamp_unit(smooth_e * 0.22)
        row["mouthLowerDownLeft"] = clamp_unit(jaw * 0.55)
        row["mouthLowerDownRight"] = clamp_unit(jaw * 0.55)
        row["mouthClose"] = clamp_unit((1.0 - smooth_e) * 0.20)
        row["browInnerUp"] = clamp_unit(max(0.0, smooth_e - 0.55) * 0.55)

        # Subtle periodic natural blink pulse (~every 3.2 s).
        phase = fi % blink_period
        if phase == 0:
            row["eyeBlinkLeft"] = 0.65
            row["eyeBlinkRight"] = 0.65
        elif phase == 1:
            row["eyeBlinkLeft"] = 1.0
            row["eyeBlinkRight"] = 1.0
        elif phase == 2:
            row["eyeBlinkLeft"] = 0.35
            row["eyeBlinkRight"] = 0.35

        rows.append(row)

    return write_arkit_csv(out_path, rows, fps=fps)


def convert_video(in_path: Path, out_path: Path, model_path: Optional[Path] = None) -> int:
    try:
        import cv2  # type: ignore
        import mediapipe as mp  # type: ignore
    except ImportError as exc:
        print(
            "Missing optional video-tracking dependencies "
            f"({exc.name}). Install with:\n"
            "  python3 -m pip install mediapipe opencv-python\n"
            "Then re-run `from-video` with a MediaPipe face_landmarker.task model.",
            file=sys.stderr,
        )
        return 2

    if not in_path.exists():
        print(f"Video file not found: {in_path}", file=sys.stderr)
        return 1

    vision = getattr(getattr(mp, "tasks", None), "vision", None)
    base_opts = getattr(getattr(mp, "tasks", None), "BaseOptions", None)
    if vision is None or base_opts is None:
        print(
            "Installed `mediapipe` lacks Tasks Vision FaceLandmarker API. "
            "Upgrade with: python3 -m pip install --upgrade mediapipe",
            file=sys.stderr,
        )
        return 2

    if model_path is None or not model_path.exists():
        print(
            "MediaPipe FaceLandmarker requires `--model <face_landmarker.task>`.",
            file=sys.stderr,
        )
        return 2

    options = vision.FaceLandmarkerOptions(
        base_options=base_opts(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1,
    )
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        print(f"Could not open video: {in_path}", file=sys.stderr)
        return 1
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps) or fps <= 0.0:
        fps = 30.0

    rows: List[Dict[str, float]] = []
    frame_idx = 0
    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(round((frame_idx / fps) * 1000.0))
                res = landmarker.detect_for_video(mp_img, ts_ms)
                row = empty_arkit_row()
                if res.face_blendshapes:
                    for cat in res.face_blendshapes[0]:
                        canon = ARKIT_LOWER_MAP.get(str(cat.category_name).strip().lower())
                        if canon is not None:
                            row[canon] = clamp_unit(cat.score)
                rows.append(row)
                frame_idx += 1
    finally:
        cap.release()

    if not rows:
        print(f"No frames decoded from {in_path}", file=sys.stderr)
        return 1
    n = write_arkit_csv(out_path, rows, fps=fps)
    print(f"Wrote {n} ARKit frames -> {out_path}")
    return 0


BLENDER_EXTRACT_SNIPPET = r'''# SPDX-License-Identifier: GPL-3.0-only
# Auto-generated by scripts/genny/harvest_face_mocap.py (from-blender)
import csv
import sys
import bpy

out_csv = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else __OUT_CSV__
scene = bpy.context.scene
fps = float(scene.render.fps) / float(scene.render.fps_base or 1.0)
mesh_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys]
if not mesh_objs:
    raise RuntimeError("No mesh with shape keys found in .blend file")

key_names = sorted({
    kb.name
    for obj in mesh_objs
    for kb in obj.data.shape_keys.key_blocks
    if kb.name != "Basis"
})

with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Timecode", "Frame", *key_names])
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        vals = {}
        for obj in mesh_objs:
            for kb in obj.data.shape_keys.key_blocks:
                if kb.name != "Basis":
                    vals[kb.name] = max(vals.get(kb.name, 0.0), float(kb.value))
        t = (frame - scene.frame_start) / max(fps, 1e-6)
        tc = f"{int(t//3600):02d}:{int((t%3600)//60):02d}:{int(t%60):02d}.{int((t%1)*1000):03d}"
        w.writerow([tc, frame - scene.frame_start, *[f"{vals.get(k, 0.0):.6f}" for k in key_names]])
'''


def emit_blender_extractor(blend_path: Path, out_path: Path, run: bool = False) -> int:
    snippet_path = out_path.with_suffix(out_path.suffix + ".extract.py")
    snippet_path.parent.mkdir(parents=True, exist_ok=True)
    snippet_path.write_text(
        BLENDER_EXTRACT_SNIPPET.replace("__OUT_CSV__", json.dumps(str(out_path))),
        encoding="utf-8",
    )
    if not run:
        print(f"Wrote Blender extraction snippet -> {snippet_path}")
        return 0

    blender_bin = shutil.which("blender")
    if blender_bin is None:
        print(
            "`blender` executable not found on PATH. Install Blender or run:\n"
            f"  blender --background {blend_path} --python {snippet_path} -- {out_path}",
            file=sys.stderr,
        )
        return 2

    cmd = [
        blender_bin,
        "--background",
        str(blend_path),
        "--python",
        str(snippet_path),
        "--",
        str(out_path),
    ]
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def merge_dir(in_dir: Path, out_manifest: Path) -> Dict[str, object]:
    if not in_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {in_dir}")

    entries: List[Dict[str, object]] = []
    total_frames = 0
    for path in sorted(in_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".csv":
            with path.open("r", newline="", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                header = next(reader, [])
                row_count = sum(1 for r in reader if any(cell.strip() for cell in r))
            known = sum(1 for h in header if h.strip().lower() in ARKIT_LOWER_MAP)
            total_frames += row_count
            entries.append(
                {
                    "file": str(path.relative_to(in_dir)),
                    "format": "csv",
                    "frames": row_count,
                    "columns": len(header),
                    "arkit_columns": known,
                    "bytes": path.stat().st_size,
                }
            )
        elif suffix == ".json":
            if path.resolve() == out_manifest.resolve():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                entries.append(
                    {
                        "file": str(path.relative_to(in_dir)),
                        "format": "json_invalid",
                        "frames": 0,
                        "bytes": path.stat().st_size,
                    }
                )
                continue
            frames = 0
            if isinstance(data, list):
                frames = len(data)
            elif isinstance(data, dict):
                for key in ("blendshapes", "expressions", "arkit", "frames", "data"):
                    if isinstance(data.get(key), list):
                        frames = len(data[key])
                        break
            total_frames += frames
            entries.append(
                {
                    "file": str(path.relative_to(in_dir)),
                    "format": "json",
                    "frames": frames,
                    "bytes": path.stat().st_size,
                }
            )

    manifest: Dict[str, object] = {
        "schema": "genny-v5-face-mocap-manifest-v1",
        "source_dir": str(in_dir),
        "file_count": len(entries),
        "total_frames": total_frames,
        "arkit_52_columns": list(ARKIT_52),
        "files": entries,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _read_csv_checked(csv_path: Path) -> Tuple[List[str], List[List[str]]]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="genny-face-harvester-") as tmp:
        root = Path(tmp)

        # 1. Synthetic BEAT2 JSON (named dict + 52-float array frames)
        beat2_path = root / "beat2_sample.json"
        vec_frame = [0.0] * 52
        vec_frame[ARKIT_52.index("jawOpen")] = 0.65
        vec_frame[ARKIT_52.index("mouthSmileLeft")] = 0.80
        vec_frame[ARKIT_52.index("tongueOut")] = 1.4  # clamped to 1.0
        beat2_payload = {
            "fps": 30,
            "names": list(ARKIT_52),
            "frames": [
                {"mouthSmileLeft": 0.75, "mouthSmileRight": 0.60, "eyeBlinkLeft": 0.9},
                vec_frame,
                {"browInnerUp": float("nan"), "jawOpen": 0.35},
            ],
        }
        beat2_path.write_text(json.dumps(beat2_payload), encoding="utf-8")
        beat2_csv = root / "out" / "beat2.csv"
        n_b = convert_beat2(beat2_path, beat2_csv)
        assert n_b == 3, f"expected 3 BEAT2 frames, got {n_b}"
        hdr, rows = _read_csv_checked(beat2_csv)
        assert hdr == CSV_HEADER and len(hdr) == 54, f"bad BEAT2 header len={len(hdr)}"
        assert len(rows) == 3
        smile_l_col = hdr.index("mouthSmileLeft")
        tongue_col = hdr.index("tongueOut")
        assert abs(float(rows[0][smile_l_col]) - 0.75) < 1e-5
        assert abs(float(rows[1][tongue_col]) - 1.0) < 1e-5

        # 2. Synthetic OpenFace AU CSV
        openface_path = root / "openface_sample.csv"
        with openface_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "AU01_r", "AU06_r", "AU12_r", "AU26_r", "AU45_r"])
            w.writerow([1, 2.5, 1.5, 4.0, 2.0, 5.0])
            w.writerow([2, 0.0, 0.5, 1.0, 0.0, 0.0])
        openface_csv = root / "out" / "openface.csv"
        n_o = convert_openface(openface_path, openface_csv)
        assert n_o == 2, f"expected 2 OpenFace frames, got {n_o}"
        hdr, rows = _read_csv_checked(openface_csv)
        assert hdr == CSV_HEADER and len(rows) == 2
        assert abs(float(rows[0][hdr.index("mouthSmileLeft")]) - 0.8) < 1e-5
        assert abs(float(rows[0][hdr.index("eyeBlinkRight")]) - 1.0) < 1e-5

        # 3. Synthetic 16 kHz PCM16 WAV (0.2s voiced tone + 0.1s silence => 9 frames @ 30 fps)
        sr = 16000
        n_samples = int(sr * 0.3)
        wav_path = root / "speech_sample.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            pcm = bytearray()
            for i in range(n_samples):
                if i < int(sr * 0.2):
                    val = int(12000.0 * math.sin(2.0 * math.pi * 220.0 * i / sr))
                else:
                    val = 0
                pcm.extend(struct.pack("<h", val))
            wf.writeframes(bytes(pcm))
        wav_csv = root / "out" / "wav.csv"
        n_w = convert_wav(wav_path, wav_csv, fps=30.0)
        assert n_w == 9, f"expected 9 WAV frames, got {n_w}"
        hdr, rows = _read_csv_checked(wav_csv)
        assert hdr == CSV_HEADER and len(rows) == 9
        jaw_col = hdr.index("jawOpen")
        assert float(rows[2][jaw_col]) > 0.2, f"expected open jaw during tone, got {rows[2][jaw_col]}"
        for r in rows:
            for cell in r[2:]:
                v = float(cell)
                assert math.isfinite(v) and 0.0 <= v <= 1.0

        # 4. merge-dir across mixed CSV + JSON outputs
        mix_dir = root / "out"
        shutil.copy2(beat2_path, mix_dir / "beat2_copy.json")
        manifest_path = root / "manifest.json"
        manifest = merge_dir(mix_dir, manifest_path)
        assert manifest["file_count"] == 4, f"expected 4 files, got {manifest['file_count']}"
        assert manifest["total_frames"] == 3 + 2 + 9 + 3, f"bad total_frames={manifest['total_frames']}"
        assert manifest_path.exists()

    print(
        f"SELF-TEST PASS | header=54 (Timecode+Frame+52 ARKit) | "
        f"beat2={n_b} openface={n_o} wav={n_w} manifest_files=4 total_frames=17"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Universal stdlib face-mocap harvester for Genny v5 (ARKit 52 CSV)."
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-stdlib synthetic end-to-end verification and exit.",
    )
    sub = p.add_subparsers(dest="cmd")

    p_b = sub.add_parser("from-beat2", help="Normalize BEAT2 JSON into ARKit 52 CSV.")
    p_b.add_argument("--in", dest="inp", required=True, type=Path)
    p_b.add_argument("--out", dest="out", required=True, type=Path)
    p_b.add_argument("--fps", type=float, default=None)

    p_o = sub.add_parser("from-openface", help="Normalize OpenFace AU CSV into ARKit 52 CSV.")
    p_o.add_argument("--in", dest="inp", required=True, type=Path)
    p_o.add_argument("--out", dest="out", required=True, type=Path)
    p_o.add_argument("--fps", type=float, default=30.0)

    p_w = sub.add_parser("from-wav", help="Convert PCM16 WAV speech into ARKit 52 viseme CSV.")
    p_w.add_argument("--in", dest="inp", required=True, type=Path)
    p_w.add_argument("--fps", type=float, default=30.0)
    p_w.add_argument("--out", dest="out", required=True, type=Path)

    p_v = sub.add_parser("from-video", help="Extract ARKit 52 CSV from video via MediaPipe+cv2.")
    p_v.add_argument("--in", dest="inp", required=True, type=Path)
    p_v.add_argument("--out", dest="out", required=True, type=Path)
    p_v.add_argument("--model", type=Path, default=None)

    p_bl = sub.add_parser("from-blender", help="Emit/run Blender shape-key CSV extractor.")
    p_bl.add_argument("--blend", required=True, type=Path)
    p_bl.add_argument("--out", dest="out", required=True, type=Path)
    p_bl.add_argument("--run", action="store_true")

    p_m = sub.add_parser("merge-dir", help="Summarize mixed CSV/JSON folder into manifest.json.")
    p_m.add_argument("--in", dest="inp", required=True, type=Path)
    p_m.add_argument("--out", dest="out", required=True, type=Path)

    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.self_test:
        return run_self_test()
    if args.cmd is None:
        parser.print_help()
        return 1

    try:
        if args.cmd == "from-beat2":
            n = convert_beat2(args.inp, args.out, fps_override=args.fps)
            print(f"Wrote {n} ARKit frames -> {args.out}")
            return 0
        if args.cmd == "from-openface":
            n = convert_openface(args.inp, args.out, fps=args.fps)
            print(f"Wrote {n} ARKit frames -> {args.out}")
            return 0
        if args.cmd == "from-wav":
            n = convert_wav(args.inp, args.out, fps=args.fps)
            print(f"Wrote {n} ARKit frames -> {args.out}")
            return 0
        if args.cmd == "from-video":
            return convert_video(args.inp, args.out, model_path=args.model)
        if args.cmd == "from-blender":
            return emit_blender_extractor(args.blend, args.out, run=args.run)
        if args.cmd == "merge-dir":
            manifest = merge_dir(args.inp, args.out)
            print(
                f"Wrote manifest ({manifest['file_count']} files, "
                f"{manifest['total_frames']} frames) -> {args.out}"
            )
            return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
