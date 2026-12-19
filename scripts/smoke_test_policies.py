#!/usr/bin/env python3
"""Fast CUDA smoke test for DINOv2, ROCKET-1, and STEVE-1 policies.

Saves the exact preprocessed 128x128 / 224x224 input frames and 224x224 mask,
steps a dummy prompt using read-only RGB views (catching non-writable NumPy warnings),
and prints load time, step latency, VRAM usage, decoded HidAction, and progress score.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts import CameraPose, InteractionKind, SystemMonotonicClock, VoxelTarget
from motor_policy import (
    Rocket1Policy,
    Steve1Policy,
    T4GpuScheduler,
    preprocess_steve1_frame,
    project_target_to_mask,
)
from spatial_cortex import DinoV2SpatialEncoder


def _build_synthetic_mc_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic 640x480 Minecraft-like scene (sky, grass, oak tree trunk)."""
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky gradient
    rgb[: height // 2, :, 0] = 120
    rgb[: height // 2, :, 1] = 175
    rgb[: height // 2, :, 2] = 240
    # Grass ground
    rgb[height // 2 :, :, 0] = 85
    rgb[height // 2 :, :, 1] = 155
    rgb[height // 2 :, :, 2] = 65
    # Oak trunk in center
    cx0, cx1 = width // 2 - 32, width // 2 + 32
    rgb[height // 4 : int(height * 0.78), cx0:cx1] = (110, 82, 48)
    # Leaves crown
    lx0, lx1 = width // 2 - 96, width // 2 + 96
    rgb[height // 8 : height // 3, lx0:lx1] = (46, 118, 42)
    return rgb


def _vram_mb(scheduler: T4GpuScheduler) -> tuple[float, float]:
    return scheduler.vram_stats_mb()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test DINOv2, ROCKET-1, and STEVE-1 on CUDA")
    parser.add_argument("--input-image", type=Path, default=None, help="Optional input RGB image")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/mc_agi_smoke"))
    parser.add_argument("--prompt", default="chop down an oak tree")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--cond-scale", type=float, default=4.0)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--skip-dino", action="store_true")
    parser.add_argument("--skip-rocket", action="store_true")
    parser.add_argument("--skip-steve", action="store_true")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.input_image is not None:
        raw_rgb = np.array(Image.open(args.input_image).convert("RGB"), dtype=np.uint8, copy=True)
    else:
        raw_rgb = _build_synthetic_mc_frame()

    # Make source frame read-only to emulate /dev/shm zero-copy mmap views.
    readonly_rgb = raw_rgb.copy()
    readonly_rgb.setflags(write=False)

    clock = SystemMonotonicClock()
    scheduler = T4GpuScheduler(force_cpu=args.cpu)
    pose = CameraPose(timestamp_ns=clock.now_ns(), x=0.5, y=65.62, z=0.5, yaw_deg=0.0, pitch_deg=0.0)
    target = VoxelTarget(
        target_id="smoke-oak",
        label="oak_log",
        center_xyz=(0.5, 65.5, 4.5),
        interaction=InteractionKind.MINE,
    )

    # Save exact preprocessed input frames & ROCKET-1 mask for visual inspection.
    # ROCKET-1 & DINOv2 use full-frame 224x224; STEVE-1 uses 16:9 center-cropped 128x128.
    rgb_224 = np.array(Image.fromarray(readonly_rgb).resize((224, 224)), dtype=np.uint8, copy=True)
    rgb_128 = preprocess_steve1_frame(readonly_rgb, crop_16_9=True)
    mask_224, mask_prompt = project_target_to_mask(target, pose, clock.now_ns(), width=224, height=224)

    Image.fromarray(rgb_224).save(args.output_dir / "dino_rocket_input_224x224.png")
    Image.fromarray(rgb_128).save(args.output_dir / "steve1_input_128x128.png")
    Image.fromarray((mask_224.astype(np.uint8) * 255)).save(args.output_dir / "rocket1_mask_224x224.png")

    print(
        f"[smoke] cuda_active={scheduler.cuda_active} | output_dir={args.output_dir} | "
        f"mask_in_fov={mask_prompt.target_in_fov} | mask_cov={mask_prompt.mask_coverage_ratio:.4f}"
    )

    summary: dict[str, Any] = {
        "cuda_active": scheduler.cuda_active,
        "prompt": args.prompt,
        "cond_scale": args.cond_scale,
        "saved_inputs": {
            "rgb_224": str(args.output_dir / "dino_rocket_input_224x224.png"),
            "rgb_128": str(args.output_dir / "steve1_input_128x128.png"),
            "mask_224": str(args.output_dir / "rocket1_mask_224x224.png"),
        },
        "models": {},
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        if not args.skip_dino:
            dino = DinoV2SpatialEncoder(clock)
            t0 = time.perf_counter()
            dino.load()
            load_s = time.perf_counter() - t0
            latencies_ms: list[float] = []
            feat_shape: tuple[int, ...] = ()
            for _ in range(max(1, args.steps)):
                ts = time.perf_counter()
                feats = dino.extract_patch_features(readonly_rgb)
                latencies_ms.append((time.perf_counter() - ts) * 1000.0)
                feat_shape = tuple(int(d) for d in feats.shape)
            alloc_mb, resv_mb = _vram_mb(scheduler)
            print(
                f"[DINOv2] load={load_s:.2f}s | shape={feat_shape} | "
                f"latency_ms={[round(x, 2) for x in latencies_ms]} | "
                f"vram={alloc_mb:.0f}/{resv_mb:.0f} MB"
            )
            summary["models"]["dino"] = {
                "load_s": round(load_s, 3),
                "feature_shape": list(feat_shape),
                "latencies_ms": [round(x, 2) for x in latencies_ms],
                "vram_allocated_mb": round(alloc_mb, 1),
                "vram_reserved_mb": round(resv_mb, 1),
            }

        if not args.skip_rocket:
            rocket = Rocket1Policy(scheduler=scheduler)
            t0 = time.perf_counter()
            rocket.load()
            load_s = time.perf_counter() - t0
            latencies_ms = []
            last_action = None
            for _ in range(max(1, args.steps)):
                ts = time.perf_counter()
                last_action, _ = rocket.predict_action(readonly_rgb, target, pose, clock.now_ns())
                latencies_ms.append((time.perf_counter() - ts) * 1000.0)
            alloc_mb, resv_mb = _vram_mb(scheduler)
            act_dump = last_action.model_dump(mode="json") if last_action is not None else {}
            print(
                f"[ROCKET-1] load={load_s:.2f}s | "
                f"latency_ms={[round(x, 2) for x in latencies_ms]} | "
                f"vram={alloc_mb:.0f}/{resv_mb:.0f} MB | last_action={act_dump}"
            )
            summary["models"]["rocket1"] = {
                "load_s": round(load_s, 3),
                "latencies_ms": [round(x, 2) for x in latencies_ms],
                "vram_allocated_mb": round(alloc_mb, 1),
                "vram_reserved_mb": round(resv_mb, 1),
                "last_action": act_dump,
            }

        if not args.skip_steve:
            steve = Steve1Policy(scheduler=scheduler, cond_scale=args.cond_scale)
            t0 = time.perf_counter()
            steve.load()
            load_s = time.perf_counter() - t0
            latencies_ms = []
            last_action = None
            for _ in range(max(1, args.steps)):
                ts = time.perf_counter()
                last_action = steve.predict_action(readonly_rgb, args.prompt, clock.now_ns())
                latencies_ms.append((time.perf_counter() - ts) * 1000.0)
            score_t0 = time.perf_counter()
            score = steve.score_visual_progress(readonly_rgb, args.prompt)
            score_ms = (time.perf_counter() - score_t0) * 1000.0
            alloc_mb, resv_mb = _vram_mb(scheduler)
            act_dump = last_action.model_dump(mode="json") if last_action is not None else {}
            print(
                f"[STEVE-1] load={load_s:.2f}s | "
                f"latency_ms={[round(x, 2) for x in latencies_ms]} | "
                f"score={score:.4f} ({score_ms:.2f}ms) | "
                f"vram={alloc_mb:.0f}/{resv_mb:.0f} MB | last_action={act_dump}"
            )
            summary["models"]["steve1"] = {
                "load_s": round(load_s, 3),
                "latencies_ms": [round(x, 2) for x in latencies_ms],
                "progress_score": round(score, 4),
                "progress_score_ms": round(score_ms, 2),
                "vram_allocated_mb": round(alloc_mb, 1),
                "vram_reserved_mb": round(resv_mb, 1),
                "last_action": act_dump,
            }

    non_writable = [str(w.message) for w in caught if "not writable" in str(w.message).lower()]
    summary["non_writable_warnings"] = non_writable
    print(f"[smoke] non_writable_warnings={len(non_writable)}")

    summary_path = args.output_dir / "smoke_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[smoke] Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
