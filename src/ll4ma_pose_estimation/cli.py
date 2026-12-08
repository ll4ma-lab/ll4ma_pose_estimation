"""``ll4ma-pose``: poses of known objects (CAD models) from ll4ma_perception's segmentation.

ll4ma-pose estimate --frame DIR --objects objects.yaml --out OUT
    A frame ll4ma_perception saved (realsense-demo --save): writes OUT/poses.yaml,
    OUT/poses.png and OUT/matches.png.
ll4ma-pose realsense --objects objects.yaml
    Live: tracks the objects, segmenting with ll4ma_perception every few frames.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from .config import PoseConfig
from .frames import load_frame_folder
from .objects import ObjectLibrary
from .structures import ObjectPose

WINDOW = "ll4ma-pose"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ll4ma-pose", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--objects", type=Path, required=True, help="the objects' YAML")
    common.add_argument("--config", type=Path, help="a pose estimation config YAML")
    common.add_argument("--mode", choices=["register", "refine"],
                        help="FoundationPose from the mask (register) or from the CAD match "
                             "(refine); default: the config's")  # fmt: skip
    common.add_argument("--verbose", action="store_true", help="FoundationPose's own logging")

    est = sub.add_parser("estimate", parents=[common], help="poses in a saved frame")
    est.add_argument("--frame", type=Path, required=True,
                     help="a frame folder from ll4ma_perception (bundle/ and result/)")  # fmt: skip
    est.add_argument("--out", type=Path, required=True)
    est.add_argument("--match-only", action="store_true",
                     help="only match segments to the models (no FoundationPose)")  # fmt: skip

    live = sub.add_parser("realsense", parents=[common], help="live, with tracking")
    live.add_argument("--perception-config", type=Path, help="ll4ma_perception's pipeline YAML")
    live.add_argument("--perception-python", type=Path, help="ll4ma_perception's venv Python")
    live.add_argument("--redetect-every", type=int, help="frames between segmentations")
    live.add_argument("--save", type=Path, help="write poses.jsonl and vis/ here")
    live.add_argument("--frames", type=int, default=0, help="stop after N frames (0: until q)")
    live.add_argument("--no-window", action="store_true")
    live.add_argument("--width", type=int, default=1280)
    live.add_argument("--height", type=int, default=720)
    live.add_argument("--fps", type=int, default=30)
    live.add_argument("--serial", help="the RealSense to use (default: the first)")

    args = parser.parse_args(argv)
    config = PoseConfig.load(args.config)
    if args.mode:
        config = config.replace(foundationpose=_replace(config.foundationpose, mode=args.mode))
    library = ObjectLibrary.from_yaml(args.objects, config.matching.model_points)
    if args.command == "estimate":
        return estimate(args, config, library)
    return realsense(args, config, library)


def estimate(args, config: PoseConfig, library: ObjectLibrary) -> int:
    from . import viz
    from .matching import CadMatcher

    frame, segmentation = load_frame_folder(args.frame)
    args.out.mkdir(parents=True, exist_ok=True)
    matcher = CadMatcher(library, config.matching, config.device)
    t0 = time.perf_counter()
    matches = matcher.match(frame, segmentation)
    print(f"{len(segmentation.label_ids)} segments, matched in {time.perf_counter() - t0:.2f} s")
    for m in matches:
        others = ", ".join(f"{n} {s:.2f}" for n, s in sorted(m.scores.items()) if n != m.name)
        print(f"  segment {m.label:3d}: {m.name} {m.score:.2f} (fit {m.fitness:.2f}, "
              f"coverage {m.coverage:.2f}){'' if m.accepted else ', rejected'}"
              f"{'; ' + others if others else ''}")  # fmt: skip
    accepted = [m for m in matches if m.accepted]
    matched = [ObjectPose(m.name, m.pose, m.label, m.score) for m in accepted]
    vis = viz.draw_poses(viz.overlay_segments(frame.rgb, segmentation.labels), frame.K, matched,
                         library)  # fmt: skip
    _imwrite(args.out / "matches.png", vis)

    poses = matched
    if not args.match_only:
        from .estimator import PoseEstimator

        estimator = PoseEstimator(library, config, verbose=args.verbose)
        t0 = time.perf_counter()
        poses = estimator.pose(frame, segmentation, accepted)
        print(f"FoundationPose ({config.foundationpose.mode}): {len(poses)} poses in "
              f"{time.perf_counter() - t0:.2f} s")  # fmt: skip
        for p in poses:
            score = "" if p.fp_score is None else f", score {p.fp_score:.1f}"
            print(f"  segment {p.label:3d}: {p.name} at {np.round(p.position, 3)} m{score}")
        _imwrite(args.out / "poses.png", viz.draw_poses(frame.rgb, frame.K, poses, library))
    with open(args.out / "poses.yaml", "w") as f:
        yaml.safe_dump({"poses": [p.to_dict() for p in poses]}, f, sort_keys=False)
    print(f"wrote {args.out}")
    return 0


def realsense(args, config: PoseConfig, library: ObjectLibrary) -> int:
    from . import viz
    from .camera import RealSense
    from .estimator import PoseEstimator
    from .perception import BackgroundSegmenter, PerceptionClient
    from .tracker import MultiObjectTracker

    tracking = config.tracking
    if args.redetect_every:
        tracking = _replace(tracking, redetect_every=args.redetect_every)
    window = not args.no_window
    if window and not os.environ.get("DISPLAY"):
        print("no DISPLAY: running without a window (--no-window)", file=sys.stderr)
        window = False

    camera = RealSense(args.width, args.height, args.fps, args.serial)
    print(f"{camera.name}, {args.width}x{args.height}; objects: {', '.join(library.names)}")
    print("loading FoundationPose...")
    estimator = PoseEstimator(library, config, verbose=args.verbose)
    print("starting ll4ma_perception...")
    client = PerceptionClient(
        args.perception_python or config.perception.python,
        args.perception_config or config.perception.config,
    )
    segmenter = BackgroundSegmenter(client)
    tracker = MultiObjectTracker(estimator, tracking)
    # The first segmentation warms ll4ma_perception up (seconds): do it before tracking.
    print("segmenting the first frame...")
    frame = camera.read()
    segmentation = client.segment(frame)
    new, _ = tracker.add(frame, segmentation)
    status = f"segmented: {len(segmentation.label_ids)} segments, {len(new)} objects"
    print(f"{status}{': ' if new else ''}{', '.join(f'{t.name} #{t.id}' for t in new)}")
    log = None
    if args.save:
        (args.save / "vis").mkdir(parents=True, exist_ok=True)
        log = open(args.save / "poses.jsonl", "a")  # noqa: SIM115 - for the whole run
    if window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    index, fps, last, since, force = 0, 0.0, time.perf_counter(), 0, False
    try:
        while not args.frames or index < args.frames:
            frame = camera.read()
            done = segmenter.poll()
            unconfirmed = []
            if done is not None:
                frame0, evidence, segmentation = done
                t0 = time.perf_counter()
                new, unconfirmed = tracker.add(frame0, segmentation, evidence)
                status = (f"segmented in {client.last_seconds or 0:.1f} s: "
                          f"{len(segmentation.label_ids)} segments, {len(new)} new"
                          f" ({time.perf_counter() - t0:.1f} s)")  # fmt: skip
                if new:
                    print(f"frame {index}: new {', '.join(f'{t.name} #{t.id}' for t in new)}")
                for track in unconfirmed:
                    print(f"frame {index}: {track.name} #{track.id} isn't in the segmentation")
            prepared = estimator.runner.prepare(frame)
            dropped = tracker.step(prepared)
            for track in dropped:
                print(f"frame {index}: lost {track.name} #{track.id}")
            dropped += unconfirmed
            since += 1
            if not segmenter.busy and (
                force or dropped or not tracker.tracks or since >= tracking.redetect_every
            ):
                segmenter.submit(frame, tracker.evidence())
                since, force = 0, False

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if index else 0.0
            last = now
            poses = tracker.poses()
            vis = viz.draw_poses(frame.rgb, frame.K, poses, library)
            viz.put_lines(vis, [
                f"{fps:4.1f} fps, {len(poses)} tracked",
                "segmenting..." if segmenter.busy else status,
                "SPACE re-detect, c clear, q quit",
            ])  # fmt: skip
            if log is not None:
                log.write(json.dumps({"frame": index, "time": time.time(),
                                      "poses": [p.to_dict() for p in poses]}) + "\n")  # fmt: skip
                _imwrite(args.save / "vis" / f"{index:05d}.jpg", vis)
            if window:
                cv2.imshow(WINDOW, vis[..., ::-1])
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    force = True
                elif key == ord("c"):
                    tracker.clear()
                    force = True
            index += 1
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        client.close()
        if log is not None:
            log.close()
        if window:
            cv2.destroyAllWindows()
    print(f"{index} frames")
    return 0


def _replace(config, **changes):
    import dataclasses

    return dataclasses.replace(config, **changes)


def _imwrite(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), np.ascontiguousarray(rgb[..., ::-1]))


if __name__ == "__main__":
    raise SystemExit(main())
