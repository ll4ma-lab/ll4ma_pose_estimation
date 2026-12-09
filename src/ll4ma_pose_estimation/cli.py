"""``ll4ma-pose``: poses of known objects (CAD models) from ll4ma_perception's segmentation.

ll4ma-pose estimate --frame DIR --objects objects.yaml --out OUT
    A frame ll4ma_perception saved (realsense-demo --save): writes OUT/poses.yaml,
    OUT/poses.png and OUT/matches.png.
ll4ma-pose realsense --objects objects.yaml
    Live: tracks the objects, segmenting with ll4ma_perception every few frames.
ll4ma-pose capture-refs --objects objects.yaml
    Live: stores the objects the CAD representation poses as reference views (the YAML's
    references folder), a shot at a time.
ll4ma-pose build-refs --objects objects.yaml
    From each object's reference views: the crops it's recognized by and the mesh rebuilt for
    FoundationPose (the image representation).

--obj_rep: both (the default: shape and look must agree), cad (the CAD models alone) or image
(the reference views alone).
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

from .config import REPRESENTATIONS, PoseConfig
from .frames import load_frame_folder
from .objects import ObjectLibrary
from .structures import ObjectPose

WINDOW = "ll4ma-pose"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ll4ma-pose", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--objects", type=Path, required=True, help="the objects' YAML")
    base.add_argument("--config", type=Path, help="a pose estimation config YAML")
    base.add_argument("--verbose", action="store_true", help="FoundationPose's own logging")
    common = argparse.ArgumentParser(add_help=False, parents=[base])
    common.add_argument("--obj_rep", choices=REPRESENTATIONS,
                        help="how the objects are known: both (shape and look must agree), cad "
                             "or image; default: the config's (both)")  # fmt: skip
    common.add_argument("--mode", choices=["register", "refine"],
                        help="FoundationPose from the mask (register) or from the CAD match "
                             "(refine); default: the config's")  # fmt: skip
    camera = argparse.ArgumentParser(add_help=False)
    camera.add_argument("--perception-config", type=Path, help="ll4ma_perception's pipeline YAML")
    camera.add_argument("--perception-python", type=Path, help="ll4ma_perception's venv Python")
    camera.add_argument("--no-window", action="store_true")
    camera.add_argument("--width", type=int, default=1280)
    camera.add_argument("--height", type=int, default=720)
    camera.add_argument("--fps", type=int, default=30)
    camera.add_argument("--serial", help="the RealSense to use (default: the first)")

    est = sub.add_parser("estimate", parents=[common], help="poses in a saved frame")
    est.add_argument("--frame", type=Path, required=True,
                     help="a frame folder from ll4ma_perception (bundle/ and result/)")  # fmt: skip
    est.add_argument("--out", type=Path, required=True)
    est.add_argument("--match-only", action="store_true",
                     help="only match segments to the models (no FoundationPose)")  # fmt: skip

    live = sub.add_parser("realsense", parents=[common, camera], help="live, with tracking")
    live.add_argument("--redetect-every", type=int, help="frames between segmentations")
    live.add_argument("--save", type=Path, help="write poses.jsonl and vis/ here")
    live.add_argument("--frames", type=int, default=0, help="stop after N frames (0: until q)")

    cap = sub.add_parser("capture-refs", parents=[base, camera],
                         help="live: store posed objects as reference views")  # fmt: skip
    cap.add_argument("--shots", type=int, default=0, help="stop after N shots (0: until q)")
    cap.add_argument("--every", type=float, default=0.0,
                     help="a shot every S seconds (0: on SPACE; without a window, back to "
                          "back)")  # fmt: skip

    build = sub.add_parser("build-refs", parents=[base],
                           help="reference crops and rebuilt meshes from the views")  # fmt: skip
    build.add_argument("--names", nargs="+", help="only these objects (default: all)")
    build.add_argument("--crops-only", action="store_true", help="don't rebuild the meshes")
    build.add_argument("--keep-field", action="store_true",
                       help="keep the neural fields' working files (~600 MB each)")  # fmt: skip

    args = parser.parse_args(argv)
    config = PoseConfig.load(args.config)
    if args.command == "build-refs":
        return build_refs(args, config)
    if args.command == "capture-refs":
        config = config.replace(obj_rep="cad")
        library = ObjectLibrary.from_yaml(args.objects, config.matching.model_points)
        return capture_refs(args, config, library)
    if args.obj_rep:
        config = config.replace(obj_rep=args.obj_rep)
    if args.mode:
        config = config.replace(foundationpose=_replace(config.foundationpose, mode=args.mode))
    try:
        library = ObjectLibrary.from_yaml(args.objects, config.matching.model_points,
                                          config.obj_rep)  # fmt: skip
    except ValueError as e:
        print(f"ll4ma-pose: {args.objects}: {e}", file=sys.stderr)
        return 2
    if args.command == "estimate":
        return estimate(args, config, library)
    return realsense(args, config, library)


def estimate(args, config: PoseConfig, library: ObjectLibrary) -> int:
    from . import viz
    from .estimator import PoseEstimator

    frame, segmentation = load_frame_folder(args.frame)
    args.out.mkdir(parents=True, exist_ok=True)
    runner = _NoRunner() if args.match_only else None
    estimator = PoseEstimator(library, config, runner=runner, verbose=args.verbose)
    t0 = time.perf_counter()
    matches = estimator.match(frame, segmentation)
    print(f"{len(segmentation.label_ids)} segments, matched ({config.obj_rep}) in "
          f"{time.perf_counter() - t0:.2f} s")  # fmt: skip
    for m in matches:
        print(f"  segment {m.label:3d}: {describe_match(m)}")
    accepted = [m for m in matches if m.accepted]
    matched = [ObjectPose(m.name, m.pose, m.label, m.score) for m in accepted if m.pose is not None]
    vis = viz.draw_poses(viz.overlay_segments(frame.rgb, segmentation.labels), frame.K, matched,
                         library)  # fmt: skip
    for m in accepted:
        if m.pose is None:  # by look only: its name on its segment
            v, u = np.nonzero(segmentation.mask(m.label))
            viz.put_text(vis, m.name, (int(u.mean()), int(v.mean())), viz.color_of(m.name))
    _imwrite(args.out / "matches.png", vis)

    poses = matched
    if not args.match_only:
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
    window = not args.no_window and _has_display()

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


def describe_match(m) -> str:
    """One line: the segment's best object and scores (by shape, look or both)."""

    def others(match) -> str:
        rest = [f"{n} {v:.2f}" for n, v in sorted(match.scores.items()) if n != match.name]
        return f"; {', '.join(rest)}" if rest else ""

    status = "" if m.accepted else ", rejected"
    if m.pose is None:
        return f"{m.name} looks {m.score:.2f}{status}{others(m)}"
    text = f"{m.name} {m.score:.2f} (fit {m.fitness:.2f}, coverage {m.coverage:.2f}){status}"
    text += others(m)
    if m.image is not None:
        text += f" | looks like {m.image.name} {m.image.score:.2f}{others(m.image)}"
    return text


class _NoRunner:
    """Stands in for FoundationPose when only matching (estimate --match-only)."""


def capture_refs(args, config: PoseConfig, library: ObjectLibrary) -> int:
    from collections import Counter

    from . import viz
    from .camera import RealSense
    from .estimator import PoseEstimator
    from .perception import PerceptionClient
    from .references import capture

    store = library.references
    if store is None:
        print(f"{args.objects} names no 'references' folder to store the views in",
              file=sys.stderr)  # fmt: skip
        return 2
    window = not args.no_window and _has_display()
    camera = RealSense(args.width, args.height, args.fps, args.serial)
    print(f"{camera.name}, {args.width}x{args.height}; objects: {', '.join(library.names)}; "
          f"views go to {store.root}")  # fmt: skip
    estimator = PoseEstimator(library, config, verbose=args.verbose)
    client = PerceptionClient(
        args.perception_python or config.perception.python,
        args.perception_config or config.perception.config,
    )
    if window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    shots, last = 0, -np.inf
    try:
        while not args.shots or shots < args.shots:
            frame = camera.read()
            now = time.perf_counter()
            shoot = (not window and not args.every) or (args.every and now - last >= args.every)
            if window:
                counts = Counter(v.object for v in store.views)
                vis = frame.rgb.copy()
                viz.put_lines(vis, [
                    f"views: {', '.join(f'{n} {counts[n]}' for n in library.names)}",
                    "SPACE shot, q quit",
                ])  # fmt: skip
                cv2.imshow(WINDOW, vis[..., ::-1])
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                shoot = shoot or key == ord(" ")
            if not shoot:
                continue
            last = now
            if shots == 0:
                print("segmenting (the first takes a while)...")
            segmentation = client.segment(frame)
            views = capture(store, frame, segmentation, estimator, config.references)
            shots += 1
            if views:
                posed = [ObjectPose(v.object, v.pose, v.label, v.match_score) for v in views]
                vis = viz.draw_poses(viz.overlay_segments(frame.rgb, segmentation.labels),
                                     frame.K, posed, library)  # fmt: skip
                (store.root / "review").mkdir(exist_ok=True)
                _imwrite(store.root / "review" / f"{views[0].frame:04d}.jpg", vis)
            names = ", ".join(f"{v.object} (segment {v.label})" for v in views) or "none"
            print(f"shot {shots}: {len(segmentation.label_ids)} segments, views: {names}")
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        client.close()
        if window:
            cv2.destroyAllWindows()
    counts = Counter(v.object for v in store.views)
    print(f"{store.root}: {', '.join(f'{n} {counts[n]} views' for n in library.names)}")
    return 0


def build_refs(args, config: PoseConfig) -> int:
    from .objects import _load_mesh, read_objects_yaml
    from .references import rebuild_mesh, write_crops

    entries, store = read_objects_yaml(args.objects)
    if store is None:
        print(f"{args.objects} names no 'references' folder", file=sys.stderr)
        return 2
    by_name = {str(e["name"]): e for e in entries}
    names = args.names or list(by_name)
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        print(f"not in {args.objects}: {unknown}", file=sys.stderr)
        return 2
    cfg = config.appearance
    for name in names:
        count = write_crops(store, name, cfg.crop_size, cfg.context)
        print(f"{name}: {count} views, crops in {store.crops_dir(name)}")
        if args.crops_only or not count:
            continue
        t0 = time.perf_counter()
        mesh = rebuild_mesh(store, name, config.references, args.keep_field)
        size = np.round(mesh.extents * 1000, 1)
        print(f"{name}: rebuilt in {time.perf_counter() - t0:.0f} s, {len(mesh.faces)} faces, "
              f"extents {size} mm -> {store.model_path(name)}")  # fmt: skip
        if "mesh" in by_name[name]:
            cad = _load_mesh(by_name[name]["mesh"], float(by_name[name].get("scale", 1.0)), name)
            there, back = surface_distances(mesh, cad)
            print(f"{name}: CAD extents {np.round(cad.extents * 1000, 1)} mm; rebuilt to CAD "
                  f"mean {there.mean() * 1000:.1f} mm (95% {np.percentile(there, 95) * 1000:.1f}),"
                  f" CAD to rebuilt mean {back.mean() * 1000:.1f} mm "
                  f"(95% {np.percentile(back, 95) * 1000:.1f})")  # fmt: skip
    return 0


def surface_distances(a, b, count: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Distances from points sampled on mesh ``a`` to those on ``b``, and back, m."""
    import trimesh
    from scipy.spatial import cKDTree

    pa, _ = trimesh.sample.sample_surface(a, count, seed=0)
    pb, _ = trimesh.sample.sample_surface(b, count, seed=0)
    return cKDTree(pb).query(pa)[0], cKDTree(pa).query(pb)[0]


def _has_display() -> bool:
    if os.environ.get("DISPLAY"):
        return True
    print("no DISPLAY: running without a window (--no-window)", file=sys.stderr)
    return False


def _replace(config, **changes):
    import dataclasses

    return dataclasses.replace(config, **changes)


def _imwrite(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), np.ascontiguousarray(rgb[..., ::-1]))


if __name__ == "__main__":
    raise SystemExit(main())
