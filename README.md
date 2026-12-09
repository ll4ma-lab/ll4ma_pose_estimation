# ll4ma_pose_estimation

6D poses of the objects you care about, given as CAD models, from
[ll4ma_perception](https://github.com/ll4ma-lab/ll4ma_perception)'s segmentation, with
[FoundationPose](https://github.com/ll4ma-lab/FoundationPose/tree/ll4ma) (the ll4ma-lab fork).

1. ll4ma_perception segments the scene: masks and a segmented point cloud.
2. Each segment is matched to the CAD model that fits it: ICP on the GPU from 24 starting
   orientations per segment and model, all in one batch, scored by fit (the share of the segment's
   points on the model's surface) times coverage (the share of the model's camera-facing surface
   that lands in the segment's mask at the observed depth). Segments that fit no model are
   ignored, and so are segments touching the image's edge: cut off, they look shorter than they
   are.
3. FoundationPose registers each matched segment from its mask. A pose must explain its own
   segment; when a registration slid onto a look-alike next to it, the CAD match refined by
   FoundationPose is used instead.
4. Live, the objects are tracked frame to frame (FoundationPose's refiner, one batch per model),
   checked against the depth each frame, and the scene is segmented again every few frames in the
   background: new objects are added, and tracks the segmentation no longer confirms are dropped.

ll4ma_perception and FoundationPose need different environments (numpy < 2 vs 2, and
FoundationPose changes global torch state), so they run in separate processes: this package runs
FoundationPose, and starts ll4ma_perception as a worker under its own venv to segment live frames.

## Install

This repo goes in one folder next to ll4ma_perception (with the forks it installs from) and the lab's
FoundationPose fork. It finds them by relative path (`../FoundationPose`,
`../ll4ma_perception/.venv`). **Use the `ll4ma` branch of every fork.** Their default branches only
track upstream.

```
perception_stack/
  ll4ma_pose_estimation/    this repo
  ll4ma_perception/         git@github.com:ll4ma-lab/ll4ma_perception.git
  QuBER/                    git@github.com:ll4ma-lab/QuBER.git                 (branch ll4ma)
  Fast-FoundationStereo/    git@github.com:ll4ma-lab/Fast-FoundationStereo.git (branch ll4ma)
  FoundationPose/           git@github.com:ll4ma-lab/FoundationPose.git        (branch ll4ma)
```

```bash
mkdir perception_stack && cd perception_stack
git clone git@github.com:ll4ma-lab/ll4ma_pose_estimation.git
git clone git@github.com:ll4ma-lab/ll4ma_perception.git
git clone -b ll4ma git@github.com:ll4ma-lab/QuBER.git
git clone -b ll4ma git@github.com:ll4ma-lab/Fast-FoundationStereo.git
git clone -b ll4ma git@github.com:ll4ma-lab/FoundationPose.git
```

Set up ll4ma_perception and FoundationPose as their READMEs say: `uv sync` in each, and their weights
from the lab's Hugging Face repos (FoundationPose's go in its `weights/`). Then:

```bash
cd ll4ma_pose_estimation
uv sync --extra realsense
uv run pytest  # the GPU tests need FoundationPose's weights
```

## Use

```bash
# Live, on a RealSense, with tracking
uv run ll4ma-pose realsense --objects examples/lincoln_logs/objects.yaml

# A frame ll4ma_perception saved (ll4ma-perception realsense-demo --save DIR)
uv run ll4ma-pose estimate --frame DIR/00000 --objects examples/lincoln_logs/objects.yaml --out out/
```

Live keys: SPACE segments again now, c clears the tracks, q quits. `--save DIR` writes each
frame's poses to `DIR/poses.jsonl` and its picture to `DIR/vis/`. The first segmentation takes
about 15 s (ll4ma_perception warming up); after that, about 0.3 s, in the background.

`estimate` writes `poses.yaml`, `poses.png` and `matches.png` (the CAD matches over the segments),
and prints each segment's scores; `--match-only` skips FoundationPose.

Poses are the object's mesh frame in the camera's (OpenCV axes: x right, y down, z forward), in
meters.

## Objects

A YAML list of CAD models; mesh paths are relative to the file:

```yaml
objects:
  - name: log_2
    mesh: log_2.obj
    scale: 1.0            # mesh units to meters (0.001 for a mesh in mm)
    symmetry: half_turns  # none | half_turns (180 deg about each axis) | a file of 4x4 matrices
```

The meshes must be the objects' real size: matching compares sizes to within about a centimeter.
A bare mesh (no texture or colors) is tinted with its segment's median color for FoundationPose.

## Configuration

`--config pose.yaml` overrides any of the defaults in
[`config.py`](src/ll4ma_pose_estimation/config.py) (unknown keys are errors):

```yaml
matching:
  min_score: 0.7        # fit x coverage a segment needs to be an object
foundationpose:
  mode: register        # or refine: start from the CAD match instead of searching
tracking:
  redetect_every: 15    # frames between segmentations
```
