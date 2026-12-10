# ll4ma_pose_estimation

6D poses of the objects you care about, given as CAD models, reference images or both, from
[ll4ma_perception](https://github.com/ll4ma-lab/ll4ma_perception)'s segmentation, with
[FoundationPose](https://github.com/ll4ma-lab/FoundationPose/tree/ll4ma) (the ll4ma-lab fork).

![Live on a RealSense D415: four 2-notch Lincoln Logs tracked while they're moved, about 18 fps](docs/demo.gif)

1. ll4ma_perception segments the scene: masks and a segmented point cloud.
2. Each segment is matched to the object it is. By shape (the default), against the CAD
   models: ICP on the GPU from 24 starting orientations per segment and model, all in one batch,
   scored by fit (the share of the segment's points on the model's surface) times coverage (the
   share of the model's camera-facing surface that lands in the segment's mask at the observed
   depth). Segments that fit no model are ignored, and so are segments touching the image's
   edge: cut off, they look shorter than they are. Or by look, or both: see
   [Object representations](#object-representations).
3. FoundationPose registers each matched segment from its mask and the object's mesh. A pose
   must explain its own segment; when a registration slid onto a look-alike next to it, the CAD
   match refined by FoundationPose is used instead.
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
uv sync --extra realsense --extra rebuild  # rebuild: only for build-refs (kaolin, from NVIDIA)
# log_1's and log_2's reference views (private: needs `hf auth login` with an ll4ma-lab account)
uv run hf download ll4ma-lab/lincoln-logs-refs --repo-type dataset --revision f2954f6c0e875f1fe7f11613d479a5c8597def96 \
  --local-dir examples/lincoln_logs/refs
uv run pytest               # the GPU tests need FoundationPose's weights
uv run pytest --run-slow    # also rebuilds a mesh with FoundationPose's neural field (~1 min)
```

Matching by look downloads DINOv2 (`facebook/dinov2-base`, Apache-2.0) from Hugging Face on first
use. The first `build-refs` compiles FoundationPose's neural-field CUDA kernels (~2 min); they need
the Eigen headers (`libeigen3-dev`) and `nvcc`. Both go in `weights/` in this checkout (gitignored;
delete it to clean up); set `LL4MA_POSE_CACHE` to put them elsewhere.

## Use

```bash
# Live, on a RealSense, with tracking
uv run ll4ma-pose realsense --objects examples/lincoln_logs/logs_1_2.yaml

# A frame ll4ma_perception saved (ll4ma-perception realsense-demo --save DIR)
uv run ll4ma-pose estimate --frame DIR/00000 --objects examples/lincoln_logs/logs_1_2.yaml --out out/

# All four log sizes: no reference views for log_3 and log_4, so by their CAD models alone
uv run ll4ma-pose realsense --objects examples/lincoln_logs/objects.yaml --obj_rep cad
```

Live keys: SPACE segments again now, c clears the tracks, q quits. `--save DIR` writes each
frame's poses to `DIR/poses.jsonl` and its picture to `DIR/vis/`. The first segmentation takes
about 15 s (ll4ma_perception warming up); after that, about 0.3 s, in the background.

`estimate` writes `poses.yaml`, `poses.png` and `matches.png` (the matches over the segments),
and prints each segment's scores; `--match-only` skips FoundationPose. Both commands take
`--obj_rep both|cad|image` (default `both`: every object needs its CAD model and reference
crops).

Poses are the object's mesh frame in the camera's (OpenCV axes: x right, y down, z forward), in
meters.

## Objects

A YAML list of objects: their CAD models and/or a folder of reference views. Paths are relative
to the file:

```yaml
references: refs          # optional: reference views (image and both representations)
objects:
  - name: log_2
    mesh: log_2.obj       # the CAD model (optional when there are references)
    scale: 1.0            # mesh units to meters (0.001 for a mesh in mm)
    symmetry: half_turns  # none | half_turns (180 deg about each axis) | a file of 4x4 matrices
```

The meshes must be the objects' real size: matching compares sizes to within about a centimeter.
A bare mesh (no texture or colors) is tinted with its segment's median color for FoundationPose.

## Object representations

`--obj_rep` (or `obj_rep` in the config) says how the objects are
known:

| | which object a segment is | the mesh FoundationPose poses |
|---|---|---|
| `both` (default) | shape and look must accept it **and name the same object** | the CAD model |
| `cad` | its shape: ICP against the CAD models | the CAD model |
| `image` | its look: DINOv2 descriptors of its crop against the reference crops | the mesh rebuilt from the reference views |

`both` drops look-alikes either one alone lets through: a dark bar the length of a log passes
the shape test but doesn't look like wood; two logs merged in one mask look like a log but match
no CAD model's size. `image` registers only (FoundationPose's `refine` mode starts from the CAD
match's pose).

The image representation is FoundationPose's model-free mode: it rebuilds a textured mesh of each
object from RGB-D reference views, which needs each view's object pose. Here those come from the
CAD representation, so the references are captured once with the CAD models; after that, `image`
uses only the views. To make them:

```bash
# 1. Set the objects out in different orientations, then take shots (SPACE; q to stop). Each
#    object the CAD representation poses well becomes a view; move the objects between shots.
#    refs/review/ shows what each shot's views were labeled as.
uv run ll4ma-pose capture-refs --objects examples/lincoln_logs/logs_1_2.yaml

# 2. Each object's crops (to recognize it by) and its mesh, rebuilt by FoundationPose's neural
#    object field (~40 s an object); prints how far the rebuilt mesh is from the CAD model.
#    --crops-only skips the meshes: both needs only the crops, image needs both.
uv run ll4ma-pose build-refs --objects examples/lincoln_logs/logs_1_2.yaml

uv run ll4ma-pose realsense --objects examples/lincoln_logs/logs_1_2.yaml  # both
```

Aim for 10 to 20 views an object, from different sides. The views are stored in the YAML's
`references` folder (see [`references.py`](src/ll4ma_pose_estimation/references.py)); only the
crops and rebuilt meshes are needed to run. Reference folders (`refs/`) are gitignored: keep
them on Hugging Face, as the Lincoln Logs' are.

## Configuration

`--config pose.yaml` overrides any of the defaults in
[`config.py`](src/ll4ma_pose_estimation/config.py) (unknown keys are errors):

```yaml
obj_rep: both          # or cad, or image
matching:
  min_score: 0.7        # fit x coverage a segment needs to be an object
appearance:
  min_similarity: 0.5   # how alike a segment must look to an object's reference crops
foundationpose:
  mode: register        # or refine: start from the CAD match instead of searching
tracking:
  redetect_every: 15    # frames between segmentations
```
