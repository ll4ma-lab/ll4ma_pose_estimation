# ll4ma_pose_estimation

6D poses of the objects you care about, given as CAD models, from
[ll4ma_perception](../ll4ma_perception)'s segmentation, with
[FoundationPose](../FoundationPose) (the ll4ma-lab fork).

1. ll4ma_perception segments the scene: SAM + QuBER masks and a segmented point cloud.
2. Each segment is matched to the CAD model that fits it: batched ICP on the GPU from 24 starting
   orientations, scored by how well the segment fits the model and how much of the model's visible
   surface falls inside the segment's mask. Segments that fit no model are ignored.
3. FoundationPose registers each matched segment from its mask and that model.
4. Live, the objects are tracked from frame to frame, and the scene is segmented again every few
   frames (in the background) to pick up new objects.

ll4ma_perception and FoundationPose need different environments (numpy < 2 vs 2, and
FoundationPose changes global torch state), so they run in separate processes: this package
runs FoundationPose, and starts ll4ma_perception as a worker under its own venv when it needs to
segment live frames.

## Install

Beside `ll4ma_perception/` and `FoundationPose/` in the same folder, both set up as their READMEs
say (FoundationPose with its weights in `weights/`):

```bash
uv sync --extra realsense
```

## Use

```bash
# Live, on a RealSense, with tracking
uv run ll4ma-pose realsense --objects examples/lincoln_logs/objects.yaml

# A frame saved by ll4ma_perception (`ll4ma-perception realsense-demo --save DIR`)
uv run ll4ma-pose estimate --frame DIR/00000 --objects examples/lincoln_logs/objects.yaml --out out/
```

## Objects

A YAML list of CAD models; mesh paths are relative to the file:

```yaml
objects:
  - name: log_2
    mesh: log_2.obj
    scale: 1.0            # mesh units to meters (0.001 for a mesh in mm)
    symmetry: half_turns  # none | half_turns (180 deg about each axis) | a file of 4x4 matrices
```
