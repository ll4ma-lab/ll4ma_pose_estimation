# Lincoln Logs

`log_1.obj` to `log_4.obj`: the four log sizes (1 to 4 notches; 4.13, 11.73, 19.39 and 27.03 cm
long, 1.82 x 1.80 cm across), in meters, x along the log, z up, the origin at the center of the
bounding box.

- `log_1.obj` and `log_2.obj` are our Onshape CAD, from the Hugging Face dataset
  [ll4ma-lab/lincoln-logs](https://huggingface.co/datasets/ll4ma-lab/lincoln-logs) (CC-BY-4.0) at
  commit a3a0e061df, turned into the log's frame and centered by builder's
  `builder.models.log_cad.reference_triangles`.
- `log_3.obj` and `log_4.obj` have no CAD: they're exported from builder's
  `src/builder/level0/poses/meshes.py` with the `[logs]` geometry in its `configs/base.toml`
  (hash d6e8ab70bc), which is measured on the CAD. Its log_1 and log_2 are within 0.3 mm of the
  CAD on average.

To export them again, from builder's checkout (after `uv run python scripts/fetch_log_cad.py`):

```bash
uv run python -c "
from pathlib import Path
import trimesh
from builder.common.config import load_config
from builder.level0.poses.meshes import log_mesh, write_obj
from builder.models.log_cad import reference_triangles
for n in (1, 2):
    mesh = trimesh.Trimesh(**trimesh.triangles.to_kwargs(reference_triangles(n)))
    mesh.merge_vertices()
    mesh.export(f'log_{n}.obj')
for n in (3, 4):
    write_obj(Path(f'log_{n}.obj'), *log_mesh(load_config().logs, n))
"
```

`objects.yaml` lists them with `symmetry: half_turns`: a log looks the same after a half turn
about any of its axes. `logs_1_2.yaml` lists only log_1 and log_2, for a scene without longer
logs: with fewer models there are fewer look-alikes (two logs merged into one mask, or a long dark
bar, can pass for a 3- or 4-notch log).

```bash
uv run ll4ma-pose realsense --objects examples/lincoln_logs/logs_1_2.yaml
```

FoundationPose gets the roll (about the log's axis) of log_3 and log_4 15 to 30 degrees wrong:
its crop spans the whole log, so the notches, all that shows the roll of these near-round logs,
cover only a few pixels. log_1 and log_2 are within a few degrees.
