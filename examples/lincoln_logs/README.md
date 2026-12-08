# Lincoln Logs

`log_1.obj` to `log_4.obj`: the four log sizes (1 to 4 notches; 4.2, 9.9, 15.6 and 21.3 cm long,
1.74 x 1.80 cm across), in meters, x along the log, z up, the origin at the center. They're
exported from builder's `src/builder/level0/poses/meshes.py` with its default `LogGeometry()`
(hash 081c944f83). To export them again, from builder's checkout:

```bash
uv run python -c "
from pathlib import Path
from builder.common.config import LogGeometry
from builder.level0.poses.meshes import log_mesh, write_obj
for n in (1, 2, 3, 4):
    write_obj(Path(f'log_{n}.obj'), *log_mesh(LogGeometry(), n))
"
```

`objects.yaml` lists them with `symmetry: half_turns`: a log looks the same after a half turn
about any of its axes.

```bash
uv run ll4ma-pose realsense --objects examples/lincoln_logs/objects.yaml
```
