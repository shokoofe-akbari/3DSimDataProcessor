# 3D Simulation Data Processor

Explore how particles move in a simulated three-dimensional space: inspect coordinate frames, visualize trajectories and estimate displacement statistics.

This repository contains an archival Python analysis script, [`AllDataAnalysis.py`](AllDataAnalysis.py), that includes histogram and density-map plotting, mean-squared displacement (MSD), step-size and correlation calculations, clustering and PDF export. It is a useful starting point for examining spatial trajectories, not a validated general-purpose analysis package.

## Requirements

Python 3 with NumPy, Matplotlib, SciPy, Seaborn and scikit-learn:

```bash
python -m pip install numpy matplotlib scipy seaborn scikit-learn
```

## Input format

The current reader accepts a simple text trajectory: a line containing a single nonnegative integer starts a new frame, and the next lines contain the numeric `x y z` coordinates. It reads the first three columns as coordinates, skips nonnumeric lines, and does not check the declared particle count. This is a simplified numeric XYZ-like format, not a parser for all standard XYZ variants with element symbols or atom IDs. Maintain the same particle order and count across frames.

## Try a safe synthetic example

The current script contains a legacy top-level driver with machine-specific input/output paths and two calls to the analysis routine. **Do not import or execute the entire script unchanged.** To exercise the reader and MSD without running that driver, run this snippet from the repository root in Python (or a notebook). It selects only the two function definitions; the input is generated in a temporary directory.

```python
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

source = ast.parse(Path("AllDataAnalysis.py").read_text(encoding="utf-8-sig"))
selected = [
    node for node in source.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {"read_xyz", "calculate_msd"}
]
namespace = {"np": np}
exec(compile(ast.Module(body=selected, type_ignores=[]),
             "selected_functions", "exec"), namespace)

with TemporaryDirectory() as folder:
    trajectory = Path(folder) / "toy.xyz"
    trajectory.write_text("1\n0 0 0\n1\n2 0 0\n1\n3 0 0\n", encoding="utf-8")
    frames = namespace["read_xyz"](trajectory)
    print(namespace["calculate_msd"](frames).tolist())
```

Expected output: `[0.0, 4.0, 9.0]` (squared distance from the initial position for the one particle at each frame). This example verifies only the parser and MSD, not the complete pipeline.

## Scope and known limitations

- The legacy script needs its driver isolated and paths explicitly configured before an end-to-end run. Use a disposable working directory and synthetic inputs during adaptation.
- `calculate_step_sizes` and the time-step histogram slice coordinates as if the first entry were an ID, although the reader returns `(x, y, z)`. The x-coordinate can be omitted from distances. The synthetic trajectory above should have step sizes 2 and 1, but the current implementation returns 0 and 0. Do not rely on these step-size outputs until the representation is corrected.
- Particle identity is determined by row order in many routines. The ID-specific routine assumes a different layout; validate inputs and choose an explicit representation before using it.
- MSD uses the first stored frame as the reference. Time units and coordinate units are supplied by the caller; the code does not infer a physical time interval.
- Density bins count stored positions, not independently sampled observations. Plot axes, bin offsets, repeated output filenames and the current heatmap labels require review before using the exported figures in research.

## License

The repository includes an [MIT license](LICENSE).
