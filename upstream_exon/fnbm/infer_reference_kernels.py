#!/usr/bin/env python
"""Run Arush's infer.py with the Triton fast paths switched off.

The same failure train_reference_kernels.py exists for, in the other entry
point. Triton imports cleanly in our venv but dies at driver initialisation:
the first kernel launch JIT-compiles cuda_utils.so with gcc, which needs
Python.h and the CUDA headers his jobs inherit from the
cuda12.1.1-cudnn8.9.0-devel singularity image. Bare metal on Torch has
neither -- python3.12-devel is not installed cluster-side -- so the compile
dies with

    driver.c:9:10: fatal error: Python.h: No such file or directory

Every kernel has a plain-PyTorch reference, selected per module by a
``use_kernels`` class attribute that ``forward`` reads at call time. Setting
it False is his documented escape hatch (models/blocks.py:249) and what
scripts/ablate_clusters.py does.

This matters for correctness, not just for getting a job to run: the training
runs whose predictions we are reproducing ALSO used the reference path
(train_fnbm_v4.sbatch defaults NO_TRITON=1), so inference on the reference
path is the same arithmetic the checkpoint was fitted with.

HIS REPOSITORY IS NOT MODIFIED. Two class attributes are set in the imported
modules, then control passes to his unmodified infer.py.

    python upstream_exon/fnbm/infer_reference_kernels.py <FNBM_REPO> \
        <run_dir> --csv ... --output ...
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    fnbm = Path(sys.argv[1]).resolve()
    passthrough = sys.argv[2:]

    if not (fnbm / "infer.py").exists():
        sys.exit(f"FATAL: {fnbm}/infer.py not found")

    # Python puts THIS script's directory on sys.path, not his checkout, and
    # infer.py resolves its own imports relative to the repo root.
    sys.path.insert(0, str(fnbm))
    os.chdir(fnbm)

    from models.blocks import BasisFilterTransform
    from models.fnbm.interaction_block import BasisInteractionBlock

    BasisFilterTransform.use_kernels = False
    BasisInteractionBlock.use_kernels = False
    print("triton fast paths DISABLED -> forward_reference "
          f"(BasisFilterTransform.use_kernels="
          f"{BasisFilterTransform.use_kernels})", flush=True)

    sys.argv = ["infer.py", *passthrough]
    runpy.run_path(str(fnbm / "infer.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
