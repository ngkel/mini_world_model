"""Run a one-epoch LeWM smoke-training command."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def main(
) -> None:
    """Execute the smoke training run.

    The command overrides Hydra settings to run one epoch and cap
    each epoch at 150 optimization steps.
    """
    root_dir = Path(__file__).resolve().parents[1]
    cache_dir = os.environ.get("DATASET_CACHE_DIR") or os.environ.get("STABLEWM_HOME")
    if not cache_dir:
        raise ValueError(
            "Set DATASET_CACHE_DIR or STABLEWM_HOME before running smoke training.",
        )
    cmd = [
        "uv",
        "run",
        "python",
        "train.py",
        "training_hyperparam.num_epochs=1",
        "training_hyperparam.max_steps_per_epoch=150",
        f"training_hyperparam.dataset.cache_dir={cache_dir}",
    ]
    subprocess.run(
        cmd,
        cwd=root_dir,
        check=True,
    )


if __name__ == "__main__":
    main()
