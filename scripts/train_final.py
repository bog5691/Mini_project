"""Train the final ensemble for the app (SPEC Section 15). Needs a GPU.

Usage: python scripts/train_final.py

Same settings as the experiment with the best validation QWK in Stage B, on the split
results/splits/final.json (70 % train, 10 % val, 10 % calib, 10 % test). Finished models
are skipped. Output: results/runs/final/member<M>/. Next: scripts/export_bundle.py.
"""

from __future__ import annotations

from dataclasses import replace

from uncertainpv.data import FINAL_SPLIT, load_elpv, load_split
from uncertainpv.experiments import (
    ENSEMBLE_SIZE,
    config_by_name,
    final_run_dir,
    select_final,
)
from uncertainpv.train import run_fold


def main() -> None:
    name = select_final()["selected"]
    config = replace(config_by_name(name), name="final", seeds=[0], folds=[0])
    print(f"Final model: {ENSEMBLE_SIZE} x {name}")
    data = load_elpv()
    split = load_split(FINAL_SPLIT, len(data))
    for member in range(ENSEMBLE_SIZE):
        out_dir = final_run_dir(member)
        if (out_dir / "metrics.json").exists():
            print(f"member {member}: already finished, skipped")
            continue
        print(f"member {member}: training", flush=True)
        result = run_fold(
            config, data, split, 0, 0, out_dir, train_seed=member, save_weights=True
        )
        print(f"member {member}: done in {result['seconds']:.0f} s on {result['device']}")


if __name__ == "__main__":
    main()
