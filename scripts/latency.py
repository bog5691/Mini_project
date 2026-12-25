"""Parameter count and CPU latency per backbone (SPEC Section 6).

Usage: python scripts/latency.py [--threads 4] [--input-sizes]

Run it on the laptop with other programs closed. PyTorch eager mode, 224 x 224 input,
4-output head. Weights are random, because speed does not depend on them.
Writes reports/latency.csv and .md. With --input-sizes it times the chosen backbone at
160 and 224 pixels instead (E8) and writes reports/e8_latency.csv and .md.
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from uncertainpv.data import PROJECT_ROOT
from uncertainpv.experiments import BACKBONES, config_by_name, select_final
from uncertainpv.models import build_model

IMAGE_SIZE = 224
REPEATS = {1: 60, 32: 12}  # batch size -> timed repeats
WARMUP = 3


@torch.inference_mode()
def time_batches(model: nn.Module, batch_size: int, image_size: int) -> np.ndarray:
    """Milliseconds per forward pass, after a few untimed warm-up passes."""
    batch = torch.randn(batch_size, 1, image_size, image_size)
    times = []
    for _ in range(WARMUP + REPEATS[batch_size]):
        start = time.perf_counter()
        model(batch)
        times.append(1000 * (time.perf_counter() - start))
    return np.array(times[WARMUP:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--input-sizes", action="store_true")
    args = parser.parse_args()
    threads = args.threads
    torch.set_num_threads(threads)

    stem, jobs = "latency", [(backbone, IMAGE_SIZE) for backbone in BACKBONES]
    if args.input_sizes:
        chosen = config_by_name(select_final()["selected"]).backbone
        stem, jobs = "e8_latency", [(chosen, 160), (chosen, IMAGE_SIZE)]

    rows = []
    for backbone, image_size in jobs:
        model = build_model(backbone, "ce", dropout=0.3, pretrained=False).eval()
        row = {
            "backbone": backbone,
            "image_size": image_size,
            "params_millions": sum(p.numel() for p in model.parameters()) / 1e6,
        }
        for batch_size in REPEATS:
            times = time_batches(model, batch_size, image_size)
            row[f"batch{batch_size}_median_ms"] = np.median(times)
            row[f"batch{batch_size}_mean_ms"] = times.mean()
            row[f"batch{batch_size}_std_ms"] = times.std(ddof=1)
        rows.append(row)

    table = pd.DataFrame(rows).assign(
        threads=threads, cpu=platform.processor(), torch=torch.__version__
    )
    table.to_csv(PROJECT_ROOT / "reports" / f"{stem}.csv", index=False)
    markdown = table.to_markdown(index=False, floatfmt=".2f")
    (PROJECT_ROOT / "reports" / f"{stem}.md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
