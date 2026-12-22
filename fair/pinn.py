"""Run the two integral PINNs on the same files as LS and WENDy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from topological_validation.inference.devices import DEVICE_CHOICES, device_name, resolve_device
from topological_validation.inference.integral import HillField, fit_integral
from topological_validation.model import Edge, RegulatoryModel

from .design import digest, read_inputs, save_json


def fit(path, device="auto"):
    device = resolve_device(device)
    sha = digest(path / "input/manifest.json")
    output = path / "PINN.json"
    if output.exists():
        if json.loads(output.read_text())["sha256"] != sha:
            raise ValueError("Stale PINN output")
        return
    m, t, x, starts = read_inputs(path / "input")
    model = RegulatoryModel(tuple(m["state_names"]), tuple(Edge(**edge) for edge in m["edges"]),
                            tuple(tuple(tuple(f) for f in node) for node in m["logic"]), "")
    field = HillField(model, m["gamma"], m["hill_exponent"], device=device)
    large = model.node_count > 3
    batch = 1 if device.type != "cuda" or large else 8
    chunk = 2 if large and device.type != "cuda" else 4 if large else len(x)
    start = perf_counter()
    result = fit_integral(field, t, x, starts, batch=batch, chunk=chunk)
    seconds = perf_counter() - start
    result.update(sha256=sha, seconds=seconds, device=str(device), torch=torch.__version__,
                  dtype=str(field.gamma.dtype), linear_dtype="torch.float64",
                  batch=batch, chunk=chunk, gpu=device_name(device) if device.type != "cpu" else None)
    save_json(output, result)
    print(path.name, "PINN", round(seconds, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    device = resolve_device(args.device)
    for folder in args.cases:
        fit(folder, device)
