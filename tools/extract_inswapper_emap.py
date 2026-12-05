#!/usr/bin/env python3
"""Extract the final ONNX initializer used as INSwapper EMAP by FaceFusion 3.9.2.

This script does not download or redistribute model weights. Run it locally
against the user's own licensed inswapper_128_fp16.onnx file.

Usage:
  python tools/extract_inswapper_emap.py /path/to/inswapper_128_fp16.onnx app/src/main/assets/inswapper_emap.f32

Requires:
  pip install onnx numpy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    model = onnx.load(str(args.model), load_external_data=True)
    if not model.graph.initializer:
        raise SystemExit("The ONNX graph contains no initializers.")

    # FaceFusion 3.9.2 model_helper.get_static_model_initializer()
    # returns numpy_helper.to_array(model.graph.initializer[-1]).
    initializer = model.graph.initializer[-1]
    emap = np.asarray(numpy_helper.to_array(initializer), dtype=np.float32)

    if emap.shape != (512, 512):
        raise SystemExit(
            f"Unexpected final initializer shape {emap.shape}; expected (512, 512). "
            "Do not use this file with the Android embedding code."
        )

    if not np.isfinite(emap).all():
        raise SystemExit("The extracted EMAP contains non-finite values.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    emap.astype("<f4", copy=False).tofile(args.output)
    print(f"Extracted initializer '{initializer.name}' with shape {emap.shape}")
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, little-endian float32)")


if __name__ == "__main__":
    main()
