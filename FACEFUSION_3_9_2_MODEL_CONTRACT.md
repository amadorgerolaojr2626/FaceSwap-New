# FaceFusion 3.9.2 model contract

This document is tied to upstream FaceFusion commit
`decc6c9d8f8e014878624452c6e8fe208726b4ec`. It is not a generic INSwapper
implementation.

## Selected model path

- Face swapper: `inswapper_128_fp16`
- Face swapper type: `inswapper`
- Face crop template: `arcface_128`
- Face swapper input crop: 128 x 128
- Mean: [0, 0, 0]
- Standard deviation: [1, 1, 1]
- Face recognizer: FaceFusion's `arcface` / `arcface_w600k_r50.onnx`
- Recognizer crop template: `arcface_112_v2`
- Recognizer input: 112 x 112

## Exact preprocessing observed in pinned source

### ArcFace recognition

1. Warp using five landmarks and `arcface_112_v2`.
2. Convert pixel values with `pixel / 127.5 - 1`.
3. Reverse BGR to RGB.
4. Convert HWC to NCHW float32 and add batch dimension.
5. Read the recognizer output as the raw 512-dimensional embedding; also compute its L2-normalized form.

### INSwapper source identity

FaceFusion reads the last initializer in the INSwapper ONNX graph as EMAP.
It computes:

`source = (raw_arcface_embedding @ EMAP) / ||raw_arcface_embedding||`

Then the target embedding is L2-normalized and the source/target embeddings
are balanced using the FaceFusion face-swapper weight mapping:

`balance = lerp(0.35, -0.35, face_swapper_weight)`

`input_source = source * (1 - balance) + normalized_target * balance`

The Android helper `InSwapperEmbedding` implements this arithmetic. It must
receive the EMAP extracted from the exact matching ONNX file. Never substitute
an identity matrix or a GHOST/Simswap converter.

### Target crop and swapper tensor

1. Warp the target face using five landmarks and `arcface_128` to 128 x 128.
2. Convert BGR to RGB, divide by 255, and transpose HWC to NCHW.
3. Feed the two named model inputs, `source` (512-vector) and `target`
   (3x128x128 tensor), as defined by the ONNX graph.
4. Convert the output from NCHW to HWC, clip to [0, 1], convert RGB to BGR,
   and scale to [0, 255].
5. FaceFusion then creates masks and pastes the aligned crop back using the
   inverse affine transform.

## Required before claiming a working swap

- Inspect the ONNX graph input/output names, tensor types and dimensions for
  the actual downloaded FP16 model.
- Confirm whether ONNX Runtime Android CPU execution supports the FP16 graph
  on the target device. If it does not, use the matching full-precision
  `inswapper_128` model from FaceFusion as the same model family, not a
  different swapper.
- Confirm the 512x512 EMAP shape extracted by
  `tools/extract_inswapper_emap.py`.
- Validate preprocessing, output color order, affine alignment and masks
  against FaceFusion 3.9.2 desktop on the same test images.
- Test on the actual Android/MediaTek device before adding video support.

## Upstream source files

- `facefusion/processors/modules/face_swapper/core.py`
- `facefusion/face_recognizer.py`
- `facefusion/face_helper.py`
- `facefusion/model_helper.py`

The upstream FaceFusion source submodule is pinned to the commit stated above.
