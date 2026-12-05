# Optional 2DFAN4 68-point landmark model

FaceSwap Studio can import the FaceFusion 3.9.2 2DFAN4 ONNX landmark model as an optional asset.

- Model filename: `2dfan4.onnx`
- Official FaceFusion asset: https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/2dfan4.onnx
- FaceFusion model metadata identifies the model vendor as breadbread1984 and the model license as MIT (2018).
- Select the downloaded ONNX file with **Install optional 2DFAN4 68-point landmark model** in the app.

The installer validates the ONNX input/output tensor contract before replacing any previously installed copy. This is a compatibility check, not cryptographic provenance verification.

The current integration is deliberately optional and does not yet alter the working INSwapper alignment or paste-back mask. The 68-point predictions must first be checked on-device, especially for profile faces, occlusions, and low-confidence detections. 68-point 2D landmarks improve facial contour information but do not reconstruct true 3D head pose or restore detail lost by a low-resolution swap crop.
