# FaceSwap New

A fresh Android project for an on-device video face-replacement app.

## Current build status

Version 0.3.0 adds separate import slots for:
- SCRFD face detector ONNX
- ArcFace identity recognizer ONNX
- ReSwapper / INSwapper-family swapper ONNX
- Optional `emap.npy` associated with compatible swapper models

The app copies imported model files into its private on-device storage and displays each ONNX model's input and output tensor metadata. It checks the NumPy file signature for `emap.npy`.

**This is still a model-import and compatibility-inspection build, not a working face-swap engine.** Importing models successfully does not prove that their preprocessing, tensor shapes, landmark conventions, identity embedding, or output format are compatible.

## Next engineering stage

1. Verify the imported model metadata against one known compatible detector/recognizer/swapper pipeline.
2. Implement image preprocessing, face detection, landmark alignment and source identity embedding.
3. Run swap inference per decoded video frame and composite the face output.
4. Encode the processed frames to MP4 and preserve original audio.
5. Test an actual input/output video on a physical Android device before calling the app functional.

All media and model processing is intended to remain on-device. Model redistribution rights must be checked before bundling any model weights.

## Build

The GitHub Actions workflow `.github/workflows/android.yml` builds a debug APK. Download the `FaceSwap-New-debug` artifact from a successful Actions run.

## Important

A successful APK build or ONNX model load is not proof that face swapping works. A working release requires verified model compatibility and a real video output test.
