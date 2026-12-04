# FaceSwap New

A fresh Android project for an on-device video face replacement app.

## Current status

This repository is the clean project foundation. The current APK build is only an app shell: it can select a source face image and a target video, but **it does not perform face replacement yet**. Do not treat a successful build as a working face-swap engine.

## Planned local processing pipeline

1. Load compatible face detector, landmark and identity-swap ONNX models from device storage.
2. Detect and align the source identity and target video faces.
3. Run the swap model per frame and composite the result.
4. Encode the processed frames to MP4 and preserve the original audio.
5. Verify the output visually on a real device before calling the app functional.

All media processing is intended to remain on-device. Model compatibility and model redistribution rights must be checked before bundling any weights.

## Build

The GitHub Actions workflow `.github/workflows/android.yml` builds a debug APK. After a successful run, download the `FaceSwap-New-debug` artifact from the Actions run.

## Important

A compiled APK is not proof that face swapping works. A working release requires a verified model pipeline and a real input/output video test.
