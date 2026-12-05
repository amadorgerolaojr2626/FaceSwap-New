# FaceFusion Android port plan

## Fixed engine decision

- Upstream reference: FaceFusion 3.9.2, commit `decc6c9d8f8e014878624452c6e8fe208726b4ec`.
- Swapper: FaceFusion's `inswapper_128_fp16` model.
- Do not substitute GHOST, SimSwap, or another swapper.
- Android inference target: ONNX Runtime Android, CPU-first for broad ARM64 compatibility.

## Required compatibility work

This is a native Android port of the same model pipeline, not a claim that the desktop Python app can run unchanged as an APK.

1. Inspect the pinned FaceFusion 3.9.2 source for the exact detector, face recognizer, landmark template, crop/warp, normalization, and swapper tensor contracts.
2. Implement matching face detection and five-point landmark handling. (The exact FaceFusion ArcFace 112 v2 and INSwapper 128 templates and a portable least-squares five-point similarity-transform helper are now added. The detector inference boundary and SCRFD five-point output decoder are now implemented; actual model validation and image resizing remain.)
3. Implement the matching ArcFace recognizer and embedding normalization. (Preprocessing and an ONNX inference runner are now present; alignment and validation against the original model remain.)
4. Load the original INSwapper ONNX graph and extract/use its trained EMAP matrix exactly as the upstream implementation does. Never replace it with an identity matrix or an unrelated embedding converter.
5. Match FaceFusion's 128x128 swapper input preprocessing and output interpretation.
6. Port mask generation, inverse affine warp, blending, and face selection.
7. Validate still images against FaceFusion 3.9.2 desktop outputs before adding video.
8. Add video frame processing and audio-preserving MP4 export only after still-image tests pass.

## Implemented foundation pieces\n\n- INSwapper ONNX inference runner with tensor signature checks.\n- FaceFusion-style source embedding projection/balancing helper.\n- ONNX final-initializer reader for the expected 512x512 EMAP shape (actual model provenance still needs verification).\n- ArcFace 112x112 RGB/NCHW preprocessing and 512-D L2 normalization.\n- ArcFace ONNX inference runner for the expected `input` `[1,3,112,112]` and `[1,512]` output signature.\n- Five-point alignment transform helper with FaceFusion's `arcface_112_v2` and `arcface_128` template coordinates. This geometry helper is not pixel-identical to OpenCV's RANSAC/warp implementation.\n- Unit tests have been added for preprocessing, embedding math, and initializer parsing, but have not yet been executed in an Android/Gradle build.\n\n## Model files and licensing

Model weights are not committed to this repository. Verify each model's origin, hash, and license before downloading, bundling, or distributing it. FaceFusion's framework license does not automatically grant redistribution rights for every model asset. INSwapper/InsightFace assets are marked non-commercial in the upstream model metadata; review the actual terms before any distribution or commercial use.

## Privacy

The initial Android manifest intentionally declares no INTERNET permission. The first version should use local media and local inference only. Do not add network access or upload media as a shortcut for inference.

## Safety

Require users to have permission from everyone depicted. Do not build features for non-consensual intimate imagery or explicit sexual face swaps. A consent checkbox is only an acknowledgement and cannot prove consent.

## Current status

The repository contains the Android app shell, ONNX Runtime dependency, INSwapper inference boundary, EMAP extraction/preparation helpers, and ArcFace preprocessing/inference boundary. SCRFD input preprocessing, ONNX inference, and five-point output decoding are now present as separate components; they are not yet wired into a complete image-processing flow. A portable landmark transform helper, crop inference pipeline, inverse warp, and basic soft-edge compositing path now exist. Actual model files are still needed to verify graph signatures and outputs. The new path has not been built or tested on an Android device, so a working end-to-end swap is not yet verified.


## SCRFD detector decoding foundation

- Added `ScrfdOutputDecoder.java` for FaceFusion's SCRFD output convention: three score maps (strides 8/16/32), then three box-distance maps, then three five-point landmark-distance maps.
- Anchor traversal follows FaceFusion's `create_static_anchors` ordering; decoded coordinates are scaled back from the resized detector frame.
- Added unit tests for output ordering, coordinate decoding, and malformed tensor lengths.
- Added SCRFD input preparation: RGB-to-NCHW, bottom/right padding, and FaceFusion [-1,1] normalization. The caller must supply an aspect-ratio-preserving resized frame; Android resize interpolation has not been proven pixel-identical to OpenCV INTER_AREA.
- Added an ONNX Runtime runner that checks the fixed input tensor and nine FLOAT outputs, then flattens outputs in graph order. It validates each output element count against the FaceFusion stride/anchor layout. The decoder maps coordinates to original-frame dimensions.
- Added `ScrfdFaceDetector.java` to connect an Android `Bitmap` to aspect-ratio-preserving resize, input preparation, ONNX inference, and five-point detections. It returns landmarks in original image pixel coordinates.
- Added `FaceFusionBitmapWarper.java` to create five-point aligned 112x112 or 128x128 crops with replicated borders. It uses a portable similarity transform and bilinear sampling; it is not pixel-identical to OpenCV's RANSAC affine estimation/warp implementation.
- Added `InSwapperCropPreprocessor.java` for the aligned RGB 128x128 NCHW [0,1] target tensor. The existing ArcFace preprocessor handles aligned 112x112 RGB NCHW [-1,1].
- Added `FaceFusionInSwapperPipeline.java`: given explicit source/target SCRFD detections, it aligns both faces, runs ArcFace on both, projects/balances the source embedding using the supplied EMAP, prepares the target crop, and runs INSwapper. It returns the generated crop only; inverse warp, masks, and compositing are not implemented.
- Android's filtered bitmap resize is an approximation of FaceFusion's OpenCV `INTER_AREA`; pixel-level equivalence is not claimed. EXIF orientation should be normalized before calling the detector.
- No model weights were downloaded or bundled. Actual graph output order/shapes still need to be checked against the exact SCRFD asset, and this code has not been built or run on-device.
- The source repository identifies SCRFD as InsightFace, non-commercial. Check the exact model asset license and terms before distributing an app that includes it.


## Still-image inverse warp and compositing

- Added `FaceFusionPasteBack.java`. It interprets the INSwapper result as RGB NCHW [0,1], converts it to RGB pixels, maps the generated crop back through the inverse five-point affine transform, clips work to the affected target-image rectangle, and alpha blends it into a copy of the target bitmap.
- The initial mask is a soft feathered rectangular crop-edge mask. This avoids a hard square edge but is only a basic fallback; FaceFusion's configurable box/occlusion/region mask stack and exact OpenCV blur behavior are not yet ported.
- Added `swapSelectedTargetFaceAndComposite` to the still-image pipeline. It runs the existing source/target embedding and INSwapper stages, then composites the result onto the target bitmap using the target's 128 template transform.
- This is a first still-image compositing path, not yet an app-ready workflow. No real model assets have been validated, no Android build or device test has run, and no visual parity test against FaceFusion desktop has been performed.
- The Android implementation uses Java bilinear sampling and a soft edge mask; do not expect pixel-identical results to FaceFusion's OpenCV warp and mask processing.


## Android image selection UI

- Replaced the one-model-at-a-time inspection-only landing screen with source and target image selection using Android's document picker (`ACTION_OPEN_DOCUMENT`, `image/*`). The selected URI read permission is persisted when the provider supports it.
- Added downsampled image previews (maximum edge 960 px) to avoid decoding full-resolution images just for the selection screen.
- The consent acknowledgement gates both image-picker buttons. The UI explicitly explains that the acknowledgement is not proof of consent.
- The Detect faces button is intentionally disabled. The screen does not fabricate detections or claim a swap is ready: model asset loading, SCRFD inference, face selection UI, and wiring selected image URIs into the on-device pipeline remain to be completed.
- The image selection stage itself uses Android's document picker and does not require broad media-library permission or internet access.


## Local model installation and validation UI

- Added `ModelAssetStore.java` to import three separate user-selected ONNX files into the app's private storage: SCRFD detector, ArcFace recognizer, and INSwapper 128.
- Each import is copied to a temporary file, opened with ONNX Runtime, checked against the expected tensor contract, SHA-256 hashed, and only then moved into the private model directory. A failed validation does not replace the previous installed model.
- SCRFD import currently validates the FaceFusion 640x640 input and nine output tensor element counts; ArcFace validates its 112x112 input and 512-D output; INSwapper validates source/target/output tensors and extracts the expected 512x512 final initializer used as EMAP.
- Added three model-import buttons to the Android screen. The app does not automatically download weights or upload them. The installed SHA-256 is shown after a successful compatibility check.
- A matching tensor signature and SHA-256 fingerprint do not prove the file is authentic, safe, or from the official publisher. Users must obtain model assets from trusted sources and check each asset's license.
- The upstream FaceFusion model metadata marks INSwapper 128 and its FP16 variant as InsightFace / Non-Commercial. This is a material restriction; do not distribute or use these weights commercially without appropriate permission. The upstream project and model weights have separate terms.
- The Detect faces button remains disabled until the installed assets are loaded into the actual still-image flow, face detection is displayed for user selection, and on-device validation is completed.


## Connected still-image workflow (first integration pass)

- The Android screen now imports three local model files separately: SCRFD detector, ArcFace recognizer, and the pinned INSwapper 128 FP16 asset. Imports are copied to private app storage only after ONNX signature checks and SHA-256 calculation.
- The Detect faces action now loads source and target images with a 1600-pixel maximum edge, runs the installed SCRFD model at 640x640, and presents the returned face detections for separate manual source and target selection.
- The Swap selected faces action now loads ArcFace and INSwapper with ONNX Runtime, extracts EMAP from the installed INSwapper graph, runs the still-image pipeline, and previews the composite result.
- Added Save result image using Android's document creation picker and PNG encoding. No internet permission or remote inference was added.
- Image processing currently uses downsampled working copies capped at 1600 px on the longest edge to reduce Android memory pressure. This is a quality/memory trade-off and is not full-resolution processing.
- The current integration is experimental: SCRFD model output ordering, model graph signatures, EMAP extraction, affine alignment, generated output ranges, and actual device performance still require real asset/device validation. No claim of FaceFusion desktop parity or 90–95% accuracy is made.
- The SCRFD decoder currently does not apply a separate non-maximum-suppression stage; if the chosen detector emits overlapping duplicate boxes, face-choice entries may include duplicates and this must be addressed after testing the exact official asset.
- A GitHub Actions Android build/test workflow is already present in the repository. The latest run triggered by the current code changes is being checked; until it completes, build status is not confirmed.


## SCRFD input-name compatibility update

- The Android SCRFD runner now accepts the graph's actual single input tensor name instead of hard-coding `input`.
- It still requires one FLOAT tensor with shape `[1, 3, 640, 640]`, and inference uses that exact graph-declared name. This accommodates valid SCRFD exports whose input is named differently without weakening the tensor-shape check.
- The user's `det_10g.onnx` has not yet been re-imported on-device after this change; the model's output tensor contract still needs runtime validation.
