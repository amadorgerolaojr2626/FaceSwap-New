# FaceSwap Studio

Android-first, offline-by-default face-swap app foundation using the **same FaceFusion engine/model family**, not a replacement model.

## Fixed engine reference

- Upstream: [FaceFusion](https://github.com/facefusion/facefusion)
- Version: **3.9.2**
- Pinned source commit: `decc6c9d8f8e014878624452c6e8fe208726b4ec`
- Intended swapper: **`inswapper_128_fp16`**
- Android inference runtime: ONNX Runtime Android (CPU-first)

The FaceFusion source is retained as a Git submodule at `FaceFusion/`. Clone with submodules enabled:

```bash
git clone --recurse-submodules https://github.com/amadorgerolaojr2626/FaceSwap-New.git
```

## Current Android status

This branch adds the initial native Android project shell, consent acknowledgement screen, and ONNX Runtime dependency. It is **not yet a working face-swap APK**. The detector, ArcFace recognition, INSwapper preprocessing/EMAP matrix, masks, alignment, and compositing still need to be ported and validated against the pinned FaceFusion version.

See [FACEFUSION_ANDROID_PORT.md](FACEFUSION_ANDROID_PORT.md) for the exact implementation plan.

## Safety and privacy

- Use only media featuring people who have given permission.
- Do not use this app for non-consensual intimate imagery or explicit sexual face swaps.
- The consent checkbox is an acknowledgement, not proof of consent.
- The initial app manifest has no INTERNET permission; local inference is the design goal. Build-time dependency downloads are separate from app runtime behavior.

## Licensing

FaceFusion's framework license and each model's license are separate. The INSwapper/InsightFace assets are marked non-commercial in upstream model metadata. Review the actual licenses before bundling, redistributing, or using the models commercially.
