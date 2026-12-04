# FaceSwap-New

Fresh Android app project based on the upstream FaceFusion source.

## Engine source

The upstream FaceFusion source is pinned as a Git submodule at `FaceFusion/`, version 3.9.2, commit `decc6c9d8f8e014878624452c6e8fe208726b4ec`.

Clone with submodules enabled:

```bash
git clone --recurse-submodules https://github.com/amadorgerolaojr2626/FaceSwap-New.git
```

Upstream: https://github.com/facefusion/facefusion

## App requirements

- Preserve upstream FaceFusion processing features and pipeline.
- Add a consent confirmation before a job can start: “I have permission from everyone whose face appears in this image or video.”
- The confirmation is an acknowledgement, not proof of consent.
- Do not support non-consensual intimate imagery or explicit sexual face-swap generation.

## Android status

FaceFusion is a Python application, not an Android APK. A native Android app needs a compatible Android runtime or a separately engineered Android integration. This repository currently pins the upstream source; it does not yet contain a completed Android app or APK.

## Licensing

Review the upstream OpenRAIL-AS license and each model's individual terms before redistribution or bundling model weights.
