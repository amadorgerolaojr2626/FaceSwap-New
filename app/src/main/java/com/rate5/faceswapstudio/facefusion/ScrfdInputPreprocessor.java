package com.rate5.faceswapstudio.facefusion;

import java.util.Arrays;

/**
 * FaceFusion SCRFD detector tensor preparation.
 *
 * The caller supplies an RGB image already resized with the same aspect-ratio
 * policy as FaceFusion's restrict_frame(). This class pads it at the bottom
 * and right with black pixels, converts HWC RGB bytes to NCHW FLOAT, and
 * applies FaceFusion's [-1,1] normalization: (pixel - 127.5) / 128.
 *
 * Resize interpolation is intentionally outside this class: Android Bitmap
 * filtering is not guaranteed to match OpenCV INTER_AREA pixel-for-pixel.
 */
public final class ScrfdInputPreprocessor {
    private ScrfdInputPreprocessor() { }

    /** Allocating compatibility overload for still-image and existing callers. */
    public static float[] prepareNchw(
            int[] resizedArgb, int resizedWidth, int resizedHeight,
            int detectorWidth, int detectorHeight) {
        int tensorLength = Math.multiplyExact(3,
                Math.multiplyExact(detectorWidth, detectorHeight));
        return prepareNchw(resizedArgb, resizedWidth, resizedHeight,
                detectorWidth, detectorHeight, new float[tensorLength]);
    }

    /** Fills a caller-owned tensor so video processing can reuse its storage. */
    public static float[] prepareNchw(
            int[] resizedArgb, int resizedWidth, int resizedHeight,
            int detectorWidth, int detectorHeight, float[] tensor) {
        if (resizedArgb == null || resizedWidth <= 0 || resizedHeight <= 0
                || detectorWidth <= 0 || detectorHeight <= 0
                || resizedWidth > detectorWidth || resizedHeight > detectorHeight
                || resizedArgb.length != Math.multiplyExact(resizedWidth, resizedHeight)
                || tensor == null
                || tensor.length != Math.multiplyExact(3,
                        Math.multiplyExact(detectorWidth, detectorHeight))) {
            throw new IllegalArgumentException("Invalid SCRFD RGB image, tensor buffer, or detector dimensions.");
        }

        int planeSize = Math.multiplyExact(detectorWidth, detectorHeight);
        float normalizedBlack = -127.5f / 128.0f;
        Arrays.fill(tensor, 0, planeSize, normalizedBlack);
        Arrays.fill(tensor, planeSize, 2 * planeSize, normalizedBlack);
        Arrays.fill(tensor, 2 * planeSize, 3 * planeSize, normalizedBlack);

        for (int y = 0; y < resizedHeight; y++) {
            for (int x = 0; x < resizedWidth; x++) {
                int argb = resizedArgb[y * resizedWidth + x];
                int pixel = y * detectorWidth + x;
                float red = (argb >>> 16) & 0xff;
                float green = (argb >>> 8) & 0xff;
                float blue = argb & 0xff;
                tensor[pixel] = (red - 127.5f) / 128.0f;
                tensor[planeSize + pixel] = (green - 127.5f) / 128.0f;
                tensor[2 * planeSize + pixel] = (blue - 127.5f) / 128.0f;
            }
        }
        return tensor;
    }
}
