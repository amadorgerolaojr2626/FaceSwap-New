package com.rate5.faceswapstudio.facefusion;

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

    public static float[] prepareNchw(
            int[] resizedArgb, int resizedWidth, int resizedHeight,
            int detectorWidth, int detectorHeight) {
        if (resizedArgb == null || resizedWidth <= 0 || resizedHeight <= 0
                || detectorWidth <= 0 || detectorHeight <= 0
                || resizedWidth > detectorWidth || resizedHeight > detectorHeight
                || resizedArgb.length != resizedWidth * resizedHeight) {
            throw new IllegalArgumentException("Invalid SCRFD RGB image or detector dimensions.");
        }

        int planeSize = detectorWidth * detectorHeight;
        float[] tensor = new float[3 * planeSize];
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
        // Remaining padded pixels stay zero, matching FaceFusion's zero padding
        // before normalization? FaceFusion pads with zeros then normalizes the
        // entire tensor, so padded pixels must become -127.5/128.
        for (int y = 0; y < detectorHeight; y++) {
            for (int x = 0; x < detectorWidth; x++) {
                if (x < resizedWidth && y < resizedHeight) continue;
                int pixel = y * detectorWidth + x;
                tensor[pixel] = -127.5f / 128.0f;
                tensor[planeSize + pixel] = -127.5f / 128.0f;
                tensor[2 * planeSize + pixel] = -127.5f / 128.0f;
            }
        }
        return tensor;
    }
}
