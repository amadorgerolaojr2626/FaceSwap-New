package com.rate5.faceswapstudio.facefusion;

/**
 * Converts a low-resolution foreground probability map (for example, a
 * hand/object instance-segmentation output) into a frame-sized soft mask.
 * The model itself must provide the semantic/instance probabilities.
 */
public final class SegmentationMask {
    private SegmentationMask() { }

    /**
     * Bilinearly resamples probabilities to frame dimensions and applies a
     * soft threshold. Input values must be probabilities in [0,1].
     */
    public static float[] resizeProbabilityMap(float[] probabilities,
            int modelWidth, int modelHeight, int frameWidth, int frameHeight,
            float lowThreshold, float highThreshold) {
        if (probabilities == null || modelWidth <= 0 || modelHeight <= 0
                || frameWidth <= 0 || frameHeight <= 0
                || probabilities.length != Math.multiplyExact(modelWidth, modelHeight)
                || !Float.isFinite(lowThreshold) || !Float.isFinite(highThreshold)
                || lowThreshold < 0f || highThreshold > 1f
                || highThreshold <= lowThreshold) {
            throw new IllegalArgumentException("Invalid probability map dimensions or thresholds.");
        }
        for (float p : probabilities) {
            if (!Float.isFinite(p) || p < 0f || p > 1f)
                throw new IllegalArgumentException("Segmentation values must be finite probabilities.");
        }
        float[] output = new float[Math.multiplyExact(frameWidth, frameHeight)];
        for (int y = 0; y < frameHeight; y++) {
            float sy = frameHeight == 1 ? 0f : y * (modelHeight - 1f) / (frameHeight - 1f);
            int y0 = (int) sy, y1 = Math.min(modelHeight - 1, y0 + 1);
            float fy = sy - y0;
            for (int x = 0; x < frameWidth; x++) {
                float sx = frameWidth == 1 ? 0f : x * (modelWidth - 1f) / (frameWidth - 1f);
                int x0 = (int) sx, x1 = Math.min(modelWidth - 1, x0 + 1);
                float fx = sx - x0;
                float a = probabilities[y0 * modelWidth + x0] * (1f - fx)
                        + probabilities[y0 * modelWidth + x1] * fx;
                float b = probabilities[y1 * modelWidth + x0] * (1f - fx)
                        + probabilities[y1 * modelWidth + x1] * fx;
                float p = a * (1f - fy) + b * fy;
                float t = Math.max(0f, Math.min(1f,
                        (p - lowThreshold) / (highThreshold - lowThreshold)));
                output[y * frameWidth + x] = t * t * (3f - 2f * t);
            }
        }
        return output;
    }
}