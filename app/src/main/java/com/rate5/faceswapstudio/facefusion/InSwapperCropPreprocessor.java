package com.rate5.faceswapstudio.facefusion;

/**
 * Converts a FaceFusion-aligned 128x128 ARGB crop into INSwapper RGB NCHW
 * FLOAT input. The INSwapper model metadata uses mean=0 and stddev=1, so
 * pixel values are scaled to [0,1] without mean subtraction.
 */
public final class InSwapperCropPreprocessor {
    public static final int SIZE = 128;
    private static final int PIXEL_COUNT = SIZE * SIZE;

    private InSwapperCropPreprocessor() { }

    public static float[] prepareTargetNchwRgb(int[] argbPixels) {
        if (argbPixels == null || argbPixels.length != PIXEL_COUNT) {
            throw new IllegalArgumentException("INSwapper crop must contain exactly 128 x 128 pixels.");
        }
        float[] tensor = new float[3 * PIXEL_COUNT];
        for (int i = 0; i < PIXEL_COUNT; i++) {
            int pixel = argbPixels[i];
            tensor[i] = ((pixel >>> 16) & 255) / 255.0f;
            tensor[PIXEL_COUNT + i] = ((pixel >>> 8) & 255) / 255.0f;
            tensor[2 * PIXEL_COUNT + i] = (pixel & 255) / 255.0f;
        }
        return tensor;
    }
}
