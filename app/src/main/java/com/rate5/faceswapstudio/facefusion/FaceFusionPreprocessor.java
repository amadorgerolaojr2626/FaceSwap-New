package com.rate5.faceswapstudio.facefusion;

/**
 * Tensor conversion helpers matching FaceFusion 3.9.2 model preprocessing.
 * Affine face alignment is deliberately a separate required stage.
 */
public final class FaceFusionPreprocessor {
    public static final int ARC_FACE_SIZE = 112;
    public static final int SWAPPER_SIZE = 128;

    private FaceFusionPreprocessor() { }

    /**
     * Converts an already aligned 112x112 BGR byte crop into ArcFace RGB NCHW
     * float32 values using pixel / 127.5 - 1.
     */
    public static float[] arcFaceBgrToRgbNchw(byte[] bgr) {
        int pixels = ARC_FACE_SIZE * ARC_FACE_SIZE;
        if (bgr == null || bgr.length != pixels * 3) {
            throw new IllegalArgumentException("ArcFace crop must be 112x112 BGR.");
        }
        float[] output = new float[pixels * 3];
        for (int i = 0; i < pixels; i++) {
            int offset = i * 3;
            int blue = bgr[offset] & 0xff;
            int green = bgr[offset + 1] & 0xff;
            int red = bgr[offset + 2] & 0xff;
            output[i] = red / 127.5f - 1.0f;
            output[pixels + i] = green / 127.5f - 1.0f;
            output[pixels * 2 + i] = blue / 127.5f - 1.0f;
        }
        return output;
    }

    /**
     * Converts an already aligned 128x128 BGR byte crop into INSwapper RGB
     * NCHW float32 values using pixel / 255.
     */
    public static float[] inSwapperBgrToRgbNchw(byte[] bgr) {
        int pixels = SWAPPER_SIZE * SWAPPER_SIZE;
        if (bgr == null || bgr.length != pixels * 3) {
            throw new IllegalArgumentException("INSwapper crop must be 128x128 BGR.");
        }
        float[] output = new float[pixels * 3];
        for (int i = 0; i < pixels; i++) {
            int offset = i * 3;
            output[i] = (bgr[offset + 2] & 0xff) / 255.0f;
            output[pixels + i] = (bgr[offset + 1] & 0xff) / 255.0f;
            output[pixels * 2 + i] = (bgr[offset] & 0xff) / 255.0f;
        }
        return output;
    }
}
