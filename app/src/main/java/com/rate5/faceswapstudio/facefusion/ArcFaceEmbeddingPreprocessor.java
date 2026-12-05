package com.rate5.faceswapstudio.facefusion;

/**
 * Prepares an already aligned 112x112 Android ARGB image for FaceFusion's
 * ArcFace recognizer. FaceFusion converts its OpenCV BGR crop to RGB, scales
 * each channel with value / 127.5 - 1, and transposes HWC to NCHW.
 *
 * The caller remains responsible for producing the aligned crop with the
 * FaceFusion arcface_112_v2 five-point landmark template.
 */
public final class ArcFaceEmbeddingPreprocessor {
    public static final int WIDTH = 112;
    public static final int HEIGHT = 112;
    public static final int CHANNELS = 3;
    private static final int PIXEL_COUNT = WIDTH * HEIGHT;

    private ArcFaceEmbeddingPreprocessor() {
    }

    /**
     * Converts row-major ARGB pixels to normalized RGB NCHW float data.
     * Alpha is ignored, matching FaceFusion's three-channel model input.
     */
    public static float[] prepareNchwRgb(int[] argbPixels) {
        if (argbPixels == null || argbPixels.length != PIXEL_COUNT) {
            throw new IllegalArgumentException("ArcFace crop must contain exactly 112 x 112 pixels.");
        }

        float[] tensor = new float[CHANNELS * PIXEL_COUNT];
        for (int i = 0; i < PIXEL_COUNT; i++) {
            int pixel = argbPixels[i];
            tensor[i] = normalize((pixel >>> 16) & 0xff);
            tensor[PIXEL_COUNT + i] = normalize((pixel >>> 8) & 0xff);
            tensor[2 * PIXEL_COUNT + i] = normalize(pixel & 0xff);
        }
        return tensor;
    }

    /** L2-normalizes the 512-value ArcFace output as FaceFusion does. */
    public static float[] normalizeEmbedding(float[] embedding) {
        if (embedding == null || embedding.length != 512) {
            throw new IllegalArgumentException("ArcFace embedding must contain exactly 512 floats.");
        }
        double squaredNorm = 0.0;
        for (float value : embedding) {
            if (Float.isNaN(value) || Float.isInfinite(value)) {
                throw new IllegalArgumentException("ArcFace embedding contains a non-finite value.");
            }
            squaredNorm += (double) value * value;
        }
        double norm = Math.sqrt(squaredNorm);
        if (norm <= 1.0e-12) {
            throw new IllegalArgumentException("ArcFace embedding norm is zero.");
        }
        float[] normalized = new float[embedding.length];
        for (int i = 0; i < embedding.length; i++) {
            normalized[i] = (float) (embedding[i] / norm);
        }
        return normalized;
    }

    private static float normalize(int channelValue) {
        return channelValue / 127.5f - 1.0f;
    }
}
