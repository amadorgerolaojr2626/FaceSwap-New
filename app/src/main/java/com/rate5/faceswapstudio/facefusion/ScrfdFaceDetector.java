package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Connects Android Bitmap input to FaceFusion's SCRFD preprocessing,
 * ONNX inference, and five-point output decoding.
 *
 * The returned landmarks are in original Bitmap pixel coordinates and use
 * FaceFusion's order: left eye, right eye, nose, left mouth, right mouth.
 */
public final class ScrfdFaceDetector implements AutoCloseable {
    private final int detectorWidth;
    private final int detectorHeight;
    private final ScrfdOnnxRunner runner;

    public ScrfdFaceDetector(String modelPath, int detectorWidth, int detectorHeight)
            throws Exception {
        this.detectorWidth = detectorWidth;
        this.detectorHeight = detectorHeight;
        this.runner = new ScrfdOnnxRunner(modelPath, detectorWidth, detectorHeight);
    }

    public synchronized List<ScrfdOutputDecoder.Detection> detect(
            Bitmap originalBitmap, float scoreThreshold) throws Exception {
        if (originalBitmap == null || originalBitmap.isRecycled()
                || originalBitmap.getWidth() <= 0 || originalBitmap.getHeight() <= 0) {
            throw new IllegalArgumentException("A valid, non-recycled image is required.");
        }

        int originalWidth = originalBitmap.getWidth();
        int originalHeight = originalBitmap.getHeight();
        float scale = Math.min(
                1.0f,
                Math.min((float) detectorWidth / originalWidth,
                        (float) detectorHeight / originalHeight));
        // FaceFusion restrict_frame() truncates scaled dimensions to integer pixels.
        int resizedWidth = Math.max(1, (int) (originalWidth * scale));
        int resizedHeight = Math.max(1, (int) (originalHeight * scale));

        Bitmap resized = originalBitmap;
        boolean ownsResized = false;
        if (resizedWidth != originalWidth || resizedHeight != originalHeight) {
            resized = Bitmap.createScaledBitmap(
                    originalBitmap, resizedWidth, resizedHeight, true);
            ownsResized = resized != originalBitmap;
        }

        try {
            int[] pixels = new int[resizedWidth * resizedHeight];
            resized.getPixels(pixels, 0, resizedWidth,
                    0, 0, resizedWidth, resizedHeight);
            float[] input = ScrfdInputPreprocessor.prepareNchw(
                    pixels, resizedWidth, resizedHeight, detectorWidth, detectorHeight);
            float[][] outputs = runner.run(input);
            return ScrfdOutputDecoder.decode(
                    outputs, originalWidth, originalHeight,
                    detectorWidth, detectorHeight,
                    resizedWidth, resizedHeight, scoreThreshold);
        } finally {
            if (ownsResized && !resized.isRecycled()) {
                resized.recycle();
            }
        }
    }

    @Override
    public void close() throws Exception {
        runner.close();
    }
}
