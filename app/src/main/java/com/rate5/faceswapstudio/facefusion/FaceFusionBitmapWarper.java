package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

/**
 * Portable affine face cropper for FaceFusion's five-point templates.
 *
 * It applies the source-to-crop transform returned by FaceLandmarkAlignment,
 * samples destination pixels through the inverse transform, and replicates
 * edge pixels outside the source image. Bilinear interpolation is used as a
 * practical Android implementation; exact OpenCV warpAffine pixel parity is
 * not claimed.
 */
public final class FaceFusionBitmapWarper {
    private FaceFusionBitmapWarper() { }

    public static int[] warpToArgbPixels(
            Bitmap source, float[] landmarksXY, FaceLandmarkAlignment.Template template) {
        return warpToArgbPixels(source, landmarksXY, template, null);
    }

    /** Video overload using caller-owned pixel storage when dimensions match. */
    public static int[] warpToArgbPixels(
            Bitmap source, float[] landmarksXY, FaceLandmarkAlignment.Template template,
            int[] sourcePixelsScratch) {
        return warpToArgbPixels(source, landmarksXY, template, sourcePixelsScratch, null);
    }

    /** Video overload reusing both source-frame and destination-crop pixel storage. */
    public static int[] warpToArgbPixels(
            Bitmap source, float[] landmarksXY, FaceLandmarkAlignment.Template template,
            int[] sourcePixelsScratch, int[] outputPixelsScratch) {
        if (source == null || source.isRecycled()) {
            throw new IllegalArgumentException("A valid source bitmap is required.");
        }
        int sourceWidth = source.getWidth();
        int sourceHeight = source.getHeight();
        int requiredPixels = sourceWidth * sourceHeight;
        int[] sourcePixels = sourcePixelsScratch != null
                && sourcePixelsScratch.length == requiredPixels
                ? sourcePixelsScratch : new int[requiredPixels];
        source.getPixels(sourcePixels, 0, sourceWidth, 0, 0, sourceWidth, sourceHeight);

        double[] matrix = FaceLandmarkAlignment.estimateSimilarityTransformRansac(landmarksXY, template);
        double determinant = matrix[0] * matrix[4] - matrix[1] * matrix[3];
        if (!Double.isFinite(determinant) || Math.abs(determinant) < 1.0e-12) {
            throw new IllegalArgumentException("Face alignment transform is not invertible.");
        }

        int size = template.size;
        int outputCount = size * size;
        int[] output = outputPixelsScratch != null
                && outputPixelsScratch.length == outputCount
                ? outputPixelsScratch : new int[outputCount];
        for (int y = 0; y < size; y++) {
            for (int x = 0; x < size; x++) {
                double dx = x - matrix[2];
                double dy = y - matrix[5];
                double sourceX = (matrix[4] * dx - matrix[1] * dy) / determinant;
                double sourceY = (-matrix[3] * dx + matrix[0] * dy) / determinant;
                output[y * size + x] = sampleBilinear(
                        sourcePixels, sourceWidth, sourceHeight, sourceX, sourceY);
            }
        }
        return output;
    }

    private static int sampleBilinear(
            int[] pixels, int width, int height, double x, double y) {
        // BORDER_REPLICATE: clamp coordinates before calculating neighbors.
        x = Math.max(0.0, Math.min(width - 1.0, x));
        y = Math.max(0.0, Math.min(height - 1.0, y));
        int x0 = (int) Math.floor(x);
        int y0 = (int) Math.floor(y);
        int x1 = Math.min(width - 1, x0 + 1);
        int y1 = Math.min(height - 1, y0 + 1);
        double fx = x - x0;
        double fy = y - y0;

        int p00 = pixels[y0 * width + x0];
        int p10 = pixels[y0 * width + x1];
        int p01 = pixels[y1 * width + x0];
        int p11 = pixels[y1 * width + x1];
        int red = interpolate((p00 >>> 16) & 255, (p10 >>> 16) & 255,
                (p01 >>> 16) & 255, (p11 >>> 16) & 255, fx, fy);
        int green = interpolate((p00 >>> 8) & 255, (p10 >>> 8) & 255,
                (p01 >>> 8) & 255, (p11 >>> 8) & 255, fx, fy);
        int blue = interpolate(p00 & 255, p10 & 255, p01 & 255, p11 & 255, fx, fy);
        return 0xff000000 | (red << 16) | (green << 8) | blue;
    }

    private static int interpolate(
            int c00, int c10, int c01, int c11, double fx, double fy) {
        double top = c00 + (c10 - c00) * fx;
        double bottom = c01 + (c11 - c01) * fx;
        return Math.max(0, Math.min(255, (int) Math.round(top + (bottom - top) * fy)));
    }
}
