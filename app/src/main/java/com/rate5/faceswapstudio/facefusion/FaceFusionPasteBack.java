package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

/**
 * Converts FaceFusion INSwapper RGB NCHW output to an image and pastes it back
 * through the inverse five-point alignment transform.
 *
 * Uses a soft elliptical face mask instead of a rectangular crop mask,
 * reducing visible square edges around the forehead, cheeks, temples and jaw.
 * This is a portable fallback, not FaceFusion's full occlusion-aware mask stack.
 */
public final class FaceFusionPasteBack {
    private FaceFusionPasteBack() { }

    public static Bitmap compose(
            Bitmap target,
            float[] generatedNchwRgb,
            double[] sourceToCrop,
            int cropSize,
            int featherPixels) {
        if (target == null || target.isRecycled()) {
            throw new IllegalArgumentException("A valid target bitmap is required.");
        }
        if (generatedNchwRgb == null || generatedNchwRgb.length != 3 * cropSize * cropSize) {
            throw new IllegalArgumentException("Generated crop must be RGB NCHW with three crop-sized planes.");
        }
        if (sourceToCrop == null || sourceToCrop.length != 6 || cropSize <= 0) {
            throw new IllegalArgumentException("A six-value affine transform and positive crop size are required.");
        }
        if (featherPixels < 1 || featherPixels * 2 >= cropSize) {
            throw new IllegalArgumentException("Feather width must be between 1 and half the crop size.");
        }

        double a = sourceToCrop[0], b = sourceToCrop[1], tx = sourceToCrop[2];
        double c = sourceToCrop[3], d = sourceToCrop[4], ty = sourceToCrop[5];
        double determinant = a * d - b * c;
        if (!Double.isFinite(determinant) || Math.abs(determinant) < 1.0e-12) {
            throw new IllegalArgumentException("Affine transform is not invertible.");
        }

        int width = target.getWidth();
        int height = target.getHeight();
        int[] base = new int[width * height];
        target.getPixels(base, 0, width, 0, 0, width, height);

        // Inverse-transform crop corners to find the smallest affected target region.
        double[][] corners = {
                inverse(0, 0, a, b, c, d, tx, ty, determinant),
                inverse(cropSize, 0, a, b, c, d, tx, ty, determinant),
                inverse(0, cropSize, a, b, c, d, tx, ty, determinant),
                inverse(cropSize, cropSize, a, b, c, d, tx, ty, determinant)
        };
        double minX = Double.POSITIVE_INFINITY, minY = Double.POSITIVE_INFINITY;
        double maxX = Double.NEGATIVE_INFINITY, maxY = Double.NEGATIVE_INFINITY;
        for (double[] point : corners) {
            minX = Math.min(minX, point[0]); minY = Math.min(minY, point[1]);
            maxX = Math.max(maxX, point[0]); maxY = Math.max(maxY, point[1]);
        }
        int x1 = clamp((int) Math.floor(minX), 0, width);
        int y1 = clamp((int) Math.floor(minY), 0, height);
        int x2 = clamp((int) Math.ceil(maxX), 0, width);
        int y2 = clamp((int) Math.ceil(maxY), 0, height);

        for (int y = y1; y < y2; y++) {
            for (int x = x1; x < x2; x++) {
                double cropX = a * x + b * y + tx;
                double cropY = c * x + d * y + ty;
                if (cropX < 0 || cropY < 0 || cropX >= cropSize || cropY >= cropSize) {
                    continue;
                }
                // Elliptical mask follows the overall face shape. A rectangular
                // mask also pastes background from the aligned crop, producing
                // visible patches around the hairline, cheeks and jaw.
                double centerX = (cropSize - 1.0) * 0.5;
                double centerY = (cropSize - 1.0) * 0.5;
                double radiusX = cropSize * 0.485;
                double radiusY = cropSize * 0.485;
                double nx = (cropX - centerX) / radiusX;
                double ny = (cropY - centerY) / radiusY;
                double radial = Math.sqrt(nx * nx + ny * ny);
                if (radial >= 1.0) continue;

                // Convert normalized ellipse distance to an approximate pixel
                // distance so feather width behaves consistently on both axes.
                double edge = (1.0 - radial) * Math.min(radiusX, radiusY);
                double alpha = smoothstep(0.0, featherPixels, edge);
                if (alpha <= 0.0) continue;

                int generated = sampleRgb(generatedNchwRgb, cropSize, cropX, cropY);
                int index = y * width + x;
                base[index] = blend(base[index], generated, alpha);
            }
        }

        Bitmap result = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        result.setPixels(base, 0, width, 0, 0, width, height);
        return result;
    }

    /** FaceFusion model output is [1,3,H,W] RGB with values expected in [0,1]. */
    private static int sampleRgb(float[] chw, int size, double x, double y) {
        int x0 = clamp((int) Math.floor(x), 0, size - 1);
        int y0 = clamp((int) Math.floor(y), 0, size - 1);
        int x1 = Math.min(size - 1, x0 + 1);
        int y1 = Math.min(size - 1, y0 + 1);
        double fx = x - x0, fy = y - y0;
        int plane = size * size;
        int r = channel(chw, 0, plane, x0, y0, x1, y1, size, fx, fy);
        int g = channel(chw, plane, plane, x0, y0, x1, y1, size, fx, fy);
        int b = channel(chw, 2 * plane, plane, x0, y0, x1, y1, size, fx, fy);
        return 0xff000000 | (r << 16) | (g << 8) | b;
    }

    private static int channel(float[] data, int offset, int plane,
            int x0, int y0, int x1, int y1, int size, double fx, double fy) {
        double p00 = unit(data[offset + y0 * size + x0]);
        double p10 = unit(data[offset + y0 * size + x1]);
        double p01 = unit(data[offset + y1 * size + x0]);
        double p11 = unit(data[offset + y1 * size + x1]);
        double top = p00 + (p10 - p00) * fx;
        double bottom = p01 + (p11 - p01) * fx;
        return clamp((int) Math.round((top + (bottom - top) * fy) * 255.0), 0, 255);
    }

    private static double unit(float value) {
        if (!Float.isFinite(value)) throw new IllegalArgumentException("Model output contains a non-finite value.");
        return Math.max(0.0, Math.min(1.0, value));
    }

    private static double[] inverse(double x, double y,
            double a, double b, double c, double d,
            double tx, double ty, double determinant) {
        double px = x - tx, py = y - ty;
        return new double[] {
                (d * px - b * py) / determinant,
                (-c * px + a * py) / determinant
        };
    }

    private static int blend(int original, int generated, double alpha) {
        int r = mix((original >>> 16) & 255, (generated >>> 16) & 255, alpha);
        int g = mix((original >>> 8) & 255, (generated >>> 8) & 255, alpha);
        int b = mix(original & 255, generated & 255, alpha);
        return 0xff000000 | (r << 16) | (g << 8) | b;
    }

    private static int mix(int from, int to, double alpha) {
        return clamp((int) Math.round(from + (to - from) * alpha), 0, 255);
    }

    private static double smoothstep(double low, double high, double value) {
        double t = Math.max(0.0, Math.min(1.0, (value - low) / (high - low)));
        return t * t * (3.0 - 2.0 * t);
    }

    private static int clamp(int value, int low, int high) {
        return Math.max(low, Math.min(high, value));
    }
}
