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
        return compose(target, generatedNchwRgb, sourceToCrop, cropSize,
                featherPixels, null);
    }

    /**
     * Optional target-mouth preservation: restores the original target pixels
     * around the detected nose/mouth landmarks after identity compositing.
     * This retains visible mouth pose and objects held at the lips (for example,
     * food) instead of letting the generated face repaint that region.
     */
    public static Bitmap compose(
            Bitmap target,
            float[] generatedNchwRgb,
            double[] sourceToCrop,
            int cropSize,
            int featherPixels,
            float[] targetLandmarks) {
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
        int[] original = targetLandmarks != null ? base.clone() : null;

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
                // Face-shaped mask: broadest at the cheekbones, tapered at
                // the jaw and chin, and clipped above the neck/shoulders.
                // This prevents the aligned crop's lower corners from painting
                // generated cheek pixels onto the target's shoulders.
                double alpha = faceMaskAlpha(cropX, cropY, cropSize, featherPixels);
                if (alpha <= 0.0) continue;

                int generated = sampleRgb(generatedNchwRgb, cropSize, cropX, cropY);
                int index = y * width + x;
                base[index] = blend(base[index], generated, alpha);
            }
        }

        if (targetLandmarks != null) {
            preserveTargetMouth(base, original, width, height, targetLandmarks);
        }

        Bitmap result = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        result.setPixels(base, 0, width, 0, 0, width, height);
        return result;
    }


    /**
     * Keeps the target's mouth expression and any object crossing the lips.
     * Five-point SCRFD landmarks are only a coarse guide; the soft elliptical
     * region is deliberately conservative and is not semantic segmentation.
     */
    private static void preserveTargetMouth(int[] composed, int[] original,
            int width, int height, float[] landmarks) {
        if (landmarks == null || landmarks.length != 10) return;
        double noseX = landmarks[4], noseY = landmarks[5];
        double leftX = landmarks[6], leftY = landmarks[7];
        double rightX = landmarks[8], rightY = landmarks[9];
        double mouthX = (leftX + rightX) * 0.5;
        double mouthY = (leftY + rightY) * 0.5;
        double mouthWidth = Math.hypot(rightX - leftX, rightY - leftY);
        double vertical = Math.abs(mouthY - noseY);
        if (!Double.isFinite(mouthWidth) || !Double.isFinite(vertical)
                || mouthWidth < 2.0 || vertical < 2.0) return;

        // Include the lips and a modest area immediately around them, while
        // avoiding a broad lower-face patch that would erase the swapped jaw.
        double centerX = mouthX;
        double centerY = mouthY + 0.12 * vertical;
        double radiusX = 0.86 * mouthWidth;
        double radiusY = 0.78 * vertical;
        int x1 = clamp((int) Math.floor(centerX - radiusX - 2), 0, width);
        int y1 = clamp((int) Math.floor(centerY - radiusY - 2), 0, height);
        int x2 = clamp((int) Math.ceil(centerX + radiusX + 2), 0, width);
        int y2 = clamp((int) Math.ceil(centerY + radiusY + 2), 0, height);
        double feather = Math.max(2.0, Math.min(radiusX, radiusY) * 0.18);

        for (int y = y1; y < y2; y++) {
            for (int x = x1; x < x2; x++) {
                double nx = (x - centerX) / radiusX;
                double ny = (y - centerY) / radiusY;
                double radial = Math.sqrt(nx * nx + ny * ny);
                if (radial >= 1.0) continue;
                double edge = (1.0 - radial) * Math.min(radiusX, radiusY);
                double alpha = smoothstep(0.0, feather, edge);
                int index = y * width + x;
                composed[index] = blend(composed[index], original[index], alpha);
            }
        }
    }

    /**
     * Approximate face oval in the 128px INSwapper crop. Half-width is
     * widest across the cheekbones and progressively narrows toward chin.
     * The lower boundary ends at the chin rather than extending into neck
     * and shoulder pixels. Edge feathering keeps the transition soft.
     */
    private static double faceMaskAlpha(double x, double y, int cropSize,
            int featherPixels) {
        if (cropSize <= 0) return 0.0;
        double scale = 128.0 / cropSize;
        double px = x * scale;
        double py = y * scale;
        double center = 63.5;
        // Slightly tighter contour: the previous fixed profile reached too far
        // beyond the aligned cheeks on narrow or angled faces, making the pasted
        // head appear larger than the target. Keep the chin taper and reduce only
        // the lateral cheek/temple reach.
        double[][] profile = {
                {2, 7}, {10, 18}, {24, 31}, {40, 40},
                {58, 43}, {74, 43}, {88, 40}, {100, 34},
                {110, 26}, {118, 16}, {123, 4}, {125, 0}
        };
        if (py <= profile[0][0] || py >= profile[profile.length - 1][0]) {
            return 0.0;
        }
        double halfWidth = profile[profile.length - 1][1];
        for (int i = 0; i < profile.length - 1; i++) {
            if (py >= profile[i][0] && py <= profile[i + 1][0]) {
                double span = profile[i + 1][0] - profile[i][0];
                double t = (py - profile[i][0]) / span;
                halfWidth = profile[i][1]
                        + (profile[i + 1][1] - profile[i][1]) * t;
                break;
            }
        }
        double edge = Math.min(Math.min(px - (center - halfWidth),
                (center + halfWidth) - px), Math.min(py - 2.0, 125.0 - py));
        // Keep only a narrow anti-alias transition. The previous full feather width
        // softened the whole face boundary and made the pasted mask look blurry.
        double feather = Math.max(1.0, featherPixels * scale * 0.55);
        return smoothstep(0.0, feather, edge);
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
