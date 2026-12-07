package com.rate5.faceswapstudio.facefusion;

/**
 * Builds a soft preservation region from the complete MediaPipe outer-lip
 * contour. It protects the visible lips and everything enclosed by them
 * (including teeth, gums, and visible tongue) rather than a four-point oval.
 *
 * The optional video extension adds a conservative lower-mouth region for a
 * tongue protruding just beyond the lip contour. It is not a tongue semantic
 * segmentation model; a dedicated model is still needed for long protrusions.
 */
public final class MouthPreservationMask {
    private static final int[] OUTER_LIP = {
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
            291, 375, 321, 405, 314, 17, 84, 181, 91, 146
    };

    private MouthPreservationMask() { }

    /** Applies the mouth mask to restore original target pixels over a swap. */
    public static void apply(int[] composed, int[] original, int width, int height,
            float[] mesh, boolean extendedVideoTongue) {
        apply(composed, original, width, height, mesh, extendedVideoTongue,
                new double[OUTER_LIP.length], new double[OUTER_LIP.length]);
    }

    /** Allocation-free overload for the stateful video frame processor. */
    public static void apply(int[] composed, int[] original, int width, int height,
            float[] mesh, boolean extendedVideoTongue, double[] px, double[] py) {
        if (composed == null || original == null || width <= 0 || height <= 0
                || composed.length != width * height || original.length != width * height
                || mesh == null || mesh.length != 478 * 2
                || px == null || py == null
                || px.length < OUTER_LIP.length || py.length < OUTER_LIP.length) return;
        double minX = Double.POSITIVE_INFINITY, minY = Double.POSITIVE_INFINITY;
        double maxX = Double.NEGATIVE_INFINITY, maxY = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < OUTER_LIP.length; i++) {
            int id = OUTER_LIP[i];
            float x = mesh[id * 2], y = mesh[id * 2 + 1];
            if (!Float.isFinite(x) || !Float.isFinite(y)) return;
            px[i] = x;
            py[i] = y;
            minX = Math.min(minX, x);
            minY = Math.min(minY, y);
            maxX = Math.max(maxX, x);
            maxY = Math.max(maxY, y);
        }

        double mouthWidth = Math.hypot(px[10] - px[0], py[10] - py[0]);
        if (!Double.isFinite(mouthWidth) || mouthWidth < 3.0) return;

        // The inner-lip landmarks determine whether an extra lower tongue
        // allowance is justified. The outer contour itself is preserved even
        // when the mouth is closed, so the complete lip shape remains intact.
        double upperX = mesh[13 * 2], upperY = mesh[13 * 2 + 1];
        double lowerX = mesh[14 * 2], lowerY = mesh[14 * 2 + 1];
        if (!Double.isFinite(upperX) || !Double.isFinite(upperY)
                || !Double.isFinite(lowerX) || !Double.isFinite(lowerY)) return;
        double mouthGap = Math.hypot(lowerX - upperX, lowerY - upperY);

        double tongueCx = (px[0] + px[10]) * 0.5;
        double tongueCy = (upperY + lowerY) * 0.5 + mouthWidth * 0.075;
        double tongueRx = mouthWidth * 0.46;
        double tongueRy = Math.min(Math.max(mouthGap * 1.25, mouthWidth * 0.11),
                mouthWidth * 0.27);
        boolean extendTongue = extendedVideoTongue && mouthGap > mouthWidth * 0.035;
        if (extendTongue) {
            minX = Math.min(minX, tongueCx - tongueRx);
            maxX = Math.max(maxX, tongueCx + tongueRx);
            minY = Math.min(minY, tongueCy - tongueRy);
            maxY = Math.max(maxY, tongueCy + tongueRy);
        }

        int x1 = clamp((int) Math.floor(minX - 3), 0, width);
        int y1 = clamp((int) Math.floor(minY - 3), 0, height);
        int x2 = clamp((int) Math.ceil(maxX + 3), 0, width);
        int y2 = clamp((int) Math.ceil(maxY + 3), 0, height);
        double feather = Math.max(1.25, Math.min(mouthWidth * 0.10, 4.0));

        for (int y = y1; y < y2; y++) {
            for (int x = x1; x < x2; x++) {
                double edgeDistance = distanceToPolygon(x + 0.5, y + 0.5, px, py);
                boolean inside = pointInPolygon(x + 0.5, y + 0.5, px, py);
                double alpha = inside ? smoothstep(0.0, feather, edgeDistance) : 0.0;

                if (extendTongue) {
                    double nx = (x + 0.5 - tongueCx) / tongueRx;
                    double ny = (y + 0.5 - tongueCy) / tongueRy;
                    double radial = Math.sqrt(nx * nx + ny * ny);
                    if (radial < 1.0) {
                        double extensionAlpha = smoothstep(0.0, feather,
                                (1.0 - radial) * Math.min(tongueRx, tongueRy));
                        alpha = Math.max(alpha, extensionAlpha);
                    }
                }

                if (alpha <= 0.0) continue;
                int index = y * width + x;
                composed[index] = blend(composed[index], original[index], alpha);
            }
        }
    }

    private static boolean pointInPolygon(double x, double y, double[] px, double[] py) {
        boolean inside = false;
        for (int i = 0, j = px.length - 1; i < px.length; j = i++) {
            if ((py[i] > y) != (py[j] > y)
                    && x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i]) + px[i]) {
                inside = !inside;
            }
        }
        return inside;
    }

    private static double distanceToPolygon(double x, double y, double[] px, double[] py) {
        double best = Double.POSITIVE_INFINITY;
        for (int i = 0; i < px.length; i++) {
            int j = (i + 1) % px.length;
            double dx = px[j] - px[i], dy = py[j] - py[i];
            double lengthSquared = dx * dx + dy * dy;
            double t = lengthSquared <= 1.0e-12 ? 0.0
                    : ((x - px[i]) * dx + (y - py[i]) * dy) / lengthSquared;
            t = Math.max(0.0, Math.min(1.0, t));
            double ex = x - (px[i] + t * dx);
            double ey = y - (py[i] + t * dy);
            best = Math.min(best, Math.hypot(ex, ey));
        }
        return best;
    }

    private static int blend(int from, int to, double alpha) {
        int a = clamp((int) Math.round(alpha * 255.0), 0, 255);
        int inverse = 255 - a;
        int r = (((from >>> 16) & 255) * inverse + ((to >>> 16) & 255) * a + 127) / 255;
        int g = (((from >>> 8) & 255) * inverse + ((to >>> 8) & 255) * a + 127) / 255;
        int b = ((from & 255) * inverse + (to & 255) * a + 127) / 255;
        return 0xff000000 | (r << 16) | (g << 8) | b;
    }

    private static double smoothstep(double low, double high, double value) {
        double t = Math.max(0.0, Math.min(1.0, (value - low) / (high - low)));
        return t * t * (3.0 - 2.0 * t);
    }

    private static int clamp(int value, int low, int high) {
        return Math.max(low, Math.min(high, value));
    }
}
