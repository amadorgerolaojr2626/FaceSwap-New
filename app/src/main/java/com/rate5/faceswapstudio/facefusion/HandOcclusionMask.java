package com.rate5.faceswapstudio.facefusion;

/**
 * Converts MediaPipe 21-point hand landmarks into a soft foreground mask.
 * Points must be in frame-pixel coordinates, ordered by the MediaPipe
 * Hand Landmarker convention (wrist, thumb, index, middle, ring, pinky).
 *
 * This is a landmark-derived approximation, not pixel-accurate hand
 * segmentation. A segmentation model should replace/refine it when available.
 */
public final class HandOcclusionMask {
    private static final int[][] CHAINS = {
            {0, 1, 2, 3, 4}, {0, 5, 6, 7, 8}, {0, 9, 10, 11, 12},
            {0, 13, 14, 15, 16}, {0, 17, 18, 19, 20}, {5, 9, 13, 17}
    };

    private HandOcclusionMask() { }

    /**
     * @param pointsXY 42 floats: x,y for 21 landmarks in frame pixels
     * @param width frame width
     * @param height frame height
     * @param palmScale thickness relative to wrist-to-middle-MCP distance;
     *                  values around 0.12-0.20 are reasonable starting points
     */
    public static float[] create(float[] pointsXY, int width, int height,
            float palmScale) {
        if (width <= 0 || height <= 0 || pointsXY == null || pointsXY.length != 42
                || !Float.isFinite(palmScale) || palmScale <= 0f) {
            throw new IllegalArgumentException("A 21-point hand, valid frame size, and positive scale are required.");
        }
        for (float value : pointsXY) {
            if (!Float.isFinite(value)) throw new IllegalArgumentException("Hand landmarks must be finite.");
        }
        int count = Math.multiplyExact(width, height);
        float[] mask = new float[count];
        float palm = distance(pointsXY, 0, 9);
        if (palm < 1f) return mask;
        float radius = Math.max(2f, palm * palmScale);
        for (int[] chain : CHAINS) {
            for (int i = 1; i < chain.length; i++) {
                int a = chain[i - 1], b = chain[i];
                stampCapsule(mask, width, height,
                        pointsXY[a * 2], pointsXY[a * 2 + 1],
                        pointsXY[b * 2], pointsXY[b * 2 + 1], radius);
            }
        }
        // Broaden the palm with a wrist-to-knuckle fan; finger chains already
        // cover the digits and this avoids leaving holes through the palm.
        stampCapsule(mask, width, height, pointsXY[0], pointsXY[1],
                pointsXY[10], pointsXY[11], radius * 1.7f);
        stampCapsule(mask, width, height, pointsXY[10], pointsXY[11],
                pointsXY[26], pointsXY[27], radius * 1.7f);
        return mask;
    }

    private static float distance(float[] p, int a, int b) {
        return (float) Math.hypot(p[a * 2] - p[b * 2], p[a * 2 + 1] - p[b * 2 + 1]);
    }

    private static void stampCapsule(float[] mask, int width, int height,
            float ax, float ay, float bx, float by, float radius) {
        int left = Math.max(0, (int) Math.floor(Math.min(ax, bx) - radius - 1));
        int right = Math.min(width - 1, (int) Math.ceil(Math.max(ax, bx) + radius + 1));
        int top = Math.max(0, (int) Math.floor(Math.min(ay, by) - radius - 1));
        int bottom = Math.min(height - 1, (int) Math.ceil(Math.max(ay, by) + radius + 1));
        float dx = bx - ax, dy = by - ay;
        float length2 = dx * dx + dy * dy;
        float feather = Math.max(1f, radius * 0.22f);
        for (int y = top; y <= bottom; y++) {
            for (int x = left; x <= right; x++) {
                float t = length2 <= 1e-6f ? 0f
                        : Math.max(0f, Math.min(1f, ((x - ax) * dx + (y - ay) * dy) / length2));
                float ex = x - (ax + t * dx), ey = y - (ay + t * dy);
                float d = (float) Math.hypot(ex, ey);
                float alpha = Math.max(0f, Math.min(1f, (radius + feather - d) / feather));
                int index = y * width + x;
                if (alpha > mask[index]) mask[index] = alpha;
            }
        }
    }
}