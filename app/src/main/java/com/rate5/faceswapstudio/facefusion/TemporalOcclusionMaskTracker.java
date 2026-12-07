package com.rate5.faceswapstudio.facefusion;

/**
 * Lightweight temporal stabilizer for frame-sized occlusion confidence masks.
 * It reduces one-frame detector dropouts while fading stale coverage quickly.
 * The current mask array is updated in place to avoid another full-frame copy.
 */
public final class TemporalOcclusionMaskTracker {
    private float[] previous;
    private int previousWidth;
    private int previousHeight;

    /**
     * Smooths a detector mask in place and retains it as the next-frame history.
     * Values are soft preservation probabilities in [0,1].
     */
    public synchronized float[] update(float[] current, int width, int height) {
        if (current == null || width <= 0 || height <= 0
                || current.length != Math.multiplyExact(width, height)) {
            reset();
            return current;
        }
        if (previous == null || previousWidth != width || previousHeight != height) {
            sanitize(current);
            previous = current;
            previousWidth = width;
            previousHeight = height;
            return current;
        }

        // Favor the current detection so moving hands do not leave long trails.
        // A small history contribution suppresses brief landmark confidence flicker.
        for (int i = 0; i < current.length; i++) {
            float now = probability(current[i]);
            float before = probability(previous[i]);
            current[i] = now * 0.82f + before * 0.18f;
        }
        previous = current;
        return current;
    }

    private static void sanitize(float[] values) {
        for (int i = 0; i < values.length; i++) values[i] = probability(values[i]);
    }

    private static float probability(float value) {
        if (!Float.isFinite(value)) return 0f;
        return Math.max(0f, Math.min(1f, value));
    }

    public synchronized void reset() {
        previous = null;
        previousWidth = 0;
        previousHeight = 0;
    }
}
