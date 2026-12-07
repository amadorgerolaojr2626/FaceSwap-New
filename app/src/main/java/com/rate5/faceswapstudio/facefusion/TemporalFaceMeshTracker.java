package com.rate5.faceswapstudio.facefusion;

/**
 * Stabilizes dense 478-point face landmarks across adjacent video frames.
 * Raw landmarks remain available to the swapper; the filtered copy is used
 * for secondary masks so mouth/face preservation does not shimmer.
 */
public final class TemporalFaceMeshTracker {
    private static final int POINT_COUNT = 478;
    private static final int NOSE_TIP = 1;
    private float[] previous;
    private int previousWidth;
    private int previousHeight;

    /**
     * Returns a smoothed copy. Large scene/track jumps reset the filter rather
     * than dragging the old face mesh across a newly detected position.
     */
    public synchronized float[] update(float[] current, int width, int height) {
        if (current == null || current.length != POINT_COUNT * 2
                || width <= 0 || height <= 0) {
            reset();
            return current;
        }
        for (float value : current) {
            if (!Float.isFinite(value)) {
                reset();
                return current;
            }
        }
        if (previous == null || previousWidth != width || previousHeight != height) {
            previous = current.clone();
            previousWidth = width;
            previousHeight = height;
            return previous.clone();
        }

        float dx = current[NOSE_TIP * 2] - previous[NOSE_TIP * 2];
        float dy = current[NOSE_TIP * 2 + 1] - previous[NOSE_TIP * 2 + 1];
        float diagonal = (float) Math.hypot(width, height);
        float noseMotion = (float) Math.hypot(dx, dy);
        if (noseMotion > diagonal * 0.16f) {
            previous = current.clone();
            return previous.clone();
        }

        // Follow fast movement promptly; apply stronger filtering to small jitter.
        float alpha = noseMotion > diagonal * 0.025f ? 0.72f : 0.38f;
        float[] filtered = new float[current.length];
        for (int i = 0; i < current.length; i += 2) {
            float pointMotion = (float) Math.hypot(
                    current[i] - previous[i], current[i + 1] - previous[i + 1]);
            float pointAlpha = pointMotion > diagonal * 0.10f ? 0.82f : alpha;
            filtered[i] = previous[i] + pointAlpha * (current[i] - previous[i]);
            filtered[i + 1] = previous[i + 1]
                    + pointAlpha * (current[i + 1] - previous[i + 1]);
        }
        previous = filtered;
        return filtered.clone();
    }

    public synchronized void reset() {
        previous = null;
        previousWidth = 0;
        previousHeight = 0;
    }
}
