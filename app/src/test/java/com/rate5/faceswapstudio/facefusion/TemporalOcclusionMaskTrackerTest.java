package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;
import static org.junit.Assert.*;

public class TemporalOcclusionMaskTrackerTest {
    @Test public void firstMaskIsKeptAndValuesAreSanitized() {
        TemporalOcclusionMaskTracker tracker = new TemporalOcclusionMaskTracker();
        float[] mask = {0.2f, Float.NaN, 1.4f, -0.2f};
        float[] result = tracker.update(mask, 2, 2);
        assertSame(mask, result);
        assertArrayEquals(new float[]{0.2f, 0f, 1f, 0f}, result, 0.0001f);
    }

    @Test public void smoothsBriefDetectionDropout() {
        TemporalOcclusionMaskTracker tracker = new TemporalOcclusionMaskTracker();
        tracker.update(new float[]{1f, 0f}, 2, 1);
        float[] next = tracker.update(new float[]{0f, 0f}, 2, 1);
        assertEquals(0.18f, next[0], 0.0001f);
        assertEquals(0f, next[1], 0.0001f);
    }

    @Test public void resetsWhenFrameDimensionsChange() {
        TemporalOcclusionMaskTracker tracker = new TemporalOcclusionMaskTracker();
        tracker.update(new float[]{1f, 0f}, 2, 1);
        float[] next = tracker.update(new float[]{0f, 0f, 0f, 0f}, 2, 2);
        assertArrayEquals(new float[]{0f, 0f, 0f, 0f}, next, 0.0001f);
    }
}
