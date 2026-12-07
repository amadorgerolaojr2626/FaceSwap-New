package com.rate5.faceswapstudio.facefusion;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import org.junit.Test;

public class FaceOcclusionCompositorTest {
    @Test public void combinesAllThreeMasksUsingMaximumCoverage() {
        float[] combined = FaceOcclusionCompositor.combineMasks(
                new float[]{0.2f, 0.8f, 0.0f},
                new float[]{0.7f, 0.1f, 0.0f},
                new float[]{0.3f, 0.4f, 1.0f}, 3);
        assertArrayEquals(new float[]{0.7f, 0.8f, 1.0f}, combined, 0.0001f);
    }

    @Test public void missingMasksAreTreatedAsEmpty() {
        assertArrayEquals(new float[]{0.0f, 0.6f},
                FaceOcclusionCompositor.combineMasks(null,
                        new float[]{-1.0f, 0.6f}, null, 2), 0.0001f);
    }

    @Test public void rejectsMaskWithWrongFrameSize() {
        assertThrows(IllegalArgumentException.class, () ->
                FaceOcclusionCompositor.combineMasks(
                        new float[]{1.0f}, null, null, 2));
    }
}
