package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class ArcFaceOnnxRunnerTest {
    @Test
    public void acceptsFixedBatchOneInput() {
        assertTrue(ArcFaceOnnxRunner.isCompatibleShape(
                new long[]{1, 3, 112, 112}, new long[]{1, 3, 112, 112}));
    }

    @Test
    public void acceptsDynamicBatchInputMetadata() {
        assertTrue(ArcFaceOnnxRunner.isCompatibleShape(
                new long[]{-1, 3, 112, 112}, new long[]{1, 3, 112, 112}));
    }

    @Test
    public void acceptsDynamicBatchOutputMetadata() {
        assertTrue(ArcFaceOnnxRunner.isCompatibleShape(
                new long[]{-1, 512}, new long[]{1, 512}));
    }

    @Test
    public void rejectsWrongImageDimensions() {
        assertFalse(ArcFaceOnnxRunner.isCompatibleShape(
                new long[]{-1, 3, 128, 128}, new long[]{1, 3, 112, 112}));
    }

    @Test
    public void rejectsDynamicSpatialDimensions() {
        assertFalse(ArcFaceOnnxRunner.isCompatibleShape(
                new long[]{1, 3, -1, 112}, new long[]{1, 3, 112, 112}));
    }
}
