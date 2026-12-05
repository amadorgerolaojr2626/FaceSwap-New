package com.rate5.faceswapstudio.facefusion;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import org.junit.Test;

public class InSwapperEmbeddingTest {
    @Test
    public void prepareRejectsWrongEmapShape() {
        float[] source = new float[512];
        float[] target = new float[512];
        assertThrows(IllegalArgumentException.class,
                () -> InSwapperEmbedding.prepare(source, new float[4], target, 0.5f));
    }

    @Test
    public void prepareRejectsZeroEmbedding() {
        float[] source = new float[512];
        float[] target = new float[512];
        float[] emap = new float[512 * 512];
        assertThrows(IllegalArgumentException.class,
                () -> InSwapperEmbedding.prepare(source, emap, target, 0.5f));
    }

    @Test
    public void faceFusionWeightMidpointDoesNotBiasTowardTarget() {
        float[] source = new float[512];
        float[] target = new float[512];
        float[] emap = new float[512 * 512];
        for (int i = 0; i < 512; i++) {
            source[i] = (i == 0) ? 1.0f : 0.0f;
            target[i] = (i == 1) ? 1.0f : 0.0f;
            emap[i * 512 + i] = 1.0f; // synthetic identity for arithmetic test only
        }

        float[] result = InSwapperEmbedding.prepare(source, emap, target, 0.5f);
        assertEquals(1.0f, result[0], 1.0e-6f);
        assertEquals(0.0f, result[1], 1.0e-6f);
    }
}
