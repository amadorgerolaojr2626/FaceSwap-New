package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

public class InSwapperEmbeddingPreprocessorTest {
    @Test
    public void identityEmapProjectsAndNormalizesByOriginalNorm() {
        float[] source = new float[512];
        float[] emap = new float[512 * 512];
        source[0] = 3.0f;
        source[1] = 4.0f;
        for (int i = 0; i < 512; i++) {
            emap[i * 512 + i] = 1.0f;
        }

        float[] prepared = InSwapperEmbeddingPreprocessor.prepareSourceEmbedding(source, emap);

        assertEquals(0.6f, prepared[0], 1.0e-6f);
        assertEquals(0.8f, prepared[1], 1.0e-6f);
        assertEquals(0.0f, prepared[2], 1.0e-6f);
    }

    @Test
    public void midpointWeightDoesNotAddTargetEmbedding() {
        float[] source = new float[512];
        float[] target = new float[512];
        source[0] = 0.25f;
        target[1] = 1.0f;

        float[] balanced = InSwapperEmbeddingPreprocessor.balanceSourceEmbedding(source, target, 0.5f);

        assertEquals(0.25f, balanced[0], 1.0e-6f);
        assertEquals(0.0f, balanced[1], 1.0e-6f);
    }

    @Test
    public void maximumUiWeightUsesNegativePointThirtyFiveBlendWeight() {
        float[] source = new float[512];
        float[] target = new float[512];
        source[0] = 1.0f;
        target[1] = 1.0f;

        float[] balanced = InSwapperEmbeddingPreprocessor.balanceSourceEmbedding(source, target, 1.0f);

        assertEquals(1.35f, balanced[0], 1.0e-6f);
        assertEquals(-0.35f, balanced[1], 1.0e-6f);
    }
}
