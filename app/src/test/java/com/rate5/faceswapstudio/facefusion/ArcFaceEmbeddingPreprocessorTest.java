package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.fail;

public class ArcFaceEmbeddingPreprocessorTest {
    @Test
    public void convertsArgbPixelsToNormalizedRgbNchw() {
        int[] pixels = new int[112 * 112];
        pixels[0] = 0xff_ff_00_80;
        pixels[1] = 0xff_80_40_20;

        float[] tensor = ArcFaceEmbeddingPreprocessor.prepareNchwRgb(pixels);
        int plane = 112 * 112;

        assertEquals(1.0f, tensor[0], 1.0e-6f);
        assertEquals(128 / 127.5f - 1.0f, tensor[1], 1.0e-6f);
        assertEquals(-1.0f, tensor[plane], 1.0e-6f);
        assertEquals(64 / 127.5f - 1.0f, tensor[plane + 1], 1.0e-6f);
        assertEquals(128 / 127.5f - 1.0f, tensor[2 * plane], 1.0e-6f);
        assertEquals(32 / 127.5f - 1.0f, tensor[2 * plane + 1], 1.0e-6f);
    }

    @Test
    public void l2NormalizesArcFaceEmbedding() {
        float[] embedding = new float[512];
        embedding[0] = 3.0f;
        embedding[1] = 4.0f;

        float[] normalized = ArcFaceEmbeddingPreprocessor.normalizeEmbedding(embedding);

        assertEquals(0.6f, normalized[0], 1.0e-6f);
        assertEquals(0.8f, normalized[1], 1.0e-6f);
    }

    @Test
    public void rejectsZeroEmbedding() {
        try {
            ArcFaceEmbeddingPreprocessor.normalizeEmbedding(new float[512]);
            fail("Expected zero embedding to be rejected");
        } catch (IllegalArgumentException expected) {
            assertEquals(true, expected.getMessage().contains("zero"));
        }
    }
}
