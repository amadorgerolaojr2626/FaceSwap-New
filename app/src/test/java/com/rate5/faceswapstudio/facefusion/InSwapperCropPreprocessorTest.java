package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;
import static org.junit.Assert.assertEquals;

public class InSwapperCropPreprocessorTest {
    @Test
    public void convertsArgbPixelsToRgbNchwInZeroToOneRange() {
        int[] pixels = new int[128 * 128];
        pixels[0] = 0xffff8040;
        float[] tensor = InSwapperCropPreprocessor.prepareTargetNchwRgb(pixels);
        int plane = 128 * 128;
        assertEquals(1.0f, tensor[0], 1.0e-6f);
        assertEquals(128.0f / 255.0f, tensor[plane], 1.0e-6f);
        assertEquals(64.0f / 255.0f, tensor[2 * plane], 1.0e-6f);
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsIncorrectCropSize() {
        InSwapperCropPreprocessor.prepareTargetNchwRgb(new int[112 * 112]);
    }
}
