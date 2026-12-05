package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;
import static org.junit.Assert.assertEquals;

public class ScrfdInputPreprocessorTest {
    @Test
    public void convertsRgbToNchwAndUsesFaceFusionNormalization() {
        int[] pixels = {0xffff0000};
        float[] tensor = ScrfdInputPreprocessor.prepareNchw(pixels, 1, 1, 2, 2);
        assertEquals(12, tensor.length);
        assertEquals((255.0f - 127.5f) / 128.0f, tensor[0], 1.0e-6f);
        assertEquals((0.0f - 127.5f) / 128.0f, tensor[4], 1.0e-6f);
        assertEquals((0.0f - 127.5f) / 128.0f, tensor[8], 1.0e-6f);
        // The bottom/right padding is black in pixel space, then normalized.
        assertEquals(-127.5f / 128.0f, tensor[1], 1.0e-6f);
        assertEquals(-127.5f / 128.0f, tensor[5], 1.0e-6f);
        assertEquals(-127.5f / 128.0f, tensor[9], 1.0e-6f);
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsImageLargerThanDetectorCanvas() {
        ScrfdInputPreprocessor.prepareNchw(new int[4], 2, 2, 1, 1);
    }
}
