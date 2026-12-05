package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;
import static org.junit.Assert.*;

public final class FaceFusionPreprocessorTest {
    @Test
    public void arcFaceUsesRgbNchwAndMinusOneToOneRange() {
        byte[] crop = new byte[112 * 112 * 3];
        crop[0] = 0;       // B
        crop[1] = 127;     // G
        crop[2] = (byte) 255; // R
        float[] tensor = FaceFusionPreprocessor.arcFaceBgrToRgbNchw(crop);
        int pixels = 112 * 112;
        assertEquals(1.0f, tensor[0], 0.0001f);
        assertEquals(127 / 127.5f - 1.0f, tensor[pixels], 0.0001f);
        assertEquals(-1.0f, tensor[pixels * 2], 0.0001f);
    }

    @Test
    public void inSwapperUsesRgbNchwAndZeroToOneRange() {
        byte[] crop = new byte[128 * 128 * 3];
        crop[0] = 0;
        crop[1] = (byte) 127;
        crop[2] = (byte) 255;
        float[] tensor = FaceFusionPreprocessor.inSwapperBgrToRgbNchw(crop);
        int pixels = 128 * 128;
        assertEquals(1.0f, tensor[0], 0.0001f);
        assertEquals(127 / 255.0f, tensor[pixels], 0.0001f);
        assertEquals(0.0f, tensor[pixels * 2], 0.0001f);
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsWrongArcFaceCropSize() {
        FaceFusionPreprocessor.arcFaceBgrToRgbNchw(new byte[3]);
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsWrongSwapperCropSize() {
        FaceFusionPreprocessor.inSwapperBgrToRgbNchw(new byte[3]);
    }
}
