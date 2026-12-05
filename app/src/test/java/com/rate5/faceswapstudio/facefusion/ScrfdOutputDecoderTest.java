package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;
import java.util.List;
import static org.junit.Assert.assertEquals;

public class ScrfdOutputDecoderTest {
    @Test
    public void decodesFaceFusionScrfdOutputOrderingAndCoordinates() {
        int[] counts = {32, 8, 2};
        float[][] outputs = new float[9][];
        for (int i = 0; i < 3; i++) {
            outputs[i] = new float[counts[i]];
            outputs[i + 3] = new float[counts[i] * 4];
            outputs[i + 6] = new float[counts[i] * 10];
        }
        outputs[0][0] = 0.91f;
        outputs[3][0] = 1.0f;
        outputs[3][1] = 2.0f;
        outputs[3][2] = 3.0f;
        outputs[3][3] = 4.0f;
        outputs[6][0] = 1.0f;
        outputs[6][1] = 2.0f;

        List<ScrfdOutputDecoder.Detection> found =
                ScrfdOutputDecoder.decode(outputs, 32, 32, 32, 32, 32, 32, 0.5f);

        assertEquals(1, found.size());
        assertEquals(0.91f, found.get(0).score, 1.0e-6f);
        assertEquals(-8.0f, found.get(0).box[0], 1.0e-6f);
        assertEquals(-16.0f, found.get(0).box[1], 1.0e-6f);
        assertEquals(24.0f, found.get(0).box[2], 1.0e-6f);
        assertEquals(32.0f, found.get(0).box[3], 1.0e-6f);
        assertEquals(8.0f, found.get(0).landmarks[0], 1.0e-6f);
        assertEquals(16.0f, found.get(0).landmarks[1], 1.0e-6f);
    }

    @Test
    public void rejectsUnexpectedTensorLengths() {
        float[][] outputs = new float[9][];
        for (int i = 0; i < 9; i++) {
            outputs[i] = new float[1];
        }
        try {
            ScrfdOutputDecoder.decode(outputs, 32, 32, 32, 32, 32, 32, 0.5f);
        } catch (IllegalArgumentException expected) {
            return;
        }
        throw new AssertionError("Expected invalid SCRFD tensor lengths to be rejected.");
    }
}
