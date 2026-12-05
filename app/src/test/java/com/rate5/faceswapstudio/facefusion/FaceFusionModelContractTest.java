package com.rate5.faceswapstudio.facefusion;

import static org.junit.Assert.assertTrue;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import org.junit.Test;

public class FaceFusionModelContractTest {
    @Test
    public void recognizesExpectedInSwapperSignature() {
        Map<String, long[]> inputs = new HashMap<>();
        inputs.put("source", new long[]{1, 512});
        inputs.put("target", new long[]{1, 3, 128, 128});
        Map<String, long[]> outputs = Collections.singletonMap("output", new long[]{1, 3, 128, 128});
        assertTrue(FaceFusionModelContract.classify(inputs, outputs).startsWith("Tensor shapes resemble the FaceFusion INSwapper"));
    }

    @Test
    public void recognizesExpectedArcFaceSignature() {
        Map<String, long[]> inputs = Collections.singletonMap("input", new long[]{1, 3, 112, 112});
        Map<String, long[]> outputs = Collections.singletonMap("embedding", new long[]{1, 512});
        assertTrue(FaceFusionModelContract.classify(inputs, outputs).startsWith("Tensor shapes resemble the FaceFusion ArcFace"));
    }

    @Test
    public void doesNotAcceptWrongTargetSizeAsInSwapper() {
        Map<String, long[]> inputs = new HashMap<>();
        inputs.put("source", new long[]{1, 512});
        inputs.put("target", new long[]{1, 3, 256, 256});
        Map<String, long[]> outputs = Collections.singletonMap("output", new long[]{1, 3, 128, 128});
        assertTrue(FaceFusionModelContract.classify(inputs, outputs).startsWith("Unrecognized"));
    }
}
