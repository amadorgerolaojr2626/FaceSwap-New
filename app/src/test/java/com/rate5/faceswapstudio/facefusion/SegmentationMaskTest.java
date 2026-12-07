package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;
import static org.junit.Assert.*;

public class SegmentationMaskTest {
    @Test public void resizesAndThresholdsProbabilityMap() {
        float[] out=SegmentationMask.resizeProbabilityMap(
                new float[]{0f,1f,0f,1f},2,2,3,3,0.25f,0.75f);
        assertEquals(9,out.length);
        assertEquals(0f,out[0],0.001f);
        assertEquals(1f,out[2],0.001f);
        assertEquals(0f,out[6],0.001f);
        assertEquals(1f,out[8],0.001f);
    }

    @Test(expected=IllegalArgumentException.class)
    public void rejectsNonProbabilityValues() {
        SegmentationMask.resizeProbabilityMap(new float[]{-1f},1,1,1,1,0.2f,0.8f);
    }
}
