package com.rate5.faceswapstudio.facefusion;

import static org.junit.Assert.assertEquals;
import org.junit.Test;

public class MouthPreservationMaskTest {
    @Test public void restoresPixelsInsideCompleteOuterLipContour() {
        int width = 40, height = 40;
        int[] original = new int[width * height];
        int[] composed = new int[width * height];
        java.util.Arrays.fill(original, 0xffff0000);
        java.util.Arrays.fill(composed, 0xff0000ff);
        float[] mesh = new float[478 * 2];
        int[] ids = {61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146};
        double[][] points = {
            {12,20},{13,17},{15,15},{18,14},{20,13},{22,13},{24,13},{26,14},{28,15},{29,17},
            {30,20},{29,23},{27,25},{25,26},{22,27},{20,27},{18,26},{15,25},{13,23},{12,21}
        };
        for (int i=0;i<ids.length;i++) {
            mesh[ids[i]*2]=(float)points[i][0];
            mesh[ids[i]*2+1]=(float)points[i][1];
        }
        mesh[13*2]=20; mesh[13*2+1]=17;
        mesh[14*2]=20; mesh[14*2+1]=23;

        MouthPreservationMask.apply(composed, original, width, height, mesh, false);

        assertEquals(0xffff0000, composed[20*width+20]);
        assertEquals(0xff0000ff, composed[2*width+2]);
    }

    @Test public void invalidMeshLeavesFrameUntouched() {
        int[] original = new int[16];
        int[] composed = new int[16];
        java.util.Arrays.fill(original, 0xffff0000);
        java.util.Arrays.fill(composed, 0xff0000ff);
        MouthPreservationMask.apply(composed, original, 4, 4, new float[20], true);
        assertEquals(0xff0000ff, composed[5]);
    }
}
