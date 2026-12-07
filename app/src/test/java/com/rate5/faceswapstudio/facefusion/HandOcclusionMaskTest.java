package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;
import static org.junit.Assert.*;

public class HandOcclusionMaskTest {
    @Test public void createsNonEmptySoftMaskForValidHand() {
        float[] p = new float[42];
        // Compact upright hand with a 40px wrist-to-middle-knuckle distance.
        float[][] pts = {
            {50,80},{42,72},{38,65},{34,58},{30,52},
            {42,48},{40,35},{39,24},{38,14},
            {50,42},{50,27},{50,15},{50,5},
            {58,48},{61,35},{64,25},{67,16},
            {66,56},{72,47},{77,39},{82,32}
        };
        for (int i=0;i<21;i++){p[i*2]=pts[i][0];p[i*2+1]=pts[i][1];}
        float[] mask=HandOcclusionMask.create(p,100,100,0.15f);
        float max=0; for(float v:mask) max=Math.max(max,v);
        assertTrue(max>0.9f);
        assertTrue(mask[50*100+50]>0f);
    }

    @Test(expected=IllegalArgumentException.class)
    public void rejectsWrongLandmarkCount() {
        HandOcclusionMask.create(new float[40],100,100,0.15f);
    }
}