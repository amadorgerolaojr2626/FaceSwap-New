package com.rate5.faceswapstudio.facefusion;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

public class FaceLandmarkAlignmentTest {
    @Test
    public void mapsLandmarksToArcFace112Template() {
        FaceLandmarkAlignment.Template template =
                FaceLandmarkAlignment.Template.ARCFACE_112_V2;
        float[] points = new float[10];
        for (int i = 0; i < 5; i++) {
            points[2 * i] = (float) (template.normalizedPoints[i][0] * 112.0);
            points[2 * i + 1] = (float) (template.normalizedPoints[i][1] * 112.0);
        }

        double[] matrix = FaceLandmarkAlignment.estimateSimilarityTransform(points, template);

        assertEquals(1.0, matrix[0], 1.0e-6);
        assertEquals(0.0, matrix[1], 1.0e-6);
        assertEquals(0.0, matrix[2], 1.0e-5);
        assertEquals(0.0, matrix[3], 1.0e-6);
        assertEquals(1.0, matrix[4], 1.0e-6);
        assertEquals(0.0, matrix[5], 1.0e-5);
    }

    @Test
    public void mapsTranslatedAndScaledLandmarksBackToTemplate() {
        FaceLandmarkAlignment.Template template =
                FaceLandmarkAlignment.Template.ARCFACE_128;
        float[] points = new float[10];
        for (int i = 0; i < 5; i++) {
            double x = template.normalizedPoints[i][0] * 128.0;
            double y = template.normalizedPoints[i][1] * 128.0;
            points[2 * i] = (float) (x * 2.0 + 30.0);
            points[2 * i + 1] = (float) (y * 2.0 - 12.0);
        }

        double[] matrix = FaceLandmarkAlignment.estimateSimilarityTransform(points, template);
        float[] mapped = FaceLandmarkAlignment.transformPoint(matrix, points[0], points[1]);

        assertEquals(template.normalizedPoints[0][0] * 128.0, mapped[0], 1.0e-4);
        assertEquals(template.normalizedPoints[0][1] * 128.0, mapped[1], 1.0e-4);
    }
}
