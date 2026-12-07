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
    @Test
    public void robustFitRejectsOneBadLandmark() {
        FaceLandmarkAlignment.Template template =
                FaceLandmarkAlignment.Template.ARCFACE_128;
        float[] points = new float[10];
        for (int i = 0; i < 5; i++) {
            points[2 * i] = (float) (template.normalizedPoints[i][0] * 128.0 * 1.7 + 24.0);
            points[2 * i + 1] = (float) (template.normalizedPoints[i][1] * 128.0 * 1.7 + 18.0);
        }
        // Simulate a profile/occluded mouth corner that SCRFD localized poorly.
        points[8] += 28.0f;
        points[9] -= 19.0f;

        double[] matrix = FaceLandmarkAlignment.estimateSimilarityTransformRansac(points, template);
        for (int i = 0; i < 4; i++) {
            float[] mapped = FaceLandmarkAlignment.transformPoint(
                    matrix, points[2 * i], points[2 * i + 1]);
            assertEquals(template.normalizedPoints[i][0] * 128.0, mapped[0], 0.2);
            assertEquals(template.normalizedPoints[i][1] * 128.0, mapped[1], 0.2);
        }
    }

    @Test
    public void robustFitPreservesRotatedAndTiltedFaceGeometry() {
        FaceLandmarkAlignment.Template template =
                FaceLandmarkAlignment.Template.ARCFACE_128;
        double[] angles = {Math.toRadians(15), Math.toRadians(30),
                Math.toRadians(45), Math.toRadians(-30), Math.toRadians(-55)};
        for (double angle : angles) {
            float[] points = new float[10];
            double scale = 1.65;
            double cos = Math.cos(angle), sin = Math.sin(angle);
            double centerX = 240.0, centerY = 180.0;
            for (int i = 0; i < 5; i++) {
                double tx = template.normalizedPoints[i][0] * 128.0 - 64.0;
                double ty = template.normalizedPoints[i][1] * 128.0 - 64.0;
                points[2 * i] = (float) (centerX + scale * (cos * tx - sin * ty));
                points[2 * i + 1] = (float) (centerY + scale * (sin * tx + cos * ty));
            }

            double[] matrix = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
                    points, template);
            for (int i = 0; i < 5; i++) {
                float[] mapped = FaceLandmarkAlignment.transformPoint(
                        matrix, points[2 * i], points[2 * i + 1]);
                assertEquals(template.normalizedPoints[i][0] * 128.0, mapped[0], 0.15);
                assertEquals(template.normalizedPoints[i][1] * 128.0, mapped[1], 0.15);
            }
        }
    }

    @Test
    public void robustFitKeepsTiltWhenOneMouthCornerIsUnreliable() {
        FaceLandmarkAlignment.Template template =
                FaceLandmarkAlignment.Template.ARCFACE_128;
        float[] points = new float[10];
        double angle = Math.toRadians(38.0);
        double cos = Math.cos(angle), sin = Math.sin(angle);
        for (int i = 0; i < 5; i++) {
            double x = template.normalizedPoints[i][0] * 128.0 - 64.0;
            double y = template.normalizedPoints[i][1] * 128.0 - 64.0;
            points[2 * i] = (float) (210.0 + 1.8 * (cos * x - sin * y));
            points[2 * i + 1] = (float) (160.0 + 1.8 * (sin * x + cos * y));
        }
        points[8] += 22.0f;
        points[9] -= 17.0f;

        double[] matrix = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
                points, template);
        for (int i = 0; i < 4; i++) {
            float[] mapped = FaceLandmarkAlignment.transformPoint(
                    matrix, points[2 * i], points[2 * i + 1]);
            assertEquals(template.normalizedPoints[i][0] * 128.0, mapped[0], 0.25);
            assertEquals(template.normalizedPoints[i][1] * 128.0, mapped[1], 0.25);
        }
    }

}
