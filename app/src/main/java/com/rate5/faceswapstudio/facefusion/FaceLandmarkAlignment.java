package com.rate5.faceswapstudio.facefusion;

/**
 * FaceFusion five-point similarity alignment geometry.
 *
 * Accepts landmarks in this exact order: left eye, right eye, nose tip,
 * left mouth corner, right mouth corner. It computes a least-squares
 * similarity transform to a FaceFusion warp template. This is a portable
 * Java geometry implementation, not a byte-for-byte replacement for
 * OpenCV estimateAffinePartial2D(RANSAC) or warpAffine.
 */
public final class FaceLandmarkAlignment {
    public enum Template {
        ARCFACE_112_V2(112, new double[][] {
                {0.34191607, 0.46157411},
                {0.65653393, 0.45983393},
                {0.50022500, 0.64050536},
                {0.37097589, 0.82469196},
                {0.63151696, 0.82325089}
        }),
        ARCFACE_128(128, new double[][] {
                {0.36167656, 0.40387734},
                {0.63696719, 0.40235469},
                {0.50019687, 0.56044219},
                {0.38710391, 0.72160547},
                {0.61507734, 0.72034453}
        });

        final int size;
        final double[][] normalizedPoints;

        Template(int size, double[][] normalizedPoints) {
            this.size = size;
            this.normalizedPoints = normalizedPoints;
        }
    }

    private FaceLandmarkAlignment() {
    }

    /**
     * Returns a 2x3 source-to-aligned affine matrix in row-major order:
     * [a, -b, tx, b, a, ty].
     */
    public static double[] estimateSimilarityTransform(float[] landmarksXY, Template template) {
        if (landmarksXY == null || landmarksXY.length != 10) {
            throw new IllegalArgumentException("Exactly five (x,y) landmarks are required.");
        }
        if (template == null) {
            throw new IllegalArgumentException("An alignment template is required.");
        }

        double sourceMeanX = 0.0;
        double sourceMeanY = 0.0;
        double targetMeanX = 0.0;
        double targetMeanY = 0.0;
        for (int i = 0; i < 5; i++) {
            double x = landmarksXY[2 * i];
            double y = landmarksXY[2 * i + 1];
            if (Double.isNaN(x) || Double.isInfinite(x)
                    || Double.isNaN(y) || Double.isInfinite(y)) {
                throw new IllegalArgumentException("Landmarks must be finite.");
            }
            sourceMeanX += x;
            sourceMeanY += y;
            targetMeanX += template.normalizedPoints[i][0] * template.size;
            targetMeanY += template.normalizedPoints[i][1] * template.size;
        }
        sourceMeanX /= 5.0;
        sourceMeanY /= 5.0;
        targetMeanX /= 5.0;
        targetMeanY /= 5.0;

        double dot = 0.0;
        double cross = 0.0;
        double sourceEnergy = 0.0;
        for (int i = 0; i < 5; i++) {
            double sx = landmarksXY[2 * i] - sourceMeanX;
            double sy = landmarksXY[2 * i + 1] - sourceMeanY;
            double tx = template.normalizedPoints[i][0] * template.size - targetMeanX;
            double ty = template.normalizedPoints[i][1] * template.size - targetMeanY;
            dot += sx * tx + sy * ty;
            cross += sx * ty - sy * tx;
            sourceEnergy += sx * sx + sy * sy;
        }
        if (sourceEnergy <= 1.0e-12) {
            throw new IllegalArgumentException("Landmarks are degenerate; alignment is impossible.");
        }

        double a = dot / sourceEnergy;
        double b = cross / sourceEnergy;
        double tx = targetMeanX - a * sourceMeanX + b * sourceMeanY;
        double ty = targetMeanY - b * sourceMeanX - a * sourceMeanY;
        return new double[] {a, -b, tx, b, a, ty};
    }

    /** Maps one source-image point through a returned 2x3 affine matrix. */
    public static float[] transformPoint(double[] matrix, float x, float y) {
        if (matrix == null || matrix.length != 6) {
            throw new IllegalArgumentException("Affine matrix must contain six values.");
        }
        return new float[] {
                (float) (matrix[0] * x + matrix[1] * y + matrix[2]),
                (float) (matrix[3] * x + matrix[4] * y + matrix[5])
        };
    }
}
