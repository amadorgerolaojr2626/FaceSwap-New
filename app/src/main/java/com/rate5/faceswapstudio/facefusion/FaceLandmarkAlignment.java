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

    /**
     * Robust five-point similarity fit. It evaluates every two-landmark
     * hypothesis, scores the remaining points as inliers, then refits using
     * the best inlier set. This limits the influence of one badly localized
     * landmark (common on profile faces) without changing the ArcFace template.
     *
     * The inlier threshold is proportional to inter-eye distance and bounded
     * to a practical pixel range. This is a Java RANSAC-style estimator; it is
     * not claimed to be byte-identical to OpenCV estimateAffinePartial2D.
     */
    public static double[] estimateSimilarityTransformRansac(
            float[] landmarksXY, Template template) {
        if (landmarksXY == null || landmarksXY.length != 10 || template == null) {
            throw new IllegalArgumentException("Five landmarks and an alignment template are required.");
        }
        for (float value : landmarksXY) {
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException("Landmarks must be finite.");
            }
        }

        double eyeDistance = Math.hypot(
                landmarksXY[2] - landmarksXY[0],
                landmarksXY[3] - landmarksXY[1]);
        if (!Double.isFinite(eyeDistance) || eyeDistance < 2.0) {
            return estimateSimilarityTransform(landmarksXY, template);
        }
        double threshold = Math.max(3.0, Math.min(12.0, eyeDistance * 0.12));
        double bestError = Double.POSITIVE_INFINITY;
        int bestCount = 0;
        boolean[] bestInliers = null;

        for (int first = 0; first < 5; first++) {
            for (int second = first + 1; second < 5; second++) {
                double[] candidate = transformFromPair(
                        landmarksXY, template, first, second);
                if (candidate == null) continue;
                boolean[] inliers = new boolean[5];
                int count = 0;
                double error = 0.0;
                for (int i = 0; i < 5; i++) {
                    double tx = template.normalizedPoints[i][0] * template.size;
                    double ty = template.normalizedPoints[i][1] * template.size;
                    double px = candidate[0] * landmarksXY[2 * i]
                            + candidate[1] * landmarksXY[2 * i + 1] + candidate[2];
                    double py = candidate[3] * landmarksXY[2 * i]
                            + candidate[4] * landmarksXY[2 * i + 1] + candidate[5];
                    double residual = Math.hypot(px - tx, py - ty);
                    if (residual <= threshold) {
                        inliers[i] = true;
                        count++;
                        error += residual * residual;
                    }
                }
                if (count > bestCount || (count == bestCount && error < bestError)) {
                    bestCount = count;
                    bestError = error;
                    bestInliers = inliers;
                }
            }
        }

        // A two-point hypothesis is not enough to trust. Fall back to the
        // stable all-point least-squares solution if fewer than three agree.
        if (bestInliers == null || bestCount < 3) {
            return estimateSimilarityTransform(landmarksXY, template);
        }
        return estimateSimilarityTransformForInliers(landmarksXY, template, bestInliers);
    }

    private static double[] transformFromPair(float[] points, Template template,
            int first, int second) {
        double sx = points[2 * second] - points[2 * first];
        double sy = points[2 * second + 1] - points[2 * first + 1];
        double tx = (template.normalizedPoints[second][0]
                - template.normalizedPoints[first][0]) * template.size;
        double ty = (template.normalizedPoints[second][1]
                - template.normalizedPoints[first][1]) * template.size;
        double energy = sx * sx + sy * sy;
        if (energy < 1.0e-9) return null;
        double a = (sx * tx + sy * ty) / energy;
        double b = (sx * ty - sy * tx) / energy;
        double offsetX = template.normalizedPoints[first][0] * template.size
                - a * points[2 * first] + b * points[2 * first + 1];
        double offsetY = template.normalizedPoints[first][1] * template.size
                - b * points[2 * first] - a * points[2 * first + 1];
        return new double[] {a, -b, offsetX, b, a, offsetY};
    }

    private static double[] estimateSimilarityTransformForInliers(
            float[] points, Template template, boolean[] inliers) {
        double sourceMeanX = 0.0, sourceMeanY = 0.0;
        double targetMeanX = 0.0, targetMeanY = 0.0;
        int count = 0;
        for (int i = 0; i < 5; i++) {
            if (!inliers[i]) continue;
            sourceMeanX += points[2 * i];
            sourceMeanY += points[2 * i + 1];
            targetMeanX += template.normalizedPoints[i][0] * template.size;
            targetMeanY += template.normalizedPoints[i][1] * template.size;
            count++;
        }
        sourceMeanX /= count; sourceMeanY /= count;
        targetMeanX /= count; targetMeanY /= count;
        double dot = 0.0, cross = 0.0, energy = 0.0;
        for (int i = 0; i < 5; i++) {
            if (!inliers[i]) continue;
            double sx = points[2 * i] - sourceMeanX;
            double sy = points[2 * i + 1] - sourceMeanY;
            double tx = template.normalizedPoints[i][0] * template.size - targetMeanX;
            double ty = template.normalizedPoints[i][1] * template.size - targetMeanY;
            dot += sx * tx + sy * ty;
            cross += sx * ty - sy * tx;
            energy += sx * sx + sy * sy;
        }
        if (energy < 1.0e-12) return estimateSimilarityTransform(points, template);
        double a = dot / energy, b = cross / energy;
        double offsetX = targetMeanX - a * sourceMeanX + b * sourceMeanY;
        double offsetY = targetMeanY - b * sourceMeanX - a * sourceMeanY;
        return new double[] {a, -b, offsetX, b, a, offsetY};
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
