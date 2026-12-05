package com.rate5.faceswapstudio.facefusion;

/**
 * Implements the INSwapper source-embedding preparation used by the pinned
 * FaceFusion 3.9.2 implementation.
 *
 * FaceFusion operation:
 *   source = (arcface_embedding @ inswapper_EMAP) / ||arcface_embedding||
 *   target = target_embedding / ||target_embedding||
 *   blendWeight = lerp(0.35, -0.35, faceSwapperWeight)
 *   result = source * (1 - blendWeight) + target * blendWeight
 *
 * All arrays use row-major float order. The EMAP matrix must be extracted from
 * the final ONNX graph initializer in the exact matching INSwapper model.
 */
public final class InSwapperEmbedding {
    public static final int EMBEDDING_SIZE = 512;

    private InSwapperEmbedding() { }

    public static float[] prepare(
            float[] arcFaceEmbedding,
            float[] emapMatrix,
            float[] targetEmbedding,
            float faceSwapperWeight
    ) {
        requireLength(arcFaceEmbedding, EMBEDDING_SIZE, "ArcFace embedding");
        requireLength(targetEmbedding, EMBEDDING_SIZE, "Target embedding");
        requireLength(emapMatrix, EMBEDDING_SIZE * EMBEDDING_SIZE, "INSwapper EMAP");

        if (!Float.isFinite(faceSwapperWeight)
                || faceSwapperWeight < 0.0f || faceSwapperWeight > 1.0f) {
            throw new IllegalArgumentException("Face swapper weight must be between 0 and 1");
        }

        double sourceNorm = l2Norm(arcFaceEmbedding);
        double targetNorm = l2Norm(targetEmbedding);
        if (sourceNorm <= 1.0e-12 || targetNorm <= 1.0e-12) {
            throw new IllegalArgumentException("Face embeddings must have non-zero magnitude");
        }

        float[] transformedSource = new float[EMBEDDING_SIZE];
        for (int column = 0; column < EMBEDDING_SIZE; column++) {
            double sum = 0.0;
            for (int row = 0; row < EMBEDDING_SIZE; row++) {
                sum += (double) arcFaceEmbedding[row]
                        * emapMatrix[row * EMBEDDING_SIZE + column];
            }
            transformedSource[column] = (float) (sum / sourceNorm);
        }

        // Match FaceFusion's numpy.interp(weight, [0, 1], [0.35, -0.35]).
        float balanceWeight = 0.35f - 0.70f * faceSwapperWeight;
        float[] result = new float[EMBEDDING_SIZE];
        for (int i = 0; i < EMBEDDING_SIZE; i++) {
            float normalizedTarget = (float) (targetEmbedding[i] / targetNorm);
            result[i] = transformedSource[i] * (1.0f - balanceWeight)
                    + normalizedTarget * balanceWeight;
        }
        return result;
    }

    private static double l2Norm(float[] values) {
        double sum = 0.0;
        for (float value : values) {
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException("Embedding contains a non-finite value");
            }
            sum += (double) value * value;
        }
        return Math.sqrt(sum);
    }

    private static void requireLength(float[] values, int expected, String label) {
        if (values == null || values.length != expected) {
            throw new IllegalArgumentException(
                    label + " must contain exactly " + expected + " float values");
        }
    }
}
