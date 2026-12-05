package com.rate5.faceswapstudio.facefusion;

/**
 * Implements FaceFusion's INSwapper source-embedding preparation and
 * embedding balancing steps.
 *
 * The caller must supply the 512x512 model initializer (EMAP) extracted from
 * the exact INSwapper ONNX file, plus ArcFace embeddings for source and target.
 * The matrix is row-major. This class does not substitute or approximate EMAP.
 */
public final class InSwapperEmbeddingPreprocessor {
    public static final int EMBEDDING_SIZE = 512;
    private static final int MATRIX_SIZE = EMBEDDING_SIZE * EMBEDDING_SIZE;

    private InSwapperEmbeddingPreprocessor() {
    }

    /**
     * FaceFusion equivalent:
     * source_embedding = source_face.embedding.reshape((1, -1))
     * source_embedding = dot(source_embedding, model_initializer)
     *                   / norm(source_face.embedding)
     */
    public static float[] prepareSourceEmbedding(float[] sourceEmbedding, float[] emap) {
        requireVector(sourceEmbedding, "sourceEmbedding");
        if (emap == null || emap.length != MATRIX_SIZE) {
            throw new IllegalArgumentException("EMAP must contain exactly 512 x 512 floats.");
        }
        requireFinite(emap, "EMAP");

        double originalNorm = norm(sourceEmbedding);
        if (originalNorm <= 1.0e-12) {
            throw new IllegalArgumentException("Source embedding norm is zero.");
        }

        float[] projected = new float[EMBEDDING_SIZE];
        for (int column = 0; column < EMBEDDING_SIZE; column++) {
            double sum = 0.0;
            for (int row = 0; row < EMBEDDING_SIZE; row++) {
                sum += (double) sourceEmbedding[row] * emap[row * EMBEDDING_SIZE + column];
            }
            projected[column] = (float) (sum / originalNorm);
        }
        requireFinite(projected, "projected source embedding");
        return projected;
    }

    /**
     * FaceFusion equivalent of balance_source_embedding for INSwapper.
     * FaceFusion maps its UI weight [0,1] to [0.35,-0.35], normalizes the
     * target embedding, then blends source and target embeddings.
     */
    public static float[] balanceSourceEmbedding(
            float[] preparedSourceEmbedding,
            float[] targetEmbedding,
            float faceSwapperWeight) {
        requireVector(preparedSourceEmbedding, "preparedSourceEmbedding");
        requireVector(targetEmbedding, "targetEmbedding");
        if (Float.isNaN(faceSwapperWeight) || Float.isInfinite(faceSwapperWeight)
                || faceSwapperWeight < 0.0f || faceSwapperWeight > 1.0f) {
            throw new IllegalArgumentException("FaceFusion swap weight must be between 0 and 1.");
        }

        double targetNorm = norm(targetEmbedding);
        if (targetNorm <= 1.0e-12) {
            throw new IllegalArgumentException("Target embedding norm is zero.");
        }

        float mappedWeight = 0.35f + faceSwapperWeight * (-0.70f);
        float sourceScale = 1.0f - mappedWeight;
        float[] balanced = new float[EMBEDDING_SIZE];
        for (int i = 0; i < EMBEDDING_SIZE; i++) {
            float normalizedTarget = (float) (targetEmbedding[i] / targetNorm);
            balanced[i] = preparedSourceEmbedding[i] * sourceScale
                    + normalizedTarget * mappedWeight;
        }
        requireFinite(balanced, "balanced source embedding");
        return balanced;
    }

    private static void requireVector(float[] values, String name) {
        if (values == null || values.length != EMBEDDING_SIZE) {
            throw new IllegalArgumentException(name + " must contain exactly 512 floats.");
        }
        requireFinite(values, name);
    }

    private static double norm(float[] values) {
        double sum = 0.0;
        for (float value : values) {
            sum += (double) value * value;
        }
        return Math.sqrt(sum);
    }

    private static void requireFinite(float[] values, String name) {
        for (float value : values) {
            if (Float.isNaN(value) || Float.isInfinite(value)) {
                throw new IllegalArgumentException(name + " contains a non-finite value.");
            }
        }
    }
}
