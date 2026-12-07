package com.rate5.faceswapstudio.facefusion;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/**
 * Executes FaceFusion's ArcFace recognizer ONNX model.
 *
 * Input is an already aligned 112x112 RGB crop prepared with
 * ArcFaceEmbeddingPreprocessor.prepareNchwRgb(). The returned 512 values are
 * L2-normalized, matching FaceFusion's calculate_face_embedding().
 *
 * Face detection and five-point landmark alignment are deliberately separate
 * prerequisites; this runner does not fabricate either stage.
 */
public final class ArcFaceOnnxRunner implements AutoCloseable {
    public static final int EMBEDDING_LENGTH = 512;
    private static final long[] INPUT_SHAPE = {1, 3, 112, 112};
    private static final long[] OUTPUT_SHAPE = {1, EMBEDDING_LENGTH};

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String outputName;

    public ArcFaceOnnxRunner(String modelPath) throws Exception {
        if (modelPath == null || modelPath.trim().isEmpty()) {
            throw new IllegalArgumentException("A local ArcFace ONNX model path is required.");
        }

        environment = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        try {
            session = environment.createSession(modelPath, options);
        } finally {
            options.close();
        }

        try {
            validateTensor(session.getInputInfo(), "input", INPUT_SHAPE);
            if (session.getOutputInfo().size() != 1) {
                throw new IllegalArgumentException("Expected one ArcFace output tensor.");
            }
            Map.Entry<String, NodeInfo> output =
                    session.getOutputInfo().entrySet().iterator().next();
            validateTensor(session.getOutputInfo(), output.getKey(), OUTPUT_SHAPE);
            outputName = output.getKey();
        } catch (Exception error) {
            session.close();
            throw error;
        }
    }

    /** Runs ArcFace on one aligned crop and returns its normalized 512-D embedding. */
    public synchronized float[] run(float[] alignedCropNchw) throws Exception {
        return runInternal(alignedCropNchw, true);
    }

    /**
     * Trusted video fast path. ArcFaceEmbeddingPreprocessor creates this tensor
     * directly from 8-bit ARGB channels, so every value is finite by construction.
     * Keep run() validating inputs supplied by general callers.
     */
    synchronized float[] runPreprocessed(float[] alignedCropNchw) throws Exception {
        return runInternal(alignedCropNchw, false);
    }

    private float[] runInternal(float[] alignedCropNchw, boolean validateFiniteValues)
            throws Exception {
        if (alignedCropNchw == null || alignedCropNchw.length != 3 * 112 * 112) {
            throw new IllegalArgumentException("ArcFace input must contain exactly 3 x 112 x 112 floats.");
        }
        if (validateFiniteValues) {
            for (float value : alignedCropNchw) {
                if (Float.isNaN(value) || Float.isInfinite(value)) {
                    throw new IllegalArgumentException("ArcFace input contains a non-finite value.");
                }
            }
        }

        long[] shape = {1, 3, 112, 112};
        try (OnnxTensor inputTensor = OnnxTensor.createTensor(
                    environment, FloatBuffer.wrap(alignedCropNchw), shape);
             OrtSession.Result result = session.run(createInputs(inputTensor),
                    Collections.singleton(outputName))) {
            Object output = result.get(outputName).get().getValue();
            if (!(output instanceof float[][])) {
                throw new IllegalStateException("ArcFace returned an unexpected output data type.");
            }
            float[][] batch = (float[][]) output;
            if (batch.length != 1 || batch[0].length != EMBEDDING_LENGTH) {
                throw new IllegalStateException("ArcFace returned an unexpected output shape.");
            }
            return ArcFaceEmbeddingPreprocessor.normalizeEmbedding(batch[0]);
        }
    }

    private static Map<String, OnnxTensor> createInputs(OnnxTensor input) {
        Map<String, OnnxTensor> inputs = new HashMap<>();
        inputs.put("input", input);
        return inputs;
    }

    private static void validateTensor(Map<String, NodeInfo> nodes,
                                       String name, long[] expectedShape) {
        NodeInfo node = nodes.get(name);
        if (node == null || !(node.getInfo() instanceof TensorInfo)) {
            throw new IllegalArgumentException("Missing tensor named '" + name + "'.");
        }
        TensorInfo info = (TensorInfo) node.getInfo();
        if (info.type != OnnxJavaType.FLOAT) {
            throw new IllegalArgumentException("Tensor '" + name + "' must use FLOAT data.");
        }
        long[] actual = info.getShape();
        if (!isCompatibleShape(actual, expectedShape)) {
            throw new IllegalArgumentException("Tensor '" + name + "' has shape "
                    + java.util.Arrays.toString(actual) + "; expected "
                    + java.util.Arrays.toString(expectedShape)
                    + " (a dynamic batch dimension of -1 is also supported).");
        }
    }

    /**
     * ONNX models commonly declare the batch dimension as dynamic (-1).
     * The app still submits exactly one face with a concrete [1,3,112,112]
     * tensor; only the model metadata is allowed to use -1 for batch.
     */
    static boolean isCompatibleShape(long[] actual, long[] expected) {
        if (actual == null || expected == null || actual.length != expected.length) {
            return false;
        }
        for (int i = 0; i < expected.length; i++) {
            if (actual[i] == expected[i]) continue;
            if (i == 0 && actual[i] == -1 && expected[i] == 1) continue;
            return false;
        }
        return true;
    }

    @Override
    public void close() throws Exception {
        session.close();
    }
}
