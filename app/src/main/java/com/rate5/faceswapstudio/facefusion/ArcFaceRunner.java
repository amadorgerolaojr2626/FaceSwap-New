package com.rate5.faceswapstudio.facefusion;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.Map;

/**
 * Executes the FaceFusion ArcFace ONNX recognizer on an already aligned crop.
 * The caller must apply FaceFusion's arcface_112_v2 five-point alignment,
 * BGR-to-RGB conversion, pixel/127.5 - 1 normalization, and NCHW layout.
 */
public final class ArcFaceRunner implements AutoCloseable {
    public static final int INPUT_FLOATS = 3 * 112 * 112;
    private static final long[] INPUT_SHAPE = {1, 3, 112, 112};
    private static final long[] OUTPUT_SHAPE = {1, 512};

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String inputName;
    private final String outputName;

    public ArcFaceRunner(String modelPath) throws OrtException {
        if (modelPath == null || modelPath.trim().isEmpty()) {
            throw new IllegalArgumentException("ArcFace model path is required.");
        }
        environment = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        try {
            session = environment.createSession(modelPath, options);
        } finally {
            options.close();
        }
        inputName = findTensor(session.getInputInfo(), INPUT_SHAPE, "input");
        outputName = findTensor(session.getOutputInfo(), OUTPUT_SHAPE, "output");
        if (session.getInputInfo().size() != 1 || session.getOutputInfo().size() < 1) {
            session.close();
            throw new IllegalArgumentException("Unexpected ArcFace graph input/output count.");
        }
    }

    /** Returns the raw 512-dimensional ArcFace embedding. */
    public synchronized float[] run(float[] alignedRgbNchw) throws OrtException {
        if (alignedRgbNchw == null || alignedRgbNchw.length != INPUT_FLOATS) {
            throw new IllegalArgumentException("ArcFace input must contain "
                    + INPUT_FLOATS + " float values.");
        }
        for (float value : alignedRgbNchw) {
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException("ArcFace input contains a non-finite value.");
            }
        }
        try (OnnxTensor input = OnnxTensor.createTensor(environment,
                FloatBuffer.wrap(alignedRgbNchw), INPUT_SHAPE);
             OrtSession.Result result = session.run(Collections.singletonMap(inputName, input))) {
            Object raw = result.get(outputName).orElseThrow(
                    () -> new IllegalStateException("ArcFace output tensor is missing."))
                    .getValue();
            if (!(raw instanceof float[][])) {
                throw new IllegalStateException("ArcFace output is not a float32 matrix.");
            }
            float[][] matrix = (float[][]) raw;
            if (matrix.length != 1 || matrix[0].length != 512) {
                throw new IllegalStateException("ArcFace output must have shape [1,512].");
            }
            float[] embedding = matrix[0].clone();
            double normSquared = 0.0;
            for (float value : embedding) {
                if (!Float.isFinite(value)) {
                    throw new IllegalStateException("ArcFace output contains a non-finite value.");
                }
                normSquared += (double) value * value;
            }
            if (normSquared <= 1.0e-24) {
                throw new IllegalStateException("ArcFace returned a zero embedding.");
            }
            return embedding;
        }
    }

    private static String findTensor(Map<String, ai.onnxruntime.NodeInfo> nodes,
                                     long[] expectedShape, String label) {
        for (Map.Entry<String, ai.onnxruntime.NodeInfo> entry : nodes.entrySet()) {
            Object info = entry.getValue().getInfo();
            if (info instanceof ai.onnxruntime.TensorInfo
                    && java.util.Arrays.equals(
                    ((ai.onnxruntime.TensorInfo) info).getShape(), expectedShape)) {
                return entry.getKey();
            }
        }
        throw new IllegalArgumentException("No expected ArcFace " + label
                + " tensor with shape " + java.util.Arrays.toString(expectedShape));
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
