package com.rate5.faceswapstudio.facefusion;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/**
 * Runs the pinned FaceFusion INSwapper graph with already-prepared tensors.
 *
 * Inputs must follow FaceFusion preprocessing exactly:
 * - sourceEmbedding: 512 values from InSwapperEmbedding.prepare(...)
 * - targetRgbNchw: RGB target crop, float32, NCHW, 128x128, values in [0,1]
 *
 * This class intentionally does not detect or align faces. Those stages must
 * provide the exact FaceFusion crop before this runner is called.
 */
public final class InSwapperRunner implements AutoCloseable {
    public static final int TARGET_FLOATS = 3 * 128 * 128;
    private static final long[] SOURCE_SHAPE = {1, 512};
    private static final long[] TARGET_SHAPE = {1, 3, 128, 128};

    private final OrtEnvironment environment;
    private final OrtSession session;

    public InSwapperRunner(String modelPath) throws OrtException {
        if (modelPath == null || modelPath.trim().isEmpty()) {
            throw new IllegalArgumentException("INSwapper model path is required.");
        }
        environment = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        try {
            session = environment.createSession(modelPath, options);
        } finally {
            options.close();
        }
        validateSessionSignature(session);
    }

    /** Returns the raw NCHW RGB model output as 3*128*128 float values. */
    public synchronized float[] run(float[] sourceEmbedding, float[] targetRgbNchw)
            throws OrtException {
        requireFiniteLength(sourceEmbedding, InSwapperEmbedding.EMBEDDING_SIZE,
                "Source embedding");
        requireFiniteLength(targetRgbNchw, TARGET_FLOATS, "Target crop");

        Map<String, OnnxTensor> inputs = new HashMap<>();
        try (OnnxTensor source = OnnxTensor.createTensor(environment,
                     FloatBuffer.wrap(sourceEmbedding), SOURCE_SHAPE);
             OnnxTensor target = OnnxTensor.createTensor(environment,
                     FloatBuffer.wrap(targetRgbNchw), TARGET_SHAPE)) {
            inputs.put("source", source);
            inputs.put("target", target);
            try (OrtSession.Result result = session.run(inputs)) {
                if (result.size() < 1) {
                    throw new IllegalStateException("INSwapper returned no output tensor.");
                }
                OnnxValue value = result.get(0);
                if (value == null) {
                    throw new IllegalStateException("INSwapper output is empty.");
                }
                Object raw = value.getValue();
                if (!(raw instanceof float[][][][])) {
                    throw new IllegalStateException(
                            "INSwapper output is not a float32 NCHW tensor.");
                }
                float[][][][] output = (float[][][][]) raw;
                if (output.length != 1 || output[0].length != 3
                        || output[0][0].length != 128
                        || output[0][1].length != 128
                        || output[0][2].length != 128) {
                    throw new IllegalStateException(
                            "INSwapper output dimensions are not [1,3,128,128].");
                }
                float[] flattened = new float[TARGET_FLOATS];
                int index = 0;
                for (int channel = 0; channel < 3; channel++) {
                    for (int y = 0; y < 128; y++) {
                        for (int x = 0; x < 128; x++) {
                            float sample = output[0][channel][y][x];
                            if (!Float.isFinite(sample)) {
                                throw new IllegalStateException(
                                        "INSwapper output contains a non-finite value.");
                            }
                            flattened[index++] = sample;
                        }
                    }
                }
                return flattened;
            }
        }
    }

    private static void validateSessionSignature(OrtSession session) throws OrtException {
        Map<String, long[]> inputs = new HashMap<>();
        session.getInputInfo().forEach((name, node) -> {
            Object info = node.getInfo();
            if (info instanceof ai.onnxruntime.TensorInfo) {
                inputs.put(name, ((ai.onnxruntime.TensorInfo) info).getShape());
            }
        });
        if (inputs.size() != 2
                || !java.util.Arrays.equals(inputs.get("source"), SOURCE_SHAPE)
                || !java.util.Arrays.equals(inputs.get("target"), TARGET_SHAPE)) {
            throw new IllegalArgumentException(
                    "Selected ONNX file does not expose the expected INSwapper inputs.");
        }
        boolean outputFound = session.getOutputInfo().values().stream().anyMatch(node -> {
            Object info = node.getInfo();
            return info instanceof ai.onnxruntime.TensorInfo
                    && java.util.Arrays.equals(
                            ((ai.onnxruntime.TensorInfo) info).getShape(), TARGET_SHAPE);
        });
        if (!outputFound) {
            throw new IllegalArgumentException(
                    "Selected ONNX file does not expose a [1,3,128,128] output.");
        }
    }

    private static void requireFiniteLength(float[] values, int expected, String label) {
        if (values == null || values.length != expected) {
            throw new IllegalArgumentException(label + " must contain "
                    + expected + " float values.");
        }
        for (float value : values) {
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException(label + " contains a non-finite value.");
            }
        }
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
