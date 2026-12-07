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
 * Runs the FaceFusion INSwapper 128 ONNX network.
 *
 * Inputs must already be prepared using FaceFusion's preprocessing:
 * - sourceEmbedding: 512 values after the INSwapper model-initializer
 *   (EMAP) projection and FaceFusion embedding balancing.
 * - targetCrop: RGB float tensor in NCHW order, shape [1,3,128,128],
 *   scaled to [0,1] (FaceFusion mean=0 and standard_deviation=1).
 *
 * This class deliberately does not invent a face detector, landmark aligner,
 * ArcFace embedding, or EMAP matrix. Those upstream stages must provide
 * correctly prepared tensors before this inference boundary is called.
 */
public final class InSwapperOnnxRunner implements AutoCloseable {
    public static final int EMBEDDING_LENGTH = 512;
    public static final int CROP_CHANNELS = 3;
    public static final int CROP_SIZE = 128;
    private static final long[] SOURCE_SHAPE = {1, EMBEDDING_LENGTH};
    private static final long[] TARGET_SHAPE = {1, CROP_CHANNELS, CROP_SIZE, CROP_SIZE};
    private static final long[] OUTPUT_SHAPE = {1, CROP_CHANNELS, CROP_SIZE, CROP_SIZE};

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String outputName;\n    private final float[] videoOutputScratch =\n            new float[CROP_CHANNELS * CROP_SIZE * CROP_SIZE];

    public InSwapperOnnxRunner(String modelPath) throws Exception {
        if (modelPath == null || modelPath.trim().isEmpty()) {
            throw new IllegalArgumentException("A local INSwapper ONNX model path is required.");
        }
        environment = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        try {
            session = environment.createSession(modelPath, options);
        } finally {
            options.close();
        }

        try {
            validateTensor(session.getInputInfo(), "source", SOURCE_SHAPE);
            validateTensor(session.getInputInfo(), "target", TARGET_SHAPE);
            if (session.getOutputInfo().size() != 1) {
                throw new IllegalArgumentException("Expected one INSwapper output tensor.");
            }
            Map.Entry<String, NodeInfo> output = session.getOutputInfo().entrySet().iterator().next();
            validateTensor(session.getOutputInfo(), output.getKey(), OUTPUT_SHAPE);
            outputName = output.getKey();
        } catch (Exception error) {
            session.close();
            throw error;
        }
    }

    /**
     * Executes INSwapper and returns the generated RGB crop as flat NCHW data.
     * The returned values are normally in [0,1]; clamp only during image
     * conversion, as FaceFusion does after converting NCHW back to HWC.
     */
    public synchronized float[] run(float[] sourceEmbedding, float[] targetCrop) throws Exception {
        return runInternal(sourceEmbedding, targetCrop, false);
    }

    /** Video-only path: the generated crop is consumed immediately by the compositor,
     * so its flat output buffer can be reused safely on the next frame. */
    synchronized float[] runForVideo(float[] sourceEmbedding, float[] targetCrop) throws Exception {
        return runInternal(sourceEmbedding, targetCrop, true);
    }

    private float[] runInternal(float[] sourceEmbedding, float[] targetCrop,
                                boolean reuseOutputBuffer) throws Exception {
        requireLength(sourceEmbedding, EMBEDDING_LENGTH, "sourceEmbedding");
        requireLength(targetCrop, CROP_CHANNELS * CROP_SIZE * CROP_SIZE, "targetCrop");
        requireFinite(sourceEmbedding, "sourceEmbedding");
        requireFinite(targetCrop, "targetCrop");

        try (OnnxTensor sourceTensor = OnnxTensor.createTensor(
                    environment, FloatBuffer.wrap(sourceEmbedding), SOURCE_SHAPE);
             OnnxTensor targetTensor = OnnxTensor.createTensor(
                    environment, FloatBuffer.wrap(targetCrop), TARGET_SHAPE);
             OrtSession.Result result = session.run(createInputs(sourceTensor, targetTensor),
                    Collections.singleton(outputName))) {

            Object value = result.get(outputName).get().getValue();
            if (!(value instanceof float[][][][])) {
                throw new IllegalStateException("INSwapper returned an unexpected output data type.");
            }
            float[][][][] batch = (float[][][][]) value;
            if (batch.length != 1 || batch[0].length != CROP_CHANNELS
                    || batch[0][0].length != CROP_SIZE
                    || batch[0][0][0].length != CROP_SIZE) {
                throw new IllegalStateException("INSwapper returned an unexpected output shape.");
            }

            float[] flattened = reuseOutputBuffer
                    ? videoOutputScratch : new float[CROP_CHANNELS * CROP_SIZE * CROP_SIZE];
            int index = 0;
            for (int channel = 0; channel < CROP_CHANNELS; channel++) {
                for (int y = 0; y < CROP_SIZE; y++) {
                    for (int x = 0; x < CROP_SIZE; x++) {
                        flattened[index++] = batch[0][channel][y][x];
                    }
                }
            }
            return flattened;
        }
    }

    private static Map<String, OnnxTensor> createInputs(OnnxTensor source, OnnxTensor target) {
        Map<String, OnnxTensor> inputs = new HashMap<>();
        inputs.put("source", source);
        inputs.put("target", target);
        return inputs;
    }

    private static void validateTensor(Map<String, NodeInfo> nodes, String name, long[] expectedShape) {
        NodeInfo node = nodes.get(name);
        if (node == null || !(node.getInfo() instanceof TensorInfo)) {
            throw new IllegalArgumentException("Missing tensor named '" + name + "'.");
        }
        TensorInfo info = (TensorInfo) node.getInfo();
        if (info.type != OnnxJavaType.FLOAT) {
            throw new IllegalArgumentException("Tensor '" + name + "' must use FLOAT data.");
        }
        long[] actual = info.getShape();
        if (!java.util.Arrays.equals(actual, expectedShape)) {
            throw new IllegalArgumentException("Tensor '" + name + "' has shape "
                    + java.util.Arrays.toString(actual) + "; expected "
                    + java.util.Arrays.toString(expectedShape) + ".");
        }
    }

    private static void requireLength(float[] values, int expected, String name) {
        if (values == null || values.length != expected) {
            throw new IllegalArgumentException(name + " must contain exactly " + expected + " floats.");
        }
    }

    private static void requireFinite(float[] values, String name) {
        for (float value : values) {
            if (Float.isNaN(value) || Float.isInfinite(value)) {
                throw new IllegalArgumentException(name + " contains a non-finite value.");
            }
        }
    }

    @Override
    public void close() throws Exception {
        session.close();
    }
}
