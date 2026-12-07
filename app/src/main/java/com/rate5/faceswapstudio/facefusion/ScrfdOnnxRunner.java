package com.rate5.faceswapstudio.facefusion;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.lang.reflect.Array;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/** ONNX Runtime runner for FaceFusion's nine-output SCRFD detector. */
public final class ScrfdOnnxRunner implements AutoCloseable {
    private final OrtEnvironment environment;
    private final OrtSession session;
    private final int width;
    private final int height;
    private final String[] outputNames;
    private final String inputName;

    public ScrfdOnnxRunner(String modelPath, int detectorWidth, int detectorHeight)
            throws Exception {
        if (modelPath == null || modelPath.trim().isEmpty()
                || detectorWidth <= 0 || detectorHeight <= 0
                || detectorWidth % 32 != 0 || detectorHeight % 32 != 0) {
            throw new IllegalArgumentException("A model path and detector dimensions divisible by 32 are required.");
        }
        width = detectorWidth;
        height = detectorHeight;
        environment = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        try {
            session = environment.createSession(modelPath, options);
        } finally {
            options.close();
        }

        try {
            inputName = validateInput(session.getInputInfo());
            if (session.getOutputInfo().size() != ScrfdOutputDecoder.OUTPUT_COUNT) {
                throw new IllegalArgumentException("Expected nine SCRFD outputs; inspect this model's graph.");
            }
            outputNames = session.getOutputInfo().keySet().toArray(new String[0]);
            int[] strides = {8, 16, 32};
            for (int i = 0; i < outputNames.length; i++) {
                String name = outputNames[i];
                NodeInfo node = session.getOutputInfo().get(name);
                if (!(node.getInfo() instanceof TensorInfo)) {
                    throw new IllegalArgumentException("SCRFD output '" + name + "' must be a tensor.");
                }
                TensorInfo info = (TensorInfo) node.getInfo();
                if (info.type != OnnxJavaType.FLOAT) {
                    throw new IllegalArgumentException("SCRFD output '" + name + "' must be a FLOAT tensor.");
                }
                long expectedElements = (long) (width / strides[i % 3])
                        * (height / strides[i % 3]) * 2L
                        * (i < 3 ? 1L : (i < 6 ? 4L : 10L));
                long actualElements = 1L;
                for (long dimension : info.getShape()) {
                    if (dimension <= 0) {
                        throw new IllegalArgumentException("SCRFD output '" + name
                                + "' has a dynamic or invalid dimension; inspect this model before use.");
                    }
                    actualElements *= dimension;
                }
                if (actualElements != expectedElements) {
                    throw new IllegalArgumentException("SCRFD output '" + name
                            + "' has " + actualElements + " elements; expected "
                            + expectedElements + " for FaceFusion output position " + i + ".");
                }
            }
        } catch (Exception error) {
            session.close();
            throw error;
        }
    }

    /** Returns nine flattened outputs in the model's declared output order. */
    public synchronized float[][] run(float[] detectorInputNchw) throws Exception {
        return runInternal(detectorInputNchw, true);
    }

    /**
     * Fast path for the package's own preprocessor, which generates only finite
     * normalized channel values from 8-bit pixels. Keep run() validated for
     * external callers that may supply arbitrary tensors.
     */
    synchronized float[][] runPreprocessed(float[] detectorInputNchw) throws Exception {
        return runInternal(detectorInputNchw, false);
    }

    private float[][] runInternal(float[] detectorInputNchw, boolean validateFinite)
            throws Exception {
        int expected = Math.multiplyExact(3, Math.multiplyExact(width, height));
        if (detectorInputNchw == null || detectorInputNchw.length != expected) {
            throw new IllegalArgumentException("SCRFD input must contain exactly " + expected + " floats.");
        }
        if (validateFinite) {
            for (float value : detectorInputNchw) {
                if (!Float.isFinite(value)) {
                    throw new IllegalArgumentException("SCRFD input contains a non-finite value.");
                }
            }
        }

        long[] shape = {1, 3, height, width};
        try (OnnxTensor input = OnnxTensor.createTensor(
                    environment, FloatBuffer.wrap(detectorInputNchw), shape);
             OrtSession.Result result = session.run(
                    Collections.singletonMap(inputName, input),
                    new java.util.HashSet<>(java.util.Arrays.asList(outputNames)))) {
            float[][] outputs = new float[outputNames.length][];
            for (int i = 0; i < outputNames.length; i++) {
                Object value = result.get(outputNames[i]).get().getValue();
                outputs[i] = flatten(value);
            }
            return outputs;
        }
    }

    private String validateInput(Map<String, NodeInfo> inputs) {
        if (inputs == null || inputs.size() != 1) {
            throw new IllegalArgumentException("SCRFD model must expose exactly one input tensor; found "
                    + (inputs == null ? 0 : inputs.size()) + ".");
        }
        Map.Entry<String, NodeInfo> entry = inputs.entrySet().iterator().next();
        NodeInfo node = entry.getValue();
        if (node == null || !(node.getInfo() instanceof TensorInfo)) {
            throw new IllegalArgumentException("SCRFD input '" + entry.getKey() + "' must be a tensor.");
        }
        TensorInfo info = (TensorInfo) node.getInfo();
        if (info.type != OnnxJavaType.FLOAT) {
            throw new IllegalArgumentException("SCRFD input '" + entry.getKey() + "' must use FLOAT data.");
        }
        long[] shape = info.getShape();
        // SCRFD exports commonly declare dynamic spatial dimensions (-1).
        // The runner still supplies the configured concrete 640x640 tensor.
        boolean validShape = shape.length == 4
                && shape[0] == 1
                && shape[1] == 3
                && (shape[2] == -1 || shape[2] == height)
                && (shape[3] == -1 || shape[3] == width);
        if (!validShape) {
            throw new IllegalArgumentException("SCRFD input '" + entry.getKey()
                    + "' must be [1,3," + height + "," + width
                    + "] or use dynamic spatial dimensions; found "
                    + java.util.Arrays.toString(shape));
        }
        return entry.getKey();
    }

    private static float[] flatten(Object value) {
        if (value == null || !value.getClass().isArray()) {
            throw new IllegalArgumentException("SCRFD returned a non-array tensor value.");
        }
        float[] flattened = new float[countFloatValues(value)];
        fillFloatValues(value, flattened, new int[]{0});
        return flattened;
    }

    // Flatten ONNX's nested float arrays without boxing every value into Float
    // objects and growing an ArrayList on each video frame.
    private static int countFloatValues(Object array) {
        int count = 0;
        int length = Array.getLength(array);
        for (int i = 0; i < length; i++) {
            Object item = Array.get(array, i);
            if (item instanceof Float) {
                count++;
            } else if (item != null && item.getClass().isArray()) {
                count = Math.addExact(count, countFloatValues(item));
            } else {
                throw new IllegalArgumentException("SCRFD returned an unsupported tensor element type.");
            }
        }
        return count;
    }

    private static void fillFloatValues(Object array, float[] output, int[] index) {
        int length = Array.getLength(array);
        for (int i = 0; i < length; i++) {
            Object item = Array.get(array, i);
            if (item instanceof Float) {
                output[index[0]++] = (Float) item;
            } else if (item != null && item.getClass().isArray()) {
                fillFloatValues(item, output, index);
            } else {
                throw new IllegalArgumentException("SCRFD returned an unsupported tensor element type.");
            }
        }
    }

    @Override
    public void close() throws Exception {
        session.close();
    }
}
