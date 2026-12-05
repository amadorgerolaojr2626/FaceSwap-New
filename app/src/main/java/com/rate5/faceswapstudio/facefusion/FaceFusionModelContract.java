package com.rate5.faceswapstudio.facefusion;

import java.util.Arrays;
import java.util.Map;

/**
 * Conservative shape/name checks for the pinned FaceFusion 3.9.2 model path.
 * A match is only a preliminary signature check, never proof of model provenance.
 */
public final class FaceFusionModelContract {
    private static final long[] SWAPPER_SOURCE = {1, 512};
    private static final long[] SWAPPER_TARGET = {1, 3, 128, 128};
    private static final long[] SWAPPER_OUTPUT = {1, 3, 128, 128};
    private static final long[] ARCFACE_INPUT = {1, 3, 112, 112};
    private static final long[] ARCFACE_OUTPUT = {1, 512};

    private FaceFusionModelContract() { }

    public static String classify(Map<String, long[]> inputs, Map<String, long[]> outputs) {
        if (inputs == null || outputs == null) return "Unknown: missing graph metadata.";
        if (Arrays.equals(inputs.get("source"), SWAPPER_SOURCE)
                && Arrays.equals(inputs.get("target"), SWAPPER_TARGET)
                && containsShape(outputs, SWAPPER_OUTPUT)) {
            return "Tensor shapes resemble the FaceFusion INSwapper contract (128x128 target, 512-D source); provenance is unverified.";
        }
        if (inputs.size() == 1 && containsShape(inputs, ARCFACE_INPUT)
                && containsShape(outputs, ARCFACE_OUTPUT)) {
            return "Tensor shapes resemble the FaceFusion ArcFace contract (112x112 input, 512-D output); provenance is unverified.";
        }
        return "Unrecognized tensor shapes. This file is not confirmed as a FaceFusion INSwapper or ArcFace model.";
    }

    private static boolean containsShape(Map<String, long[]> tensors, long[] expected) {
        for (long[] actual : tensors.values()) {
            if (Arrays.equals(actual, expected)) return true;
        }
        return false;
    }
}
