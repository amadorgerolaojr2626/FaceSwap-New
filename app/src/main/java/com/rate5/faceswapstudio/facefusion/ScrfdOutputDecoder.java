package com.rate5.faceswapstudio.facefusion;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

/**
 * Decoder for FaceFusion's SCRFD output ordering:
 * scores at strides 8/16/32, then box distances at 8/16/32,
 * then five-point landmark distances at 8/16/32.
 *
 * The caller supplies flattened FLOAT outputs in row-major order and must
 * confirm their shapes against the selected SCRFD ONNX file first.
 */
public final class ScrfdOutputDecoder {
    public static final int OUTPUT_COUNT = 9;
    private static final int[] STRIDES = {8, 16, 32};
    private static final int ANCHORS_PER_CELL = 2;

    public static final class Detection {
        public final float score;
        public final float[] box;       // x1, y1, x2, y2 in original frame coordinates
        public final float[] landmarks; // left eye, right eye, nose, left mouth, right mouth

        Detection(float score, float[] box, float[] landmarks) {
            this.score = score;
            this.box = box;
            this.landmarks = landmarks;
        }
    }

    private ScrfdOutputDecoder() {
    }

    public static List<Detection> decode(
            float[][] outputs, int originalWidth, int originalHeight,
            int detectorWidth, int detectorHeight,
            int resizedWidth, int resizedHeight, float scoreThreshold) {
        if (outputs == null || outputs.length != OUTPUT_COUNT) {
            throw new IllegalArgumentException("SCRFD must return nine ordered output tensors.");
        }
        if (originalWidth <= 0 || originalHeight <= 0 || detectorWidth <= 0 || detectorHeight <= 0
                || detectorWidth % 32 != 0 || detectorHeight % 32 != 0
                || resizedWidth <= 0 || resizedHeight <= 0
                || resizedWidth > detectorWidth || resizedHeight > detectorHeight
                || scoreThreshold < 0.0f || scoreThreshold > 1.0f) {
            throw new IllegalArgumentException("Invalid SCRFD dimensions or score threshold.");
        }

        List<Detection> detections = new ArrayList<>();
        // FaceFusion scales detector coordinates back to the original frame,
        // not to the square/padded detector tensor.
        float scaleX = (float) originalWidth / resizedWidth;
        float scaleY = (float) originalHeight / resizedHeight;

        for (int level = 0; level < STRIDES.length; level++) {
            int stride = STRIDES[level];
            int gridWidth = detectorWidth / stride;
            int gridHeight = detectorHeight / stride;
            int count = gridWidth * gridHeight * ANCHORS_PER_CELL;
            float[] scores = requireLength(outputs[level], count, "score");
            float[] boxes = requireLength(outputs[level + 3], count * 4, "box");
            float[] landmarks = requireLength(outputs[level + 6], count * 10, "landmark");

            int index = 0;
            // SCRFD tensors are flattened in row-major order: y, then x, then anchor.
            for (int y = 0; y < gridHeight; y++) {
                for (int x = 0; x < gridWidth; x++) {
                    for (int anchor = 0; anchor < ANCHORS_PER_CELL; anchor++, index++) {
                        float score = scores[index];
                        if (!Float.isFinite(score) || score < scoreThreshold) {
                            continue;
                        }
                        float centerX = x * stride;
                        float centerY = y * stride;
                        int boxOffset = index * 4;
                        float x1 = (centerX - boxes[boxOffset] * stride) * scaleX;
                        float y1 = (centerY - boxes[boxOffset + 1] * stride) * scaleY;
                        float x2 = (centerX + boxes[boxOffset + 2] * stride) * scaleX;
                        float y2 = (centerY + boxes[boxOffset + 3] * stride) * scaleY;

                        float[] points = new float[10];
                        int pointOffset = index * 10;
                        for (int point = 0; point < 5; point++) {
                            points[point * 2] =
                                    (centerX + landmarks[pointOffset + point * 2] * stride) * scaleX;
                            points[point * 2 + 1] =
                                    (centerY + landmarks[pointOffset + point * 2 + 1] * stride) * scaleY;
                        }
                        detections.add(new Detection(score,
                                new float[] {x1, y1, x2, y2}, points));
                    }
                }
            }
        }
        // Suppress overlapping anchors across pyramid levels (standard SCRFD NMS).
        Collections.sort(detections, new Comparator<Detection>() {
            @Override public int compare(Detection left, Detection right) {
                return Float.compare(right.score, left.score);
            }
        });
        List<Detection> kept = new ArrayList<>();
        for (Detection candidate : detections) {
            boolean suppressed = false;
            for (Detection accepted : kept) {
                if (intersectionOverUnion(candidate.box, accepted.box) > 0.40f) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) kept.add(candidate);
        }
        return kept;
    }

    private static float intersectionOverUnion(float[] a, float[] b) {
        float left = Math.max(a[0], b[0]);
        float top = Math.max(a[1], b[1]);
        float right = Math.min(a[2], b[2]);
        float bottom = Math.min(a[3], b[3]);
        float intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
        float areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
        float areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
        float union = areaA + areaB - intersection;
        return union <= 0 ? 0 : intersection / union;
    }

    private static float[] requireLength(float[] values, int expected, String label) {
        if (values == null || values.length != expected) {
            throw new IllegalArgumentException("Unexpected SCRFD " + label
                    + " output length; expected " + expected + ".");
        }
        return values;
    }
}
