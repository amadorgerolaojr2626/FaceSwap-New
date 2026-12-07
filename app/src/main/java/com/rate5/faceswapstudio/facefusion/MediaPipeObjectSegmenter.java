package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;

import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.ByteBufferExtractor;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter;
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenterResult;

import java.io.File;
import java.nio.ByteBuffer;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Optional MediaPipe Tasks pixel segmenter for foreground objects near the
 * tracked face. Only recognized object classes are restored; background and
 * person pixels are deliberately excluded so the target face is not copied
 * back over the face swap.
 */
public final class MediaPipeObjectSegmenter implements AutoCloseable {
    private static final Set<String> OCCLUDER_LABELS = new HashSet<>();
    static {
        String[] names = {
            "bottle", "cup", "wine glass", "glass", "fork", "knife", "spoon",
            "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
            "carrot", "hot dog", "pizza", "donut", "cake", "cell phone",
            "phone", "remote", "keyboard", "mouse", "scissors", "toothbrush",
            "book", "microwave", "hair drier", "hair dryer", "teddy bear"
        };
        for (String name : names) OCCLUDER_LABELS.add(name);
    }

    private final ImageSegmenter segmenter;
    private final List<String> labels;
    private long frameTimestampMs;

    private MediaPipeObjectSegmenter(Context context, File model) throws Exception {
        BaseOptions baseOptions = BaseOptions.builder()
                .setModelAssetPath(model.getAbsolutePath())
                .build();
        ImageSegmenter.ImageSegmenterOptions options =
                ImageSegmenter.ImageSegmenterOptions.builder()
                        .setBaseOptions(baseOptions)
                        .setRunningMode(RunningMode.VIDEO)
                        .setOutputCategoryMask(true)
                        .setOutputConfidenceMasks(false)
                        .build();
        segmenter = ImageSegmenter.createFromOptions(context, options);
        labels = segmenter.getLabels();
        if (labels == null || labels.size() < 2) {
            segmenter.close();
            throw new IllegalArgumentException(
                    "The TFLite model has no usable category labels.");
        }
    }

    public static void validate(Context context, File model) throws Exception {
        MediaPipeObjectSegmenter probe = new MediaPipeObjectSegmenter(context, model);
        try {
            boolean background = false;
            for (String label : probe.labels) {
                if (label != null && label.toLowerCase(Locale.US).contains("background")) {
                    background = true;
                    break;
                }
            }
            if (!background) {
                throw new IllegalArgumentException(
                        "Choose a MediaPipe ImageSegmenter model with a background category.");
            }
            boolean supportedOccluder = false;
            for (String label : probe.labels) {
                if (label != null && OCCLUDER_LABELS.contains(
                        label.trim().toLowerCase(Locale.US))) {
                    supportedOccluder = true;
                    break;
                }
            }
            if (!supportedOccluder) {
                throw new IllegalArgumentException(
                        "This model has no supported object categories. Choose a model " +
                        "that can identify items such as cups, bottles, phones, or food.");
            }
        } finally {
            probe.close();
        }
    }

    public static MediaPipeObjectSegmenter create(Context context, File model)
            throws Exception {
        return new MediaPipeObjectSegmenter(context, model);
    }

    /**
     * Returns a frame-sized soft-ready mask for known object classes near the
     * selected face. Unknown classes are ignored instead of preserving the
     * whole foreground. The face box is [left, top, right, bottom] in pixels.
     */
    public synchronized float[] detectMask(Bitmap frame, float[] faceBox)
            throws Exception {
        if (frame == null || frame.isRecycled() || faceBox == null || faceBox.length < 4) {
            throw new IllegalArgumentException("A valid frame and face box are required.");
        }
        int width = frame.getWidth();
        int height = frame.getHeight();
        float[] mask = new float[Math.multiplyExact(width, height)];
        if (frameTimestampMs == Long.MAX_VALUE) frameTimestampMs = 0L;
        frameTimestampMs += 33L;

        MPImage input = new BitmapImageBuilder(frame).build();
        ImageSegmenterResult result = null;
        MPImage category = null;
        try {
            result = segmenter.segmentForVideo(input, frameTimestampMs);
            if (!result.categoryMask().isPresent()) return mask;
            category = result.categoryMask().get();
            ByteBuffer bytes = ByteBufferExtractor.extract(category);
            bytes.rewind();
            int maskWidth = category.getWidth();
            int maskHeight = category.getHeight();
            if (maskWidth <= 0 || maskHeight <= 0
                    || bytes.remaining() < maskWidth * maskHeight) return mask;

            boolean[] objectClass = new boolean[labels.size()];
            for (int i = 0; i < labels.size(); i++) {
                String label = labels.get(i);
                if (label != null) {
                    objectClass[i] = OCCLUDER_LABELS.contains(
                            label.trim().toLowerCase(Locale.US));
                }
            }

            float faceWidth = Math.max(1.0f, faceBox[2] - faceBox[0]);
            float faceHeight = Math.max(1.0f, faceBox[3] - faceBox[1]);
            int left = clamp((int) (faceBox[0] - faceWidth * 0.85f), 0, width - 1);
            int right = clamp((int) (faceBox[2] + faceWidth * 0.85f), 0, width - 1);
            int top = clamp((int) (faceBox[1] - faceHeight * 0.85f), 0, height - 1);
            int bottom = clamp((int) (faceBox[3] + faceHeight * 0.85f), 0, height - 1);
            for (int y = top; y <= bottom; y++) {
                int my = Math.min(maskHeight - 1,
                        Math.max(0, (int) ((long) y * maskHeight / height)));
                for (int x = left; x <= right; x++) {
                    int mx = Math.min(maskWidth - 1,
                            Math.max(0, (int) ((long) x * maskWidth / width)));
                    int categoryId = bytes.get(my * maskWidth + mx) & 0xff;
                    if (categoryId < objectClass.length && objectClass[categoryId]) {
                        mask[y * width + x] = 1.0f;
                    }
                }
            }
            return mask;
        } finally {
            if (category != null) category.close();
            if (input != null) input.close();
        }
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    @Override public synchronized void close() {
        segmenter.close();
    }
}
