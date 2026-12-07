package com.rate5.faceswapstudio.facefusion;

import android.content.Context;

import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter;

import java.io.File;
import java.util.List;

/**
 * Compatibility gate for optional pixel-level object segmentation models.
 *
 * The model must be a MediaPipe Tasks ImageSegmenter TFLite model with
 * category labels in its metadata. Validation deliberately does not install
 * or download a model automatically.
 */
public final class MediaPipeObjectSegmenter {
    private MediaPipeObjectSegmenter() { }

    public static void validate(Context context, File model) throws Exception {
        if (context == null || model == null || !model.isFile()) {
            throw new IllegalArgumentException("Select a local TFLite segmentation model first.");
        }
        ImageSegmenter segmenter = null;
        try {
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
            List<String> labels = segmenter.getLabels();
            if (labels == null || labels.size() < 2) {
                throw new IllegalArgumentException(
                        "This TFLite model has no usable multi-class label map. "
                        + "Choose a MediaPipe ImageSegmenter model with category labels.");
            }
            boolean hasBackground = false;
            for (String label : labels) {
                if (label != null && label.toLowerCase(java.util.Locale.US)
                        .contains("background")) {
                    hasBackground = true;
                    break;
                }
            }
            if (!hasBackground) {
                throw new IllegalArgumentException(
                        "The segmentation model must include a background category "
                        + "so foreground objects can be separated safely.");
            }
        } finally {
            if (segmenter != null) segmenter.close();
        }
    }
}
