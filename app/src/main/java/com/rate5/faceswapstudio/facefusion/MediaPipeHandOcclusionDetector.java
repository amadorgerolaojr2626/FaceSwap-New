package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;

import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker;
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult;

import java.io.File;
import java.io.RandomAccessFile;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.List;

/**
 * Optional MediaPipe hand-landmark detector used to preserve target hands
 * over the swapped face. The resulting mask is a landmark approximation,
 * not a pixel-accurate hand segmentation model.
 */
public final class MediaPipeHandOcclusionDetector implements AutoCloseable {
    private final HandLandmarker landmarker;

    public MediaPipeHandOcclusionDetector(Context context, File modelFile) throws Exception {
        if (context == null || modelFile == null || !modelFile.isFile()
                || modelFile.length() < 1024) {
            throw new IllegalArgumentException("A valid hand_landmarker.task model is required.");
        }
        try (RandomAccessFile file = new RandomAccessFile(modelFile, "r");
             FileChannel channel = file.getChannel()) {
            MappedByteBuffer model = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size());
            BaseOptions base = BaseOptions.builder().setModelAssetBuffer(model).build();
            HandLandmarker.HandLandmarkerOptions options =
                    HandLandmarker.HandLandmarkerOptions.builder()
                            .setBaseOptions(base)
                            .setRunningMode(RunningMode.IMAGE)
                            .setNumHands(2)
                            .build();
            landmarker = HandLandmarker.createFromOptions(context, options);
        }
    }

    public static void validate(Context context, File modelFile) throws Exception {
        try (MediaPipeHandOcclusionDetector ignored =
                     new MediaPipeHandOcclusionDetector(context, modelFile)) {
            // Successful initialization validates the MediaPipe task bundle.
        }
    }

    /** Returns a frame-sized soft hand mask in original image coordinates. */
    public synchronized float[] detectMask(Bitmap image) {
        if (image == null || image.isRecycled()) {
            throw new IllegalArgumentException("A valid target image is required.");
        }
        int width = image.getWidth(), height = image.getHeight();
        int pixelCount = Math.multiplyExact(width, height);
        float[] combined = new float[pixelCount];
        MPImage input = new BitmapImageBuilder(image).build();
        HandLandmarkerResult result = landmarker.detect(input);
        List<List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>> hands =
                result.landmarks();
        if (hands == null || hands.isEmpty()) return combined;

        for (List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark> hand : hands) {
            if (hand == null || hand.size() < 21) continue;
            float[] points = new float[42];
            boolean valid = true;
            for (int i = 0; i < 21; i++) {
                float x = hand.get(i).x() * width;
                float y = hand.get(i).y() * height;
                if (!Float.isFinite(x) || !Float.isFinite(y)) {
                    valid = false;
                    break;
                }
                points[i * 2] = x;
                points[i * 2 + 1] = y;
            }
            if (!valid) continue;
            float[] mask = HandOcclusionMask.create(points, width, height, 0.17f);
            for (int i = 0; i < pixelCount; i++) {
                if (mask[i] > combined[i]) combined[i] = mask[i];
            }
        }
        return combined;
    }

    @Override public void close() {
        landmarker.close();
    }
}
