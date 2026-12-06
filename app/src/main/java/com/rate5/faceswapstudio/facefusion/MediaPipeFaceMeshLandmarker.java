package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;

import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker;
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult;

import java.io.File;
import java.io.RandomAccessFile;
import java.nio.channels.FileChannel;
import java.nio.MappedByteBuffer;
import java.util.List;

/** Still-image MediaPipe Face Landmarker. Returns 478 dense mesh points in source-image pixels. */
public final class MediaPipeFaceMeshLandmarker implements AutoCloseable {
    public static final int LANDMARK_COUNT = 478;
    private final FaceLandmarker landmarker;

    public static final class Result {
        public final float[] pointsXY;
        public final float[] fivePointsXY;
        public final int landmarkCount;
        Result(float[] mesh, float[] five) {
            pointsXY = mesh;
            fivePointsXY = five;
            landmarkCount = mesh.length / 2;
        }
    }

    public MediaPipeFaceMeshLandmarker(Context context, File modelFile) throws Exception {
        if (context == null || modelFile == null || !modelFile.isFile()
                || modelFile.length() < 1024) {
            throw new IllegalArgumentException("A valid face_landmarker.task model file is required.");
        }
        try (RandomAccessFile file = new RandomAccessFile(modelFile, "r");
             FileChannel channel = file.getChannel()) {
            MappedByteBuffer model = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size());
            BaseOptions base = BaseOptions.builder().setModelAssetBuffer(model).build();
            FaceLandmarker.FaceLandmarkerOptions options =
                    FaceLandmarker.FaceLandmarkerOptions.builder()
                            .setBaseOptions(base)
                            .setRunningMode(RunningMode.IMAGE)
                            .setNumFaces(1)
                            .setOutputFaceBlendshapes(false)
                            .setOutputFacialTransformationMatrixes(false)
                            .build();
            landmarker = FaceLandmarker.createFromOptions(context, options);
        }
    }

    public static void validate(Context context, File modelFile) throws Exception {
        try (MediaPipeFaceMeshLandmarker ignored =
                     new MediaPipeFaceMeshLandmarker(context, modelFile)) {
            // Successful task initialization validates the MediaPipe bundle contract.
        }
    }

    /** Detects the selected SCRFD face in an expanded crop, then maps all mesh points back. */
    public Result detect(Bitmap image, ScrfdOutputDecoder.Detection selected) {
        if (image == null || image.isRecycled() || selected == null) {
            throw new IllegalArgumentException("Image and selected SCRFD face are required.");
        }
        int imageWidth = image.getWidth(), imageHeight = image.getHeight();
        float boxWidth = Math.max(1f, selected.box[2] - selected.box[0]);
        float boxHeight = Math.max(1f, selected.box[3] - selected.box[1]);
        int padX = Math.round(boxWidth * 0.32f);
        int padY = Math.round(boxHeight * 0.38f);
        int left = Math.max(0, (int) Math.floor(selected.box[0]) - padX);
        int top = Math.max(0, (int) Math.floor(selected.box[1]) - padY);
        int right = Math.min(imageWidth, (int) Math.ceil(selected.box[2]) + padX);
        int bottom = Math.min(imageHeight, (int) Math.ceil(selected.box[3]) + padY);
        if (right - left < 64 || bottom - top < 64) {
            throw new IllegalStateException("Selected face crop is too small for MediaPipe.");
        }

        Bitmap crop = Bitmap.createBitmap(image, left, top, right - left, bottom - top);
        try {
            MPImage input = new BitmapImageBuilder(crop).build();
            FaceLandmarkerResult result = landmarker.detect(input);
            List<List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>> faces =
                    result.faceLandmarks();
            if (faces == null || faces.isEmpty() || faces.get(0).size() < LANDMARK_COUNT) {
                throw new IllegalStateException("MediaPipe did not return the expected 478-point face mesh.");
            }
            List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark> face = faces.get(0);
            float[] mesh = new float[LANDMARK_COUNT * 2];
            for (int i = 0; i < LANDMARK_COUNT; i++) {
                float x = face.get(i).x();
                float y = face.get(i).y();
                if (!Float.isFinite(x) || !Float.isFinite(y)) {
                    throw new IllegalStateException("MediaPipe returned a non-finite landmark.");
                }
                mesh[i * 2] = left + x * crop.getWidth();
                mesh[i * 2 + 1] = top + y * crop.getHeight();
            }
            return new Result(mesh, toFivePoints(mesh));
        } finally {
            crop.recycle();
        }
    }

    /** INSwapper order: image-left eye, image-right eye, nose tip, image-left/right mouth corners. */
    public static float[] toFivePoints(float[] mesh) {
        if (mesh == null || mesh.length < LANDMARK_COUNT * 2) {
            throw new IllegalArgumentException("A 478-point MediaPipe face mesh is required.");
        }
        float[] eyeA = average(mesh, new int[]{33, 133, 159, 145});
        float[] eyeB = average(mesh, new int[]{362, 263, 386, 374});
        float[] mouthA = point(mesh, 61);
        float[] mouthB = point(mesh, 291);
        float[] leftEye = eyeA[0] <= eyeB[0] ? eyeA : eyeB;
        float[] rightEye = eyeA[0] <= eyeB[0] ? eyeB : eyeA;
        float[] leftMouth = mouthA[0] <= mouthB[0] ? mouthA : mouthB;
        float[] rightMouth = mouthA[0] <= mouthB[0] ? mouthB : mouthA;
        float[] nose = point(mesh, 1);
        return new float[]{leftEye[0], leftEye[1], rightEye[0], rightEye[1],
                nose[0], nose[1], leftMouth[0], leftMouth[1],
                rightMouth[0], rightMouth[1]};
    }

    private static float[] point(float[] mesh, int index) {
        return new float[]{mesh[index * 2], mesh[index * 2 + 1]};
    }

    private static float[] average(float[] mesh, int[] indices) {
        float x = 0, y = 0;
        for (int index : indices) {
            x += mesh[index * 2];
            y += mesh[index * 2 + 1];
        }
        return new float[]{x / indices.length, y / indices.length};
    }

    @Override public void close() {
        landmarker.close();
    }
}
