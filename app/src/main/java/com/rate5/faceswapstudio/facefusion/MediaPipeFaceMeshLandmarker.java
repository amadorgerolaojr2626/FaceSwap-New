package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker;
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult;
import java.io.File;
import java.io.FileInputStream;
import java.nio.channels.FileChannel;
import java.nio.MappedByteBuffer;
import java.util.List;

/** Still-image MediaPipe Face Landmarker adapter. Returns dense normalized XYZ mesh points. */
public final class MediaPipeFaceMeshLandmarker implements AutoCloseable {
    public static final int MIN_LANDMARKS = 468;
    public static final int EXPECTED_LANDMARKS = 478;

    public static final class Result {
        public final float[] pointsXYZ;
        public final float[] fivePointsXY;
        Result(float[] xyz, float[] five) {
            pointsXYZ = xyz;
            fivePointsXY = five;
        }
    }

    private final FaceLandmarker landmarker;

    public MediaPipeFaceMeshLandmarker(Context context, File modelFile) throws Exception {
        if (context == null || modelFile == null || !modelFile.isFile() || modelFile.length() < 1024) {
            throw new IllegalArgumentException("A valid face_landmarker.task model file is required.");
        }
        try (FileInputStream input = new FileInputStream(modelFile);
             FileChannel channel = input.getChannel()) {
            MappedByteBuffer modelBuffer = channel.map(FileChannel.MapMode.READ_ONLY, 0, modelFile.length());
            BaseOptions baseOptions = BaseOptions.builder()
                    .setModelAssetBuffer(modelBuffer)
                    .build();
            FaceLandmarker.FaceLandmarkerOptions options =
                    FaceLandmarker.FaceLandmarkerOptions.builder()
                            .setBaseOptions(baseOptions)
                            .setRunningMode(RunningMode.IMAGE)
                            .setNumFaces(5)
                            .build();
            landmarker = FaceLandmarker.createFromOptions(context, options);
        }
    }

    /** Finds the mesh corresponding to the face the user selected in SCRFD. */
    public Result detect(Bitmap bitmap, ScrfdOutputDecoder.Detection selectedFace) {
        if (bitmap == null || bitmap.isRecycled()) {
            throw new IllegalArgumentException("A valid image is required.");
        }
        if (selectedFace == null || selectedFace.box == null || selectedFace.box.length < 4) {
            throw new IllegalArgumentException("The selected SCRFD face is required.");
        }
        MPImage image = new BitmapImageBuilder(bitmap).build();
        try {
            FaceLandmarkerResult result = landmarker.detect(image);
            List<List<NormalizedLandmark>> faces = result.faceLandmarks();
            if (faces == null || faces.isEmpty()) {
                throw new IllegalStateException("MediaPipe did not find a face.");
            }
            int selectedIndex = selectFace(faces, selectedFace, bitmap.getWidth(), bitmap.getHeight());
            List<NormalizedLandmark> points = faces.get(selectedIndex);
            if (points.size() < MIN_LANDMARKS) {
                throw new IllegalStateException("MediaPipe returned fewer than 468 landmarks.");
            }
            float[] xyz = new float[points.size() * 3];
            for (int i = 0; i < points.size(); i++) {
                NormalizedLandmark p = points.get(i);
                xyz[i * 3] = p.x() * bitmap.getWidth();
                xyz[i * 3 + 1] = p.y() * bitmap.getHeight();
                xyz[i * 3 + 2] = p.z() * bitmap.getWidth();
            }
            return new Result(xyz, fivePointAlignment(points, bitmap.getWidth(), bitmap.getHeight()));
        } finally {
            image.close();
        }
    }

    private static int selectFace(List<List<NormalizedLandmark>> faces,
            ScrfdOutputDecoder.Detection selected, int width, int height) {
        float[] box = selected.box;
        double sx1 = box[0], sy1 = box[1], sx2 = box[2], sy2 = box[3];
        double scx = (sx1 + sx2) * 0.5, scy = (sy1 + sy2) * 0.5;
        double diagonal = Math.max(1.0, Math.hypot(sx2 - sx1, sy2 - sy1));
        int bestIndex = 0;
        double bestScore = -Double.MAX_VALUE;
        for (int i = 0; i < faces.size(); i++) {
            List<NormalizedLandmark> points = faces.get(i);
            if (points == null || points.size() < MIN_LANDMARKS) continue;
            double minX = Double.POSITIVE_INFINITY, minY = Double.POSITIVE_INFINITY;
            double maxX = Double.NEGATIVE_INFINITY, maxY = Double.NEGATIVE_INFINITY;
            for (NormalizedLandmark p : points) {
                double x = p.x() * width, y = p.y() * height;
                minX = Math.min(minX, x); minY = Math.min(minY, y);
                maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
            }
            double ix = Math.max(0.0, Math.min(sx2, maxX) - Math.max(sx1, minX));
            double iy = Math.max(0.0, Math.min(sy2, maxY) - Math.max(sy1, minY));
            double intersection = ix * iy;
            double union = Math.max(1.0, (sx2 - sx1) * (sy2 - sy1)
                    + (maxX - minX) * (maxY - minY) - intersection);
            double iou = intersection / union;
            double distance = Math.hypot((minX + maxX) * 0.5 - scx,
                    (minY + maxY) * 0.5 - scy) / diagonal;
            double score = iou - 0.15 * distance;
            if (score > bestScore) {
                bestScore = score;
                bestIndex = i;
            }
        }
        if (bestScore == -Double.MAX_VALUE) {
            throw new IllegalStateException("MediaPipe did not return a usable face mesh.");
        }
        return bestIndex;
    }

    /** Converts Face Mesh topology into the 68-point layout used by FaceFusion's mask builder. */
    public static float[] toFaceFusion68(float[] xyz) {
        if (xyz == null || xyz.length < MIN_LANDMARKS * 3) {
            throw new IllegalArgumentException("At least 468 XYZ landmarks are required.");
        }
        // Dlib-compatible order: jaw (17), brows (10), nose (9),
        // eyes (12), outer mouth (12), inner mouth (8).
        int[] map = {
            234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,
            70,63,105,66,107,336,296,334,293,300,
            168,6,197,1,5,4,19,94,2,
            33,7,163,144,145,153,362,382,381,380,374,373,
            61,185,40,39,37,0,291,409,270,269,267,375,
            78,191,80,81,82,13,312,311
        };
        float[] out = new float[136];
        for (int i = 0; i < 68; i++) {
            out[i * 2] = xyz[map[i] * 3];
            out[i * 2 + 1] = xyz[map[i] * 3 + 1];
        }
        return out;
    }

    private static float[] fivePointAlignment(List<NormalizedLandmark> p, int w, int h) {
        float[] a = midpoint(p, 33, 133, w, h);
        float[] b = midpoint(p, 362, 263, w, h);
        if (a[0] > b[0]) { float[] t = a; a = b; b = t; }
        float[] nose = xy(p, 1, w, h);
        float[] m1 = xy(p, 61, w, h), m2 = xy(p, 291, w, h);
        if (m1[0] > m2[0]) { float[] t = m1; m1 = m2; m2 = t; }
        return new float[]{a[0],a[1],b[0],b[1],nose[0],nose[1],m1[0],m1[1],m2[0],m2[1]};
    }

    private static float[] midpoint(List<NormalizedLandmark> p,int i,int j,int w,int h) {
        float[] a=xy(p,i,w,h),b=xy(p,j,w,h);
        return new float[]{(a[0]+b[0])*.5f,(a[1]+b[1])*.5f};
    }

    private static float[] xy(List<NormalizedLandmark> p,int i,int w,int h) {
        NormalizedLandmark v=p.get(i);
        return new float[]{v.x()*w,v.y()*h};
    }

    @Override public void close() { landmarker.close(); }
}
