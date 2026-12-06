package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker;
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;
import java.io.File;
import java.util.List;

/** Still-image MediaPipe Face Landmarker adapter. Returns dense normalized XYZ mesh points. */
public final class MediaPipeFaceMeshLandmarker implements AutoCloseable {
    public static final int MIN_LANDMARKS = 468;
    public static final int EXPECTED_LANDMARKS = 478;
    public static final class Result {
        public final float[] pointsXYZ;
        public final float[] fivePointsXY;
        Result(float[] xyz, float[] five) { pointsXYZ = xyz; fivePointsXY = five; }
    }
    private final FaceLandmarker landmarker;

    public MediaPipeFaceMeshLandmarker(Context context, File modelFile) throws Exception {
        if (context == null || modelFile == null || !modelFile.isFile() || modelFile.length() < 1024) {
            throw new IllegalArgumentException("A valid face_landmarker.task model file is required.");
        }
        BaseOptions base = BaseOptions.builder().setModelAssetPath(modelFile.getAbsolutePath()).build();
        FaceLandmarker.FaceLandmarkerOptions options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(base).setRunningMode(RunningMode.IMAGE).setNumFaces(1)
                .setOutputFaceBlendshapes(false).setOutputFacialTransformationMatrixes(false).build();
        landmarker = FaceLandmarker.createFromOptions(context, options);
    }

    public Result detect(Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) throw new IllegalArgumentException("A valid image is required.");
        MPImage image = new BitmapImageBuilder(bitmap).build();
        FaceLandmarkerResult result = landmarker.detect(image);
        List<List<NormalizedLandmark>> faces = result.faceLandmarks();
        if (faces == null || faces.isEmpty()) throw new IllegalStateException("MediaPipe did not find a face.");
        List<NormalizedLandmark> points = faces.get(0);
        if (points.size() < MIN_LANDMARKS) throw new IllegalStateException("MediaPipe returned fewer than 468 landmarks.");
        float[] xyz = new float[points.size() * 3];
        for (int i = 0; i < points.size(); i++) {
            NormalizedLandmark p = points.get(i);
            xyz[i * 3] = p.x() * bitmap.getWidth();
            xyz[i * 3 + 1] = p.y() * bitmap.getHeight();
            xyz[i * 3 + 2] = p.z() * bitmap.getWidth();
        }
        float[] five = fivePointAlignment(points, bitmap.getWidth(), bitmap.getHeight());
        return new Result(xyz, five);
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
        float[] a=xy(p,i,w,h),b=xy(p,j,w,h); return new float[]{(a[0]+b[0])*.5f,(a[1]+b[1])*.5f};
    }
    private static float[] xy(List<NormalizedLandmark> p,int i,int w,int h) {
        NormalizedLandmark v=p.get(i); return new float[]{v.x()*w,v.y()*h};
    }
    @Override public void close() { landmarker.close(); }
}
