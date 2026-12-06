package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.media.MediaMetadataRetriever;
import android.net.Uri;

import java.util.ArrayList;
import java.util.List;

/**
 * Local MP4 frame sampler and lightweight face-track continuity check.
 * Samples a short segment at 5 fps and keeps the first frame for manual
 * target-face selection. It does not encode or export a swapped video.
 */
public final class VideoFrameAnalyzer {
    private static final long TEST_DURATION_US = 2_000_000L;
    private static final long FRAME_INTERVAL_US = 200_000L;
    private static final int MAX_EDGE = 720;

    public static final class Result {
        public final Bitmap firstFrame;
        public final List<ScrfdOutputDecoder.Detection> firstFrameFaces;
        public final int framesAnalyzed;
        public final int framesWithFaces;
        public final int trackMatches;
        public final long durationMs;

        Result(Bitmap firstFrame,
               List<ScrfdOutputDecoder.Detection> firstFrameFaces,
               int framesAnalyzed, int framesWithFaces,
               int trackMatches, long durationMs) {
            this.firstFrame = firstFrame;
            this.firstFrameFaces = firstFrameFaces;
            this.framesAnalyzed = framesAnalyzed;
            this.framesWithFaces = framesWithFaces;
            this.trackMatches = trackMatches;
            this.durationMs = durationMs;
        }
    }

    private VideoFrameAnalyzer() { }

    public static Result analyze(Context context, Uri videoUri,
                                 ScrfdFaceDetector detector) throws Exception {
        return analyze(context, videoUri, detector, 0L);
    }

    public static Result analyze(Context context, Uri videoUri,
                                 ScrfdFaceDetector detector, long startMs) throws Exception {
        if (context == null || videoUri == null || detector == null) {
            throw new IllegalArgumentException("A video, context, and SCRFD detector are required.");
        }
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        Bitmap firstFrame = null;
        List<ScrfdOutputDecoder.Detection> firstFaces = new ArrayList<>();
        int framesAnalyzed = 0;
        int framesWithFaces = 0;
        int trackMatches = 0;
        float previousCenterX = Float.NaN;
        float previousCenterY = Float.NaN;
        long durationMs = 0;
        try {
            retriever.setDataSource(context, videoUri);
            String duration = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            if (duration != null) durationMs = Long.parseLong(duration);
            if (durationMs <= 0) throw new IllegalArgumentException("Could not read MP4 duration.");
            long sampleStartUs = Math.max(0L, Math.min(startMs * 1000L, durationMs * 1000L - 1L));
            long sampleEndUs = Math.min(sampleStartUs + TEST_DURATION_US, durationMs * 1000L);

            for (long timeUs = sampleStartUs; timeUs < sampleEndUs; timeUs += FRAME_INTERVAL_US) {
                Bitmap decoded = retriever.getFrameAtTime(
                        timeUs, MediaMetadataRetriever.OPTION_CLOSEST);
                if (decoded == null) continue;
                Bitmap frame = scaleToMaxEdge(decoded, MAX_EDGE);
                if (frame != decoded && !decoded.isRecycled()) decoded.recycle();

                List<ScrfdOutputDecoder.Detection> faces;
                try {
                    faces = detector.detect(frame, 0.5f);
                } catch (Exception error) {
                    if (frame != firstFrame && !frame.isRecycled()) frame.recycle();
                    throw error;
                }

                if (framesAnalyzed == 0) {
                    firstFrame = frame;
                    firstFaces = new ArrayList<>(faces);
                    if (!faces.isEmpty()) {
                        ScrfdOutputDecoder.Detection initial = highestConfidence(faces);
                        previousCenterX = centerX(initial);
                        previousCenterY = centerY(initial);
                        framesWithFaces++;
                    }
                } else {
                    if (!faces.isEmpty()) {
                        framesWithFaces++;
                        ScrfdOutputDecoder.Detection match =
                                nearestFace(faces, previousCenterX, previousCenterY);
                        if (match != null) {
                            float dx = centerX(match) - previousCenterX;
                            float dy = centerY(match) - previousCenterY;
                            float diagonal = (float) Math.hypot(frame.getWidth(), frame.getHeight());
                            if (Float.isNaN(previousCenterX)
                                    || Math.hypot(dx, dy) <= diagonal * 0.20f) {
                                trackMatches++;
                                previousCenterX = centerX(match);
                                previousCenterY = centerY(match);
                            }
                        }
                    }
                    if (!frame.isRecycled()) frame.recycle();
                }
                framesAnalyzed++;
            }
            if (firstFrame == null) {
                throw new IllegalArgumentException("No video frames could be decoded.");
            }
            return new Result(firstFrame, firstFaces, framesAnalyzed,
                    framesWithFaces, trackMatches, durationMs);
        } catch (Exception error) {
            if (firstFrame != null && !firstFrame.isRecycled()) firstFrame.recycle();
            throw error;
        } finally {
            try { retriever.release(); } catch (Exception ignored) { }
        }
    }

    private static Bitmap scaleToMaxEdge(Bitmap source, int maxEdge) {
        int width = source.getWidth();
        int height = source.getHeight();
        int edge = Math.max(width, height);
        float scale = edge > maxEdge ? maxEdge / (float) edge : 1f;
        int outWidth = Math.max(2, Math.round(width * scale));
        int outHeight = Math.max(2, Math.round(height * scale));
        // H.264 YUV420 encoders require even frame dimensions. Apply this
        // before detection so selected face coordinates match the stored frame.
        if ((outWidth & 1) != 0) outWidth--;
        if ((outHeight & 1) != 0) outHeight--;
        if (outWidth == width && outHeight == height) return source;
        return Bitmap.createScaledBitmap(source, outWidth, outHeight, true);
    }

    private static ScrfdOutputDecoder.Detection highestConfidence(
            List<ScrfdOutputDecoder.Detection> faces) {
        ScrfdOutputDecoder.Detection best = faces.get(0);
        for (ScrfdOutputDecoder.Detection face : faces) {
            if (face.score > best.score) best = face;
        }
        return best;
    }

    private static ScrfdOutputDecoder.Detection nearestFace(
            List<ScrfdOutputDecoder.Detection> faces, float x, float y) {
        if (Float.isNaN(x) || Float.isNaN(y)) return highestConfidence(faces);
        ScrfdOutputDecoder.Detection best = null;
        double bestDistance = Double.MAX_VALUE;
        for (ScrfdOutputDecoder.Detection face : faces) {
            double distance = Math.hypot(centerX(face) - x, centerY(face) - y);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = face;
            }
        }
        return best;
    }

    private static float centerX(ScrfdOutputDecoder.Detection face) {
        return (face.box[0] + face.box[2]) * 0.5f;
    }

    private static float centerY(ScrfdOutputDecoder.Detection face) {
        return (face.box[1] + face.box[3]) * 0.5f;
    }
}
