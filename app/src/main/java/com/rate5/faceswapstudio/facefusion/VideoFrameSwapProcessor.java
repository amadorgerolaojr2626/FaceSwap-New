package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

import java.io.File;
import java.util.Arrays;
import java.util.List;

/**
 * Per-frame FaceFusion swap stage for a selected, consenting video subject.
 * Reuses source-only inference results between frames while retaining fresh
 * target detection, target landmarks, and target identity balancing per frame.
 */
public final class VideoFrameSwapProcessor implements AutoCloseable {
    private final ScrfdFaceDetector detector;
    private final ArcFaceOnnxRunner arcFace;
    private final InSwapperOnnxRunner swapper;
    private final TwoDfan4OnnxRunner landmarker;
    private final float[] emap;
    private final float weight;
    private final int featherPixels;
    private float[] cachedSourceLandmarks68;
    private float[] cachedSourceEmbedding;
    private float[] cachedSourceFivePoints;
    private Bitmap cachedSourceImage;
    private ScrfdOutputDecoder.Detection cachedSourceFace;
    private boolean sourceLandmarksAttempted;
    private float anchorX;
    private float anchorY;
    private float anchorWidth;
    private float anchorHeight;
    private static final float TRACK_SMOOTHING = 0.28f;
    private boolean closed;

    /** Backward-compatible constructor: uses SCRFD's five landmarks. */
    public VideoFrameSwapProcessor(File detectorModel, File arcFaceModel,
                                   File swapperModel, File swapperModelForEmap,
                                   Bitmap firstFrame,
                                   ScrfdOutputDecoder.Detection selectedFirstFrameFace,
                                   float faceSwapperWeight, int featherPixels)
            throws Exception {
        this(detectorModel, arcFaceModel, swapperModel, swapperModelForEmap,
                null, firstFrame, selectedFirstFrameFace,
                faceSwapperWeight, featherPixels);
    }

    /** Uses 68-point landmarks whenever a valid optional 2DFAN4 file is supplied. */
    public VideoFrameSwapProcessor(File detectorModel, File arcFaceModel,
                                   File swapperModel, File swapperModelForEmap,
                                   File landmarkModel, Bitmap firstFrame,
                                   ScrfdOutputDecoder.Detection selectedFirstFrameFace,
                                   float faceSwapperWeight, int featherPixels)
            throws Exception {
        if (detectorModel == null || arcFaceModel == null || swapperModel == null
                || swapperModelForEmap == null || firstFrame == null
                || selectedFirstFrameFace == null) {
            throw new IllegalArgumentException("Models, first frame, and selected target face are required.");
        }
        detector = new ScrfdFaceDetector(detectorModel.getAbsolutePath(), 640, 640);
        ArcFaceOnnxRunner arc = null;
        InSwapperOnnxRunner ins = null;
        TwoDfan4OnnxRunner fan = null;
        try {
            arc = new ArcFaceOnnxRunner(arcFaceModel.getAbsolutePath());
            ins = new InSwapperOnnxRunner(swapperModel.getAbsolutePath());
            emap = OnnxLastFloatInitializerReader.extractInSwapperEmap(swapperModelForEmap);
            if (landmarkModel != null && landmarkModel.isFile()) {
                fan = new TwoDfan4OnnxRunner(landmarkModel.getAbsolutePath());
            }
            arcFace = arc;
            swapper = ins;
            landmarker = fan;
        } catch (Exception error) {
            if (arc != null) try { arc.close(); } catch (Exception ignored) { }
            if (ins != null) try { ins.close(); } catch (Exception ignored) { }
            if (fan != null) try { fan.close(); } catch (Exception ignored) { }
            try { detector.close(); } catch (Exception ignored) { }
            throw error;
        }
        weight = faceSwapperWeight;
        this.featherPixels = featherPixels;
        anchorX = centerX(selectedFirstFrameFace) / firstFrame.getWidth();
        anchorY = centerY(selectedFirstFrameFace) / firstFrame.getHeight();
        anchorWidth = (selectedFirstFrameFace.box[2] - selectedFirstFrameFace.box[0])
                / firstFrame.getWidth();
        anchorHeight = (selectedFirstFrameFace.box[3] - selectedFirstFrameFace.box[1])
                / firstFrame.getHeight();
    }

    /** Returns a new swapped frame, or null when no suitable target face is found. */
    public synchronized Bitmap process(Bitmap frame, Bitmap sourceImage,
                                       ScrfdOutputDecoder.Detection sourceFace)
            throws Exception {
        if (closed) throw new IllegalStateException("Video frame processor is closed.");
        if (frame == null || sourceImage == null || sourceFace == null) {
            throw new IllegalArgumentException("Frame and selected source face are required.");
        }

        List<ScrfdOutputDecoder.Detection> faces = detector.detect(frame, 0.5f);
        ScrfdOutputDecoder.Detection targetFace = chooseTrackedFace(faces, frame);
        if (targetFace == null) return null;

        resetSourceCacheIfNeeded(sourceImage, sourceFace);
        Bitmap result;
        if (landmarker != null) {
            // Source landmarks do not change during a video export. Attempt this
            // expensive inference once, including when its confidence is low.
            if (!sourceLandmarksAttempted) {
                TwoDfan4Landmarker.Result sourceResult =
                        TwoDfan4Landmarker.detect(sourceImage, sourceFace, landmarker);
                cachedSourceLandmarks68 = sourceResult.confidence >= 0.35f
                        ? sourceResult.pointsXY : null;
                sourceLandmarksAttempted = true;
            }

            if (cachedSourceLandmarks68 != null) {
                float[] sourceFive = TwoDfan4Landmarker.toFivePoints(cachedSourceLandmarks68);
                float[] sourceEmbedding = getCachedSourceEmbedding(sourceImage, sourceFive);
                TwoDfan4Landmarker.Result targetResult =
                        TwoDfan4Landmarker.detect(frame, targetFace, landmarker);
                if (targetResult.confidence >= 0.35f) {
                    result = FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndComposite(
                            sourceImage, sourceFace, cachedSourceLandmarks68, sourceEmbedding,
                            frame, targetFace, targetResult.pointsXY,
                            arcFace, swapper, emap, weight, featherPixels);
                } else {
                    result = swapWithFivePointFallback(
                            sourceImage, sourceFace, sourceFace.landmarks,
                            sourceEmbedding, frame, targetFace);
                }
            } else {
                float[] sourceEmbedding = getCachedSourceEmbedding(sourceImage, sourceFace.landmarks);
                result = swapWithFivePointFallback(
                        sourceImage, sourceFace, sourceFace.landmarks,
                        sourceEmbedding, frame, targetFace);
            }
        } else {
            float[] sourceEmbedding = getCachedSourceEmbedding(sourceImage, sourceFace.landmarks);
            result = swapWithFivePointFallback(
                    sourceImage, sourceFace, sourceFace.landmarks,
                    sourceEmbedding, frame, targetFace);
        }

        updateTrackAnchor(targetFace, frame);
        return result;
    }

    private Bitmap swapWithFivePointFallback(
            Bitmap sourceImage, ScrfdOutputDecoder.Detection sourceFace, float[] sourceFive,
            float[] sourceEmbedding, Bitmap frame, ScrfdOutputDecoder.Detection targetFace)
            throws Exception {
        return FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndComposite(
                sourceImage, sourceFace, sourceEmbedding, frame, targetFace,
                arcFace, swapper, emap, weight, featherPixels);
    }

    private void resetSourceCacheIfNeeded(
            Bitmap sourceImage, ScrfdOutputDecoder.Detection sourceFace) {
        if (cachedSourceImage == sourceImage && cachedSourceFace == sourceFace) return;
        cachedSourceImage = sourceImage;
        cachedSourceFace = sourceFace;
        cachedSourceLandmarks68 = null;
        cachedSourceEmbedding = null;
        cachedSourceFivePoints = null;
        sourceLandmarksAttempted = false;
    }

    private float[] getCachedSourceEmbedding(Bitmap sourceImage, float[] sourceFivePoints)
            throws Exception {
        if (cachedSourceEmbedding == null
                || cachedSourceImage != sourceImage
                || !Arrays.equals(cachedSourceFivePoints, sourceFivePoints)) {
            int[] aligned = FaceFusionBitmapWarper.warpToArgbPixels(
                    sourceImage, sourceFivePoints, FaceLandmarkAlignment.Template.ARCFACE_112_V2);
            cachedSourceEmbedding = arcFace.run(
                    ArcFaceEmbeddingPreprocessor.prepareNchwRgb(aligned));
            cachedSourceFivePoints = sourceFivePoints.clone();
        }
        return cachedSourceEmbedding;
    }

    private ScrfdOutputDecoder.Detection chooseTrackedFace(
            List<ScrfdOutputDecoder.Detection> faces, Bitmap frame) {
        ScrfdOutputDecoder.Detection best = null;
        double bestDistance = Double.MAX_VALUE;
        for (ScrfdOutputDecoder.Detection face : faces) {
            double x = centerX(face) / frame.getWidth();
            double y = centerY(face) / frame.getHeight();
            double w = (face.box[2] - face.box[0]) / frame.getWidth();
            double h = (face.box[3] - face.box[1]) / frame.getHeight();
            double position = Math.hypot(x - anchorX, y - anchorY);
            double scale = Math.abs(Math.log(Math.max(0.01, w) / Math.max(0.01, anchorWidth)))
                    + Math.abs(Math.log(Math.max(0.01, h) / Math.max(0.01, anchorHeight)));
            double distance = position + 0.12 * scale;
            if (distance < bestDistance) {
                bestDistance = distance;
                best = face;
            }
        }
        return bestDistance <= 0.22 ? best : null;
    }

    private void updateTrackAnchor(ScrfdOutputDecoder.Detection face, Bitmap frame) {
        float nextX = centerX(face) / frame.getWidth();
        float nextY = centerY(face) / frame.getHeight();
        float nextWidth = (face.box[2] - face.box[0]) / frame.getWidth();
        float nextHeight = (face.box[3] - face.box[1]) / frame.getHeight();
        anchorX = smooth(anchorX, nextX);
        anchorY = smooth(anchorY, nextY);
        anchorWidth = smooth(anchorWidth, nextWidth);
        anchorHeight = smooth(anchorHeight, nextHeight);
    }

    private static float smooth(float previous, float next) {
        return previous + TRACK_SMOOTHING * (next - previous);
    }

    private static float centerX(ScrfdOutputDecoder.Detection face) {
        return (face.box[0] + face.box[2]) * 0.5f;
    }

    private static float centerY(ScrfdOutputDecoder.Detection face) {
        return (face.box[1] + face.box[3]) * 0.5f;
    }

    @Override public synchronized void close() throws Exception {
        if (closed) return;
        closed = true;
        Exception failure = null;
        try { detector.close(); } catch (Exception error) { failure = error; }
        try { arcFace.close(); } catch (Exception error) { if (failure == null) failure = error; }
        try { swapper.close(); } catch (Exception error) { if (failure == null) failure = error; }
        if (landmarker != null) {
            try { landmarker.close(); } catch (Exception error) {
                if (failure == null) failure = error;
            }
        }
        if (failure != null) throw failure;
    }
}
