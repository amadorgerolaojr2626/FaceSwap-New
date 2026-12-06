package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

import java.io.File;
import java.util.List;

/**
 * Per-frame FaceFusion swap stage for a selected, consenting video subject.
 * Uses 2DFAN4's 68 landmarks for full-face alignment and contour compositing
 * whenever the optional 2DFAN4 model is installed. INSwapper still receives
 * its required canonical five-point 128px crop.
 */
public final class VideoFrameSwapProcessor implements AutoCloseable {
    private final ScrfdFaceDetector detector;
    private final ArcFaceOnnxRunner arcFace;
    private final InSwapperOnnxRunner swapper;
    private final TwoDfan4OnnxRunner landmarker;
    private final float[] emap;
    private final float weight;
    private final int featherPixels;
    private float anchorX;
    private float anchorY;
    private float anchorWidth;
    private float anchorHeight;
    private float[] cachedSourceLandmarks68;
    private Bitmap cachedSourceBitmap;
    private ScrfdOutputDecoder.Detection cachedSourceFace;
    private static final float TRACK_SMOOTHING = 0.28f;
    private boolean closed;

    /** Backward-compatible five-point constructor. */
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

    /** Uses 68-point full-face processing when a valid 2DFAN4 model is supplied. */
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
        TwoDfan4OnnxRunner points = null;
        try {
            arc = new ArcFaceOnnxRunner(arcFaceModel.getAbsolutePath());
            ins = new InSwapperOnnxRunner(swapperModel.getAbsolutePath());
            emap = OnnxLastFloatInitializerReader.extractInSwapperEmap(swapperModelForEmap);
            if (landmarkModel != null && landmarkModel.isFile()) {
                points = new TwoDfan4OnnxRunner(landmarkModel.getAbsolutePath());
            }
            arcFace = arc;
            swapper = ins;
            landmarker = points;
        } catch (Exception error) {
            if (arc != null) try { arc.close(); } catch (Exception ignored) { }
            if (ins != null) try { ins.close(); } catch (Exception ignored) { }
            if (points != null) try { points.close(); } catch (Exception ignored) { }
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

        Bitmap result;
        if (landmarker != null) {
            if (cachedSourceBitmap != sourceImage || cachedSourceFace != sourceFace
                    || cachedSourceLandmarks68 == null) {
                TwoDfan4Landmarker.Result sourcePoints =
                        TwoDfan4Landmarker.detect(sourceImage, sourceFace, landmarker);
                requireReliableLandmarks(sourcePoints, "source");
                cachedSourceLandmarks68 = sourcePoints.pointsXY;
                cachedSourceBitmap = sourceImage;
                cachedSourceFace = sourceFace;
            }
            TwoDfan4Landmarker.Result targetPoints =
                    TwoDfan4Landmarker.detect(frame, targetFace, landmarker);
            requireReliableLandmarks(targetPoints, "target video frame");
            result = FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndComposite(
                    sourceImage, sourceFace, cachedSourceLandmarks68,
                    frame, targetFace, targetPoints.pointsXY,
                    arcFace, swapper, emap, weight, featherPixels);
        } else {
            result = FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndComposite(
                    sourceImage, sourceFace, frame, targetFace,
                    arcFace, swapper, emap, weight, featherPixels);
        }

        updateTrackAnchor(targetFace, frame);
        return result;
    }

    private static void requireReliableLandmarks(TwoDfan4Landmarker.Result result,
                                                  String faceDescription) {
        if (result == null || result.pointsXY == null || result.confidence < 0.35f) {
            throw new IllegalStateException("2DFAN4 68-point landmarks are not reliable for the "
                    + faceDescription + ". Improve face visibility or angle before processing.");
        }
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
