package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;


import java.io.File;
import java.util.List;

/**
 * Stateful per-frame video swapper. It reuses the approved still-image
 * FaceFusion compositor and settings; MediaPipe 478 is preferred for every
 * frame when the installed face_landmarker.task model is available.
 */
public final class VideoFrameSwapProcessor implements AutoCloseable {
    private final ScrfdFaceDetector detector;
    private final ArcFaceOnnxRunner arcFace;
    private final InSwapperOnnxRunner swapper;
    private final TwoDfan4OnnxRunner landmarker;
    private final MediaPipeFaceMeshLandmarker meshLandmarker;
    private final MediaPipeHandOcclusionDetector handOcclusionDetector;
    private final MediaPipeObjectSegmenter objectSegmenter;
    private final TemporalOcclusionMaskTracker objectMaskTracker = new TemporalOcclusionMaskTracker();
    private final TemporalFaceMeshTracker mouthMeshTracker = new TemporalFaceMeshTracker();
    private final TemporalOcclusionMaskTracker handMaskTracker = new TemporalOcclusionMaskTracker();
    private final float[] emap;
    private final float weight;
    private final int featherPixels;
    private float[] cachedSourceLandmarks68;
    private float[] cachedSourceMesh478;
    private float[] cachedSourceEmbedding;
    private Bitmap cachedSourceImage;
    private ScrfdOutputDecoder.Detection cachedSourceFace;
    // Reused only inside synchronized process(); returned crops own separate arrays.
    private int[] framePixelScratch;
    private int[] composedPixelScratch;
    private int[] mouthOriginalPixelScratch;
    private int[] mouthSwappedPixelScratch;
    private final double[] mouthMaskXScratch = new double[20];
    private final double[] mouthMaskYScratch = new double[20];
    // Reused 128x128 RGB crop outputs for video color matching and detail enhancement.
    private float[] colorMatchScratch;
    private float[] sharpenScratch;
    private int[] target112Scratch;
    private int[] target128Scratch;
    private int[] targetAlignedScratch;
    private float anchorX, anchorY, anchorWidth, anchorHeight;
    private static final float TRACK_SMOOTHING = 0.28f;
    private boolean closed;

    /** Backward-compatible five-point fallback constructor. */
    public VideoFrameSwapProcessor(File detectorModel, File arcFaceModel,
            File swapperModel, File swapperModelForEmap, Bitmap firstFrame,
            ScrfdOutputDecoder.Detection selectedFirstFrameFace,
            float faceSwapperWeight, int featherPixels) throws Exception {
        this(null, null, detectorModel, arcFaceModel, swapperModel,
                swapperModelForEmap, null, firstFrame, selectedFirstFrameFace,
                faceSwapperWeight, featherPixels);
    }

    /** Backward-compatible optional 68-point fallback constructor. */
    public VideoFrameSwapProcessor(File detectorModel, File arcFaceModel,
            File swapperModel, File swapperModelForEmap, File landmarkModel,
            Bitmap firstFrame, ScrfdOutputDecoder.Detection selectedFirstFrameFace,
            float faceSwapperWeight, int featherPixels) throws Exception {
        this(null, null, detectorModel, arcFaceModel, swapperModel,
                swapperModelForEmap, landmarkModel, firstFrame,
                selectedFirstFrameFace, faceSwapperWeight, featherPixels);
    }

    /** Preferred constructor: same 478-point mesh path and compositor as still-image mode. */
    public VideoFrameSwapProcessor(Context context, File meshModel,
            File detectorModel, File arcFaceModel, File swapperModel,
            File swapperModelForEmap, File landmarkModel, Bitmap firstFrame,
            ScrfdOutputDecoder.Detection selectedFirstFrameFace,
            float faceSwapperWeight, int featherPixels) throws Exception {
        if (detectorModel == null || arcFaceModel == null || swapperModel == null
                || swapperModelForEmap == null || firstFrame == null
                || selectedFirstFrameFace == null) {
            throw new IllegalArgumentException("Models, first frame, and selected target face are required.");
        }
        detector = new ScrfdFaceDetector(detectorModel.getAbsolutePath(), 640, 640);
        ArcFaceOnnxRunner arc = null;
        InSwapperOnnxRunner ins = null;
        TwoDfan4OnnxRunner fan = null;
        MediaPipeFaceMeshLandmarker mesh = null;
        MediaPipeHandOcclusionDetector hands = null;
        MediaPipeObjectSegmenter objects = null;
        try {
            arc = new ArcFaceOnnxRunner(arcFaceModel.getAbsolutePath());
            ins = new InSwapperOnnxRunner(swapperModel.getAbsolutePath());
            emap = OnnxLastFloatInitializerReader.extractInSwapperEmap(swapperModelForEmap);
            if (context != null && meshModel != null && meshModel.isFile()) {
                mesh = new MediaPipeFaceMeshLandmarker(context, meshModel);
            } else if (landmarkModel != null && landmarkModel.isFile()) {
                fan = new TwoDfan4OnnxRunner(landmarkModel.getAbsolutePath());
            }
            if (context != null) {
                File handModel = ModelAssetStore.getInstalledFile(
                        context, ModelAssetStore.Asset.HAND_LANDMARKER);
                if (handModel != null && handModel.isFile()) {
                    try {
                        hands = new MediaPipeHandOcclusionDetector(context, handModel);
                    } catch (Exception optionalHandModelError) {
                        // Keep video swapping available if the optional hand model cannot initialize.
                    }
                }
                File objectModel = ModelAssetStore.getInstalledFile(
                        context, ModelAssetStore.Asset.OBJECT_SEGMENTER);
                if (objectModel != null && objectModel.isFile()) {
                    try {
                        objects = MediaPipeObjectSegmenter.create(context, objectModel);
                    } catch (Exception optionalObjectModelError) {
                        // Keep video swapping available if the optional segmenter cannot initialize.
                    }
                }
            }
            arcFace = arc;
            swapper = ins;
            landmarker = fan;
            meshLandmarker = mesh;
            handOcclusionDetector = hands;
            objectSegmenter = objects;
        } catch (Exception error) {
            if (arc != null) try { arc.close(); } catch (Exception ignored) { }
            if (ins != null) try { ins.close(); } catch (Exception ignored) { }
            if (fan != null) try { fan.close(); } catch (Exception ignored) { }
            if (mesh != null) try { mesh.close(); } catch (Exception ignored) { }
            if (hands != null) try { hands.close(); } catch (Exception ignored) { }
            if (objects != null) try { objects.close(); } catch (Exception ignored) { }
            try { detector.close(); } catch (Exception ignored) { }
            throw error;
        }
        weight = faceSwapperWeight;
        this.featherPixels = featherPixels;
        int initialPixelCount = Math.multiplyExact(firstFrame.getWidth(), firstFrame.getHeight());
        framePixelScratch = new int[initialPixelCount];
        composedPixelScratch = new int[initialPixelCount];
        mouthOriginalPixelScratch = new int[initialPixelCount];
        mouthSwappedPixelScratch = new int[initialPixelCount];
        int cropFloatCount = 3 * 128 * 128;
        colorMatchScratch = new float[cropFloatCount];
        sharpenScratch = new float[cropFloatCount];
        target112Scratch = new int[112 * 112];
        target128Scratch = new int[128 * 128];
        targetAlignedScratch = new int[128 * 128];
        anchorX = centerX(selectedFirstFrameFace) / firstFrame.getWidth();
        anchorY = centerY(selectedFirstFrameFace) / firstFrame.getHeight();
        anchorWidth = (selectedFirstFrameFace.box[2] - selectedFirstFrameFace.box[0])
                / firstFrame.getWidth();
        anchorHeight = (selectedFirstFrameFace.box[3] - selectedFirstFrameFace.box[1])
                / firstFrame.getHeight();
    }

    public synchronized Bitmap process(Bitmap frame, Bitmap sourceImage,
            ScrfdOutputDecoder.Detection sourceFace) throws Exception {
        if (closed) throw new IllegalStateException("Video frame processor is closed.");
        if (frame == null || sourceImage == null || sourceFace == null) {
            throw new IllegalArgumentException("Frame and selected source face are required.");
        }
        int requiredPixels = Math.multiplyExact(frame.getWidth(), frame.getHeight());
        if (framePixelScratch == null || framePixelScratch.length != requiredPixels) {
            framePixelScratch = new int[requiredPixels];
        }
        if (composedPixelScratch == null || composedPixelScratch.length != requiredPixels) {
            composedPixelScratch = new int[requiredPixels];
        }
        if (mouthOriginalPixelScratch == null || mouthOriginalPixelScratch.length != requiredPixels) {
            mouthOriginalPixelScratch = new int[requiredPixels];
            mouthSwappedPixelScratch = new int[requiredPixels];
        }
        List<ScrfdOutputDecoder.Detection> faces = detector.detect(frame, 0.5f);
        ScrfdOutputDecoder.Detection targetFace = chooseTrackedFace(faces, frame);
        if (targetFace == null) {
            mouthMeshTracker.reset();
            handMaskTracker.reset();
            objectMaskTracker.reset();
            return null;
        }

        Bitmap result;
        float[] mouthMeshForFrame = null;
        if (meshLandmarker != null) {
            if (cachedSourceMesh478 == null || cachedSourceImage != sourceImage
                    || cachedSourceFace != sourceFace) {
                cachedSourceEmbedding = null;
                MediaPipeFaceMeshLandmarker.Result sourceMesh =
                        meshLandmarker.detect(sourceImage, sourceFace);
                cachedSourceMesh478 = sourceMesh.landmarkCount == 478
                        ? sourceMesh.pointsXY : null;
                cachedSourceImage = sourceImage;
                cachedSourceFace = sourceFace;
            }
            if (cachedSourceMesh478 == null) {
                throw new IllegalStateException("MediaPipe did not return 478 source landmarks.");
            }
            if (cachedSourceEmbedding == null || cachedSourceImage != sourceImage
                    || cachedSourceFace != sourceFace) {
                float[] sourceFive = MediaPipeFaceMeshLandmarker.toFivePoints(cachedSourceMesh478);
                int[] source112 = FaceFusionBitmapWarper.warpToArgbPixels(sourceImage, sourceFive,
                        FaceLandmarkAlignment.Template.ARCFACE_112_V2);
                cachedSourceEmbedding = arcFace.run(
                        ArcFaceEmbeddingPreprocessor.prepareNchwRgb(source112));
            }
            MediaPipeFaceMeshLandmarker.Result targetMesh =
                    meshLandmarker.detect(frame, targetFace);
            if (targetMesh.landmarkCount != 478) {
                throw new IllegalStateException("MediaPipe did not return 478 target landmarks.");
            }
            // Keep the raw mesh for INSwapper alignment, but stabilize the
            // preservation contour to reduce mouth-mask shimmer across frames.
            mouthMeshForFrame = mouthMeshTracker.update(targetMesh.pointsXY,
                    frame.getWidth(), frame.getHeight());
            result = FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndCompositeWithMeshForVideo(
                    sourceImage, sourceFace, cachedSourceMesh478, cachedSourceEmbedding,
                    frame, targetFace, targetMesh.pointsXY, arcFace, swapper, emap,
                    weight, featherPixels, framePixelScratch, composedPixelScratch,
                    colorMatchScratch, sharpenScratch, target112Scratch,
                    target128Scratch, targetAlignedScratch);
        } else if (landmarker != null) {
            if (cachedSourceLandmarks68 == null || cachedSourceImage != sourceImage
                    || cachedSourceFace != sourceFace) {
                TwoDfan4Landmarker.Result sourceResult =
                        TwoDfan4Landmarker.detect(sourceImage, sourceFace, landmarker);
                cachedSourceLandmarks68 = sourceResult.confidence >= 0.35f
                        ? sourceResult.pointsXY : null;
                cachedSourceImage = sourceImage;
                cachedSourceFace = sourceFace;
            }
            if (cachedSourceLandmarks68 != null) {
                TwoDfan4Landmarker.Result targetResult =
                        TwoDfan4Landmarker.detect(frame, targetFace, landmarker);
                if (targetResult.confidence >= 0.35f) {
                    result = FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndComposite(
                            sourceImage, sourceFace, cachedSourceLandmarks68, frame,
                            targetFace, targetResult.pointsXY, arcFace, swapper,
                            emap, weight, featherPixels);
                } else {
                    result = FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndComposite(
                            sourceImage, sourceFace, frame, targetFace,
                            arcFace, swapper, emap, weight, featherPixels);
                }
            } else {
                result = FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndComposite(
                        sourceImage, sourceFace, frame, targetFace,
                        arcFace, swapper, emap, weight, featherPixels);
            }
        } else {
            result = FaceFusionInSwapperPipeline.swapSelectedTargetFaceAndComposite(
                    sourceImage, sourceFace, frame, targetFace,
                    arcFace, swapper, emap, weight, featherPixels);
        }
        // Preserve the target's real inner-mouth pixels on every video frame.
        // This keeps visible teeth, gums, tongue, and small objects crossing the
        // lip opening from being replaced by the source identity. The optional
        // lower extension is conservative and is not semantic tongue tracking.
        if (mouthMeshForFrame != null) {
            frame.getPixels(mouthOriginalPixelScratch, 0, frame.getWidth(),
                    0, 0, frame.getWidth(), frame.getHeight());
            result.getPixels(mouthSwappedPixelScratch, 0, frame.getWidth(),
                    0, 0, frame.getWidth(), frame.getHeight());
            MouthPreservationMask.apply(mouthSwappedPixelScratch, mouthOriginalPixelScratch,
                    frame.getWidth(), frame.getHeight(), mouthMeshForFrame, true,
                    mouthMaskXScratch, mouthMaskYScratch);
            // The compositor returns a mutable frame-sized bitmap. Write the
            // preserved pixels back into it instead of allocating another full
            // frame bitmap on every video frame.
            if (result == frame || result.isRecycled() || !result.isMutable()) {
                Bitmap mouthPreserved = Bitmap.createBitmap(frame.getWidth(),
                        frame.getHeight(), Bitmap.Config.ARGB_8888);
                mouthPreserved.setPixels(mouthSwappedPixelScratch, 0, frame.getWidth(),
                        0, 0, frame.getWidth(), frame.getHeight());
                if (result != frame && !result.isRecycled()) result.recycle();
                result = mouthPreserved;
            } else {
                result.setPixels(mouthSwappedPixelScratch, 0, frame.getWidth(),
                        0, 0, frame.getWidth(), frame.getHeight());
            }
        }
        float[] handMask = null;
        float[] objectMask = null;
        if (handOcclusionDetector != null) {
            handMask = handOcclusionDetector.detectMask(frame);
            handMask = handMaskTracker.update(handMask, frame.getWidth(), frame.getHeight());
        } else {
            handMaskTracker.reset();
        }
        if (objectSegmenter != null) {
            objectMask = objectSegmenter.detectMask(frame, targetFace.box);
            objectMask = objectMaskTracker.update(objectMask, frame.getWidth(), frame.getHeight());
        } else {
            objectMaskTracker.reset();
        }
        if (handMask != null || objectMask != null) {
            float[] combinedMask = FaceOcclusionCompositor.combineMasks(
                    handMask, objectMask, null,
                    Math.multiplyExact(frame.getWidth(), frame.getHeight()));
            Bitmap occlusionPreserved = FaceOcclusionCompositor.composite(frame, result, combinedMask);
            if (result != frame && !result.isRecycled()) result.recycle();
            result = occlusionPreserved;
        }
        updateTrackAnchor(targetFace, frame);
        return result;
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
            if (distance < bestDistance) { bestDistance = distance; best = face; }
        }
        return bestDistance <= 0.22 ? best : null;
    }

    private void updateTrackAnchor(ScrfdOutputDecoder.Detection face, Bitmap frame) {
        anchorX = smooth(anchorX, centerX(face) / frame.getWidth());
        anchorY = smooth(anchorY, centerY(face) / frame.getHeight());
        anchorWidth = smooth(anchorWidth, (face.box[2] - face.box[0]) / frame.getWidth());
        anchorHeight = smooth(anchorHeight, (face.box[3] - face.box[1]) / frame.getHeight());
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
        if (landmarker != null) try { landmarker.close(); }
            catch (Exception error) { if (failure == null) failure = error; }
        if (meshLandmarker != null) try { meshLandmarker.close(); }
            catch (Exception error) { if (failure == null) failure = error; }
        if (handOcclusionDetector != null) try { handOcclusionDetector.close(); }
            catch (Exception error) { if (failure == null) failure = error; }
        if (objectSegmenter != null) try { objectSegmenter.close(); }
            catch (Exception error) { if (failure == null) failure = error; }
        if (failure != null) throw failure;
    }
}