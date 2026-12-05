package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

/**
 * Runs the FaceFusion still-image INSwapper stages after face detection.
 *
 * Face selection is explicit: the caller passes the chosen source and target
 * SCRFD detections. The method returns only the generated 128x128 NCHW crop;
 * it does not paste the result into the target image.
 */
public final class FaceFusionInSwapperPipeline {
    private FaceFusionInSwapperPipeline() { }

    /**
     * Runs the still-image swap and composites the generated crop back onto
     * the target. The caller must have already selected a consenting subject.
     */
    public static Bitmap swapSelectedTargetFaceAndComposite(
            Bitmap sourceImage,
            ScrfdOutputDecoder.Detection sourceFace,
            Bitmap targetImage,
            ScrfdOutputDecoder.Detection targetFace,
            ArcFaceOnnxRunner arcFaceRunner,
            InSwapperOnnxRunner inSwapperRunner,
            float[] emap,
            float faceSwapperWeight,
            int featherPixels) throws Exception {
        float[] generated = swapSelectedTargetFace(sourceImage, sourceFace, targetImage,
                targetFace, arcFaceRunner, inSwapperRunner, emap, faceSwapperWeight);
        double[] targetToCrop = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
                targetFace.landmarks, FaceLandmarkAlignment.Template.ARCFACE_128);
        return FaceFusionPasteBack.compose(targetImage, generated, targetToCrop,
                128, featherPixels, targetFace.landmarks);
    }

    public static float[] swapSelectedTargetFace(
            Bitmap sourceImage,
            ScrfdOutputDecoder.Detection sourceFace,
            Bitmap targetImage,
            ScrfdOutputDecoder.Detection targetFace,
            ArcFaceOnnxRunner arcFaceRunner,
            InSwapperOnnxRunner inSwapperRunner,
            float[] emap,
            float faceSwapperWeight) throws Exception {
        if (sourceImage == null || targetImage == null
                || sourceFace == null || targetFace == null
                || arcFaceRunner == null || inSwapperRunner == null) {
            throw new IllegalArgumentException("Images, selected detections, and both model runners are required.");
        }

        // FaceFusion obtains embeddings from the five-point aligned 112x112 crops.
        int[] source112 = FaceFusionBitmapWarper.warpToArgbPixels(
                sourceImage, sourceFace.landmarks,
                FaceLandmarkAlignment.Template.ARCFACE_112_V2);
        int[] target112 = FaceFusionBitmapWarper.warpToArgbPixels(
                targetImage, targetFace.landmarks,
                FaceLandmarkAlignment.Template.ARCFACE_112_V2);
        float[] sourceArcFace = arcFaceRunner.run(
                ArcFaceEmbeddingPreprocessor.prepareNchwRgb(source112));
        float[] targetArcFace = arcFaceRunner.run(
                ArcFaceEmbeddingPreprocessor.prepareNchwRgb(target112));

        // Project source embedding with the exact model EMAP and apply FaceFusion balancing.
        float[] projectedSource = InSwapperEmbeddingPreprocessor.prepareSourceEmbedding(
                sourceArcFace, emap);
        float[] balancedSource = InSwapperEmbeddingPreprocessor.balanceSourceEmbedding(
                projectedSource, targetArcFace, faceSwapperWeight);

        // FaceFusion INSwapper target tensor uses the 128x128 template and RGB [0,1].
        int[] target128 = FaceFusionBitmapWarper.warpToArgbPixels(
                targetImage, targetFace.landmarks,
                FaceLandmarkAlignment.Template.ARCFACE_128);
        float[] targetCrop = InSwapperCropPreprocessor.prepareTargetNchwRgb(target128);
        return inSwapperRunner.run(balancedSource, targetCrop);
    }
}
