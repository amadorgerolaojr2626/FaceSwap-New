package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

/** FaceFusion still-image INSwapper stages and selected-face compositing. */
public final class FaceFusionInSwapperPipeline {
    private FaceFusionInSwapperPipeline() { }

    public static Bitmap swapSelectedTargetFaceAndComposite(
            Bitmap source, ScrfdOutputDecoder.Detection sf,
            Bitmap target, ScrfdOutputDecoder.Detection tf,
            ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap,
            float[] emap, float weight, int feather) throws Exception {
        float[] generated = swapSelectedTargetFace(
                source, sf.landmarks, target, tf.landmarks, arc, swap, emap, weight);
        double[] transform = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
                tf.landmarks, FaceLandmarkAlignment.Template.ARCFACE_128);
        return FaceFusionPasteBack.compose(target, generated, transform, 128, feather, tf.landmarks);
    }

    /** Video path: reuses the source embedding while recalculating target embedding per frame. */
    public static Bitmap swapSelectedTargetFaceAndComposite(
            Bitmap source, ScrfdOutputDecoder.Detection sf, float[] sourceEmbedding,
            Bitmap target, ScrfdOutputDecoder.Detection tf,
            ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap,
            float[] emap, float weight, int feather) throws Exception {
        float[] generated = swapSelectedTargetFace(
                source, sf.landmarks, sourceEmbedding, target, tf.landmarks,
                arc, swap, emap, weight);
        double[] transform = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
                tf.landmarks, FaceLandmarkAlignment.Template.ARCFACE_128);
        return FaceFusionPasteBack.compose(target, generated, transform, 128, feather, tf.landmarks);
    }

    public static Bitmap swapSelectedTargetFaceAndComposite(
            Bitmap source, ScrfdOutputDecoder.Detection sf, float[] s68,
            Bitmap target, ScrfdOutputDecoder.Detection tf, float[] t68,
            ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap,
            float[] emap, float weight, int feather) throws Exception {
        float[] s5 = TwoDfan4Landmarker.toFivePoints(s68);
        float[] t5 = TwoDfan4Landmarker.toFivePoints(t68);
        float[] generated = swapSelectedTargetFace(
                source, s5, target, t5, arc, swap, emap, weight);
        double[] transform = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
                t5, FaceLandmarkAlignment.Template.ARCFACE_128);
        return FaceFusionPasteBack.compose(target, generated, transform, 128, feather, tf.landmarks, t68);
    }

    /** Video path with 68-point alignment and a cached source identity embedding. */
    public static Bitmap swapSelectedTargetFaceAndComposite(
            Bitmap source, ScrfdOutputDecoder.Detection sf, float[] s68, float[] sourceEmbedding,
            Bitmap target, ScrfdOutputDecoder.Detection tf, float[] t68,
            ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap,
            float[] emap, float weight, int feather) throws Exception {
        float[] s5 = TwoDfan4Landmarker.toFivePoints(s68);
        float[] t5 = TwoDfan4Landmarker.toFivePoints(t68);
        float[] generated = swapSelectedTargetFace(
                source, s5, sourceEmbedding, target, t5, arc, swap, emap, weight);
        double[] transform = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
                t5, FaceLandmarkAlignment.Template.ARCFACE_128);
        return FaceFusionPasteBack.compose(target, generated, transform, 128, feather, tf.landmarks, t68);
    }

    public static float[] swapSelectedTargetFace(
            Bitmap source, ScrfdOutputDecoder.Detection sf,
            Bitmap target, ScrfdOutputDecoder.Detection tf,
            ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap,
            float[] emap, float weight) throws Exception {
        if (sf == null || tf == null) {
            throw new IllegalArgumentException("Selected source and target faces are required.");
        }
        return swapSelectedTargetFace(
                source, sf.landmarks, target, tf.landmarks, arc, swap, emap, weight);
    }

    private static float[] swapSelectedTargetFace(
            Bitmap source, float[] s5, Bitmap target, float[] t5,
            ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap,
            float[] emap, float weight) throws Exception {
        if (source == null || target == null || s5 == null || t5 == null || arc == null || swap == null) {
            throw new IllegalArgumentException("Images, landmarks, and both model runners are required.");
        }
        int[] s112 = FaceFusionBitmapWarper.warpToArgbPixels(
                source, s5, FaceLandmarkAlignment.Template.ARCFACE_112_V2);
        float[] sourceEmbedding = arc.run(ArcFaceEmbeddingPreprocessor.prepareNchwRgb(s112));
        return swapSelectedTargetFace(
                source, s5, sourceEmbedding, target, t5, arc, swap, emap, weight);
    }

    private static float[] swapSelectedTargetFace(
            Bitmap source, float[] s5, float[] sourceEmbedding,
            Bitmap target, float[] t5, ArcFaceOnnxRunner arc,
            InSwapperOnnxRunner swap, float[] emap, float weight) throws Exception {
        if (source == null || target == null || s5 == null || t5 == null
                || sourceEmbedding == null || arc == null || swap == null) {
            throw new IllegalArgumentException("Images, landmarks, source embedding, and both model runners are required.");
        }
        int[] t112 = FaceFusionBitmapWarper.warpToArgbPixels(
                target, t5, FaceLandmarkAlignment.Template.ARCFACE_112_V2);
        float[] targetEmbedding = arc.run(ArcFaceEmbeddingPreprocessor.prepareNchwRgb(t112));
        float[] projected = InSwapperEmbeddingPreprocessor.prepareSourceEmbedding(sourceEmbedding, emap);
        float[] balanced = InSwapperEmbeddingPreprocessor.balanceSourceEmbedding(
                projected, targetEmbedding, weight);
        int[] t128 = FaceFusionBitmapWarper.warpToArgbPixels(
                target, t5, FaceLandmarkAlignment.Template.ARCFACE_128);
        return swap.run(balanced, InSwapperCropPreprocessor.prepareTargetNchwRgb(t128));
    }
}
