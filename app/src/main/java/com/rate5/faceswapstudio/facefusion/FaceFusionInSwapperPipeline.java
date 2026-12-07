package com.rate5.faceswapstudio.facefusion;
import android.graphics.Bitmap;
/** FaceFusion still-image INSwapper stages and selected-face compositing. */
public final class FaceFusionInSwapperPipeline {
 private FaceFusionInSwapperPipeline(){}
 public static Bitmap swapSelectedTargetFaceAndComposite(Bitmap source,ScrfdOutputDecoder.Detection sf,Bitmap target,ScrfdOutputDecoder.Detection tf,ArcFaceOnnxRunner arc,InSwapperOnnxRunner swap,float[] emap,float weight,int feather)throws Exception{
  float[] generated=swapSelectedTargetFace(source,sf.landmarks,target,tf.landmarks,arc,swap,emap,weight);
  double[] transform=FaceLandmarkAlignment.estimateSimilarityTransformRansac(tf.landmarks,FaceLandmarkAlignment.Template.ARCFACE_128);
  int[] targetAligned = FaceFusionBitmapWarper.warpToArgbPixels(target,
          tf.landmarks, FaceLandmarkAlignment.Template.ARCFACE_128);
  return FaceFusionPasteBack.compose(target, generated, transform, 128,
          feather, tf.landmarks, null, targetAligned);
 }
 public static Bitmap swapSelectedTargetFaceAndComposite(Bitmap source,ScrfdOutputDecoder.Detection sf,float[] s68,Bitmap target,ScrfdOutputDecoder.Detection tf,float[] t68,ArcFaceOnnxRunner arc,InSwapperOnnxRunner swap,float[] emap,float weight,int feather)throws Exception{
  float[] s5=TwoDfan4Landmarker.toFivePoints(s68),t5=TwoDfan4Landmarker.toFivePoints(t68);
  float[] generated=swapSelectedTargetFace(source,s5,target,t5,arc,swap,emap,weight);
  double[] transform=FaceLandmarkAlignment.estimateSimilarityTransformRansac(t5,FaceLandmarkAlignment.Template.ARCFACE_128);
  int[] targetAligned = FaceFusionBitmapWarper.warpToArgbPixels(target, t5,
          FaceLandmarkAlignment.Template.ARCFACE_128);
  return FaceFusionPasteBack.compose(target, generated, transform, 128,
          feather, tf.landmarks, t68, targetAligned);
 }
 public static Bitmap swapSelectedTargetFaceAndCompositeWithMesh(Bitmap source,
        ScrfdOutputDecoder.Detection sf, float[] sourceMesh478,
        Bitmap target, ScrfdOutputDecoder.Detection tf,
        float[] targetMesh478, ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap,
        float[] emap, float weight, int feather) throws Exception {
  float[] sourceFive = MediaPipeFaceMeshLandmarker.toFivePoints(sourceMesh478);
  float[] targetFive = MediaPipeFaceMeshLandmarker.toFivePoints(targetMesh478);
  float[] generated = swapSelectedTargetFace(source, sourceFive, target,
          targetFive, arc, swap, emap, weight);
  double[] transform = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
          targetFive, FaceLandmarkAlignment.Template.ARCFACE_128);
  int[] targetAligned = FaceFusionBitmapWarper.warpToArgbPixels(target, targetFive,
          FaceLandmarkAlignment.Template.ARCFACE_128);
  return FaceFusionPasteBack.compose(target, generated, transform, 128,
          feather, targetFive, targetMesh478, targetAligned);
 }
 /** Video variant: keeps the still-image compositor unchanged while extending
  * target-mouth preservation slightly for protruding tongue frames. */
 public static Bitmap swapSelectedTargetFaceAndCompositeWithMeshForVideo(Bitmap source,
        ScrfdOutputDecoder.Detection sf, float[] sourceMesh478,
        float[] sourceEmbedding, Bitmap target, ScrfdOutputDecoder.Detection tf, float[] targetMesh478,
        ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap, float[] emap,
        float weight, int feather, int[] framePixelScratch,
        int[] composedPixelScratch, float[] colorMatchScratch,
        float[] sharpenScratch, int[] target112Scratch, int[] target128Scratch,
        int[] targetAlignedScratch) throws Exception {
  float[] sourceFive = MediaPipeFaceMeshLandmarker.toFivePoints(sourceMesh478);
  float[] targetFive = MediaPipeFaceMeshLandmarker.toFivePoints(targetMesh478);
  float[] generated = swapSelectedTargetFaceFromCachedSourceEmbedding(
          sourceEmbedding, target, targetFive, arc, swap, emap, weight,
          framePixelScratch, target112Scratch, target128Scratch);
  double[] transform = FaceLandmarkAlignment.estimateSimilarityTransformRansac(
          targetFive, FaceLandmarkAlignment.Template.ARCFACE_128);
  int[] targetAligned = FaceFusionBitmapWarper.warpToArgbPixels(target, targetFive,
          FaceLandmarkAlignment.Template.ARCFACE_128, framePixelScratch, targetAlignedScratch);
  return FaceFusionPasteBack.compose(target, generated, transform, 128,
          feather, targetFive, targetMesh478, targetAligned, true,
          framePixelScratch, composedPixelScratch, colorMatchScratch, sharpenScratch);
 }

 private static float[] swapSelectedTargetFaceFromCachedSourceEmbedding(
        float[] sourceEmbedding, Bitmap target, float[] targetFive,
        ArcFaceOnnxRunner arc, InSwapperOnnxRunner swap, float[] emap,
        float weight, int[] framePixelScratch, int[] target112Scratch,
        int[] target128Scratch) throws Exception {
  if (sourceEmbedding == null || sourceEmbedding.length != ArcFaceOnnxRunner.EMBEDDING_LENGTH
          || target == null || targetFive == null || arc == null || swap == null) {
   throw new IllegalArgumentException("Cached source embedding, target, landmarks, and model runners are required.");
  }
  int[] target112 = FaceFusionBitmapWarper.warpToArgbPixels(target, targetFive,
          FaceLandmarkAlignment.Template.ARCFACE_112_V2, framePixelScratch, target112Scratch);
  float[] targetEmbedding = arc.runPreprocessed(ArcFaceEmbeddingPreprocessor.prepareNchwRgb(target112));
  float[] projected = InSwapperEmbeddingPreprocessor.prepareSourceEmbedding(sourceEmbedding, emap);
  float[] balanced = InSwapperEmbeddingPreprocessor.balanceSourceEmbedding(projected, targetEmbedding, weight);
  int[] target128 = FaceFusionBitmapWarper.warpToArgbPixels(target, targetFive,
          FaceLandmarkAlignment.Template.ARCFACE_128, framePixelScratch, target128Scratch);
  return swap.runForVideo(balanced, InSwapperCropPreprocessor.prepareTargetNchwRgb(target128));
 }
 public static float[] swapSelectedTargetFace(Bitmap source,ScrfdOutputDecoder.Detection sf,Bitmap target,ScrfdOutputDecoder.Detection tf,ArcFaceOnnxRunner arc,InSwapperOnnxRunner swap,float[] emap,float weight)throws Exception{
  if(sf==null||tf==null)throw new IllegalArgumentException("Selected source and target faces are required.");
  return swapSelectedTargetFace(source,sf.landmarks,target,tf.landmarks,arc,swap,emap,weight);
 }
 private static float[] swapSelectedTargetFace(Bitmap source,float[] s5,Bitmap target,float[] t5,ArcFaceOnnxRunner arc,InSwapperOnnxRunner swap,float[] emap,float weight)throws Exception{
  if(source==null||target==null||s5==null||t5==null||arc==null||swap==null)throw new IllegalArgumentException("Images, landmarks, and both model runners are required.");
  int[] s112=FaceFusionBitmapWarper.warpToArgbPixels(source,s5,FaceLandmarkAlignment.Template.ARCFACE_112_V2),t112=FaceFusionBitmapWarper.warpToArgbPixels(target,t5,FaceLandmarkAlignment.Template.ARCFACE_112_V2);
  float[] se=arc.run(ArcFaceEmbeddingPreprocessor.prepareNchwRgb(s112)),te=arc.run(ArcFaceEmbeddingPreprocessor.prepareNchwRgb(t112));
  float[] projected=InSwapperEmbeddingPreprocessor.prepareSourceEmbedding(se,emap),balanced=InSwapperEmbeddingPreprocessor.balanceSourceEmbedding(projected,te,weight);
  int[] t128=FaceFusionBitmapWarper.warpToArgbPixels(target,t5,FaceLandmarkAlignment.Template.ARCFACE_128);
  return swap.run(balanced,InSwapperCropPreprocessor.prepareTargetNchwRgb(t128));
 }
}