package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

/**
 * Converts FaceFusion INSwapper RGB NCHW output to an image and pastes it back
 * through the inverse five-point alignment transform.
 *
 * Uses a soft elliptical face mask instead of a rectangular crop mask,
 * reducing visible square edges around the forehead, cheeks, temples and jaw.
 * This is a portable fallback, not FaceFusion's full occlusion-aware mask stack.
 */
public final class FaceFusionPasteBack {
    // Immutable face-mask profile shared by every output pixel and video frame.
    // Keeping it static avoids allocating a nested array for each mask sample.
    private static final double[][] DEFAULT_FACE_PROFILE = {
            {2, 7}, {10, 18}, {24, 31}, {40, 40},
            {58, 43}, {74, 43}, {88, 40}, {100, 34},
            {110, 26}, {118, 16}, {123, 4}, {125, 0}
    };

    private FaceFusionPasteBack() { }

    public static Bitmap compose(
            Bitmap target,
            float[] generatedNchwRgb,
            double[] sourceToCrop,
            int cropSize,
            int featherPixels) {
        return compose(target, generatedNchwRgb, sourceToCrop, cropSize,
                featherPixels, null);
    }

    /**
     * Optional target-mouth preservation: restores the original target pixels
     * around the detected nose/mouth landmarks after identity compositing.
     * This retains visible mouth pose and objects held at the lips (for example,
     * food) instead of letting the generated face repaint that region.
     */
    public static Bitmap compose(
            Bitmap target,
            float[] generatedNchwRgb,
            double[] sourceToCrop,
            int cropSize,
            int featherPixels,
            float[] targetLandmarks) {
        return compose(target, generatedNchwRgb, sourceToCrop, cropSize,
                featherPixels, targetLandmarks, null);
    }

    /** Uses 68 target landmarks for the primary face contour, while retaining
     * the five-point landmarks for the existing mouth-preservation behavior. */
    public static Bitmap compose(
            Bitmap target, float[] generatedNchwRgb, double[] sourceToCrop,
            int cropSize, int featherPixels, float[] targetLandmarks,
            float[] targetLandmarks68) {
        return compose(target, generatedNchwRgb, sourceToCrop, cropSize,
                featherPixels, targetLandmarks, targetLandmarks68, null);
    }

    /** Color-matches the generated crop to the target's aligned scene-lit skin. */
    public static Bitmap compose(
            Bitmap target, float[] generatedNchwRgb, double[] sourceToCrop,
            int cropSize, int featherPixels, float[] targetLandmarks,
            float[] targetLandmarks68, int[] targetAlignedArgb) {
        return compose(target, generatedNchwRgb, sourceToCrop, cropSize,
                featherPixels, targetLandmarks, targetLandmarks68,
                targetAlignedArgb, false);
    }

    /** Video-only option for a modest lower-lip/tongue preservation extension. */
    public static Bitmap compose(
            Bitmap target, float[] generatedNchwRgb, double[] sourceToCrop,
            int cropSize, int featherPixels, float[] targetLandmarks,
            float[] targetLandmarks68, int[] targetAlignedArgb,
            boolean extendedMouthPreservation) {
        return compose(target, generatedNchwRgb, sourceToCrop, cropSize,
                featherPixels, targetLandmarks, targetLandmarks68,
                targetAlignedArgb, extendedMouthPreservation, null);
    }

    /** Video-only overload reusing storage for the unmodified target pixels. */
    public static Bitmap compose(
            Bitmap target, float[] generatedNchwRgb, double[] sourceToCrop,
            int cropSize, int featherPixels, float[] targetLandmarks,
            float[] targetLandmarks68, int[] targetAlignedArgb,
            boolean extendedMouthPreservation, int[] originalPixelsScratch) {
        return compose(target, generatedNchwRgb, sourceToCrop, cropSize,
                featherPixels, targetLandmarks, targetLandmarks68,
                targetAlignedArgb, extendedMouthPreservation,
                originalPixelsScratch, null);
    }

    /** Video-only overload reusing both full-frame compositing buffers. */
    public static Bitmap compose(
            Bitmap target, float[] generatedNchwRgb, double[] sourceToCrop,
            int cropSize, int featherPixels, float[] targetLandmarks,
            float[] targetLandmarks68, int[] targetAlignedArgb,
            boolean extendedMouthPreservation, int[] originalPixelsScratch,
            int[] composedPixelsScratch) {
        return compose(target, generatedNchwRgb, sourceToCrop, cropSize,
                featherPixels, targetLandmarks, targetLandmarks68, targetAlignedArgb,
                extendedMouthPreservation, originalPixelsScratch, composedPixelsScratch,
                null, null);
    }

    /** Video-only overload reusing crop-sized color and detail buffers. */
    public static Bitmap compose(
            Bitmap target, float[] generatedNchwRgb, double[] sourceToCrop,
            int cropSize, int featherPixels, float[] targetLandmarks,
            float[] targetLandmarks68, int[] targetAlignedArgb,
            boolean extendedMouthPreservation, int[] originalPixelsScratch,
            int[] composedPixelsScratch, float[] colorMatchScratch,
            float[] sharpenScratch) {
        if (target == null || target.isRecycled()) {
            throw new IllegalArgumentException("A valid target bitmap is required.");
        }
        if (generatedNchwRgb == null || generatedNchwRgb.length != 3 * cropSize * cropSize) {
            throw new IllegalArgumentException("Generated crop must be RGB NCHW with three crop-sized planes.");
        }
        if (sourceToCrop == null || sourceToCrop.length != 6 || cropSize <= 0) {
            throw new IllegalArgumentException("A six-value affine transform and positive crop size are required.");
        }
        if (featherPixels < 1 || featherPixels * 2 >= cropSize) {
            throw new IllegalArgumentException("Feather width must be between 1 and half the crop size.");
        }

        double a = sourceToCrop[0], b = sourceToCrop[1], tx = sourceToCrop[2];
        double c = sourceToCrop[3], d = sourceToCrop[4], ty = sourceToCrop[5];
        double determinant = a * d - b * c;
        if (!Double.isFinite(determinant) || Math.abs(determinant) < 1.0e-12) {
            throw new IllegalArgumentException("Affine transform is not invertible.");
        }

        if (targetAlignedArgb != null && targetAlignedArgb.length != cropSize * cropSize) {
            throw new IllegalArgumentException("Aligned target reference must match the generated crop size.");
        }
        double[][] landmarkMask = buildLandmarkMask(targetLandmarks68, a, b, tx, c, d, ty);
        // Match only low-frequency skin color from cheek/forehead patches; keep identity detail intact.
        float[] colorMatchedRgb = targetAlignedArgb != null
                ? matchSkinColor(generatedNchwRgb, targetAlignedArgb, cropSize, colorMatchScratch)
                : generatedNchwRgb;
        // Keep sharpening restrained so color/texture differences are not amplified.
        float[] eyeEnhancedRgb = landmarkMask != null
                ? sharpenFacialDetails(colorMatchedRgb, cropSize, targetLandmarks68,
                        a, b, tx, c, d, ty, sharpenScratch)
                : colorMatchedRgb;
        // Reintroduce a restrained amount of the target's real high-frequency
        // skin detail (pores/fine texture) without copying its facial structure.
        // This runs in-place, so the video path keeps reusing its existing buffers.
        if (targetAlignedArgb != null) {
            transferNaturalSkinTexture(eyeEnhancedRgb, targetAlignedArgb, cropSize);
        }

        int width = target.getWidth();
        int height = target.getHeight();
        int pixelCount = Math.multiplyExact(width, height);
        int[] base = composedPixelsScratch != null
                && composedPixelsScratch.length == pixelCount
                && composedPixelsScratch != originalPixelsScratch
                ? composedPixelsScratch : new int[pixelCount];
        target.getPixels(base, 0, width, 0, 0, width, height);
        int[] original = null;
        if (targetLandmarks != null) {
            original = originalPixelsScratch != null
                    && originalPixelsScratch.length == pixelCount
                    ? originalPixelsScratch : new int[pixelCount];
            // base now becomes the composited output; preserve the untouched
            // target pixels in reusable storage for the final mouth restoration.
            System.arraycopy(base, 0, original, 0, pixelCount);
        }

        // Inverse-transform crop corners without allocating temporary point arrays.
        double p00x = (-d * tx + b * ty) / determinant;
        double p00y = (c * tx - a * ty) / determinant;
        double p10x = (d * (cropSize - tx) + b * ty) / determinant;
        double p10y = (-c * (cropSize - tx) - a * ty) / determinant;
        double p01x = (-d * tx - b * (cropSize - ty)) / determinant;
        double p01y = (c * tx + a * (cropSize - ty)) / determinant;
        double p11x = (d * (cropSize - tx) - b * (cropSize - ty)) / determinant;
        double p11y = (-c * (cropSize - tx) + a * (cropSize - ty)) / determinant;
        double minX = Math.min(Math.min(p00x, p10x), Math.min(p01x, p11x));
        double minY = Math.min(Math.min(p00y, p10y), Math.min(p01y, p11y));
        double maxX = Math.max(Math.max(p00x, p10x), Math.max(p01x, p11x));
        double maxY = Math.max(Math.max(p00y, p10y), Math.max(p01y, p11y));
        int x1 = clamp((int) Math.floor(minX), 0, width);
        int y1 = clamp((int) Math.floor(minY), 0, height);
        int x2 = clamp((int) Math.ceil(maxX), 0, width);
        int y2 = clamp((int) Math.ceil(maxY), 0, height);

        for (int y = y1; y < y2; y++) {
            for (int x = x1; x < x2; x++) {
                double cropX = a * x + b * y + tx;
                double cropY = c * x + d * y + ty;
                if (cropX < 0 || cropY < 0 || cropX >= cropSize || cropY >= cropSize) {
                    continue;
                }
                // Face-shaped mask: broadest at the cheekbones, tapered at
                // the jaw and chin, and clipped above the neck/shoulders.
                // This prevents the aligned crop's lower corners from painting
                // generated cheek pixels onto the target's shoulders.
                double alpha = landmarkMask != null
                        ? faceMaskAlpha(cropX, cropY, landmarkMask, featherPixels)
                        : faceMaskAlpha(cropX, cropY, cropSize, featherPixels);
                if (alpha <= 0.0) continue;

                int generated = sampleRgb(eyeEnhancedRgb, cropSize, cropX, cropY);
                int index = y * width + x;
                base[index] = blend(base[index], generated, alpha);
            }
        }

        if (targetLandmarks68 != null && targetLandmarks68.length == 478 * 2) {
            // Preserve the target's live mouth region using the actual MediaPipe
            // lip contour. The SCRFD five-point ellipse was too small to retain
            // a protruding tongue or food crossing the lips during licking/eating.
            // Preserve the complete visible mouth using its 20-point outer-lip
            // contour; the video path also adds a restrained lower-tongue allowance.
            MouthPreservationMask.apply(base, original, width, height,
                    targetLandmarks68, extendedMouthPreservation);
        } else if (targetLandmarks != null) {
            preserveTargetMouth(base, original, width, height, targetLandmarks);
        }

        Bitmap result = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        result.setPixels(base, 0, width, 0, 0, width, height);
        return result;
    }


    /**
     * Preserves the target's mouth, visible tongue, and nearby food using
     * MediaPipe lip landmarks. The protected soft region extends below the
     * lips so a tongue protruding while licking is not painted over by the
     * generated identity. Coordinates are in the original target frame.
     */
    private static void preserveTargetMouthMesh(int[] composed, int[] original,
            int width, int height, float[] mesh, boolean extendedPreservation) {
        if (mesh == null || mesh.length != 478 * 2) return;

        // Inner-lip landmarks describe the opening. Validate every coordinate
        // before using it so a bad mesh cannot create an oversized restore mask.
        int[] ids = {78, 308, 13, 14};
        for (int id : ids) {
            if (!Float.isFinite(mesh[id * 2]) || !Float.isFinite(mesh[id * 2 + 1])) return;
        }

        double leftX = mesh[78 * 2], leftY = mesh[78 * 2 + 1];
        double rightX = mesh[308 * 2], rightY = mesh[308 * 2 + 1];
        double upperX = mesh[13 * 2], upperY = mesh[13 * 2 + 1];
        double lowerX = mesh[14 * 2], lowerY = mesh[14 * 2 + 1];
        double mouthWidth = Math.hypot(rightX - leftX, rightY - leftY);
        double mouthGap = Math.hypot(lowerX - upperX, lowerY - upperY);
        if (!Double.isFinite(mouthWidth) || !Double.isFinite(mouthGap)
                || mouthWidth < 3.0) return;

        // Closed-mouth frames should retain the swapped person's lips.
        if (mouthGap < mouthWidth * 0.035) return;

        // Keep the original still-image mask unchanged. Video may opt into a
        // slightly taller mask so a protruding tongue is less likely to be
        // painted over, while the cap limits restoration of surrounding skin.
        double centerX = (leftX + rightX) * 0.5;
        double centerY = (upperY + lowerY) * 0.5;
        double radiusX = mouthWidth * 0.43;
        double radiusY = Math.max(mouthGap * 0.78, mouthWidth * 0.075);
        if (extendedPreservation) {
            centerY += mouthWidth * 0.045;
            radiusX = mouthWidth * 0.49;
            radiusY = Math.min(Math.max(mouthGap * 1.12, mouthWidth * 0.13),
                    mouthWidth * 0.24);
        }

        // Rotate the protection ellipse with the mouth-corner axis. An
        // axis-aligned ellipse drifts across the lips when the head is tilted.
        double angle = Math.atan2(rightY - leftY, rightX - leftX);
        double cos = Math.cos(angle), sin = Math.sin(angle);
        double extentX = Math.sqrt(radiusX * radiusX * cos * cos
                + radiusY * radiusY * sin * sin);
        double extentY = Math.sqrt(radiusX * radiusX * sin * sin
                + radiusY * radiusY * cos * cos);
        int x1 = clamp((int) Math.floor(centerX - extentX - 2), 0, width);
        int y1 = clamp((int) Math.floor(centerY - extentY - 2), 0, height);
        int x2 = clamp((int) Math.ceil(centerX + extentX + 2), 0, width);
        int y2 = clamp((int) Math.ceil(centerY + extentY + 2), 0, height);
        double feather = Math.max(1.5, Math.min(radiusX, radiusY) * 0.24);

        for (int y = y1; y < y2; y++) {
            for (int x = x1; x < x2; x++) {
                double dx = x - centerX, dy = y - centerY;
                double localX = cos * dx + sin * dy;
                double localY = -sin * dx + cos * dy;
                double nx = localX / radiusX;
                double ny = localY / radiusY;
                double radial = Math.sqrt(nx * nx + ny * ny);
                if (radial >= 1.0) continue;
                double edge = (1.0 - radial) * Math.min(radiusX, radiusY);
                double alpha = smoothstep(0.0, feather, edge);
                int index = y * width + x;
                composed[index] = blend(composed[index], original[index], alpha);
            }
        }
    }

    /**
     * Keeps the target's mouth expression and any object crossing the lips.
     * Five-point SCRFD landmarks are only a coarse guide; the soft elliptical
     * region is deliberately conservative and is not semantic segmentation.
     */
    private static void preserveTargetMouth(int[] composed, int[] original,
            int width, int height, float[] landmarks) {
        if (landmarks == null || landmarks.length != 10) return;
        double noseX = landmarks[4], noseY = landmarks[5];
        double leftX = landmarks[6], leftY = landmarks[7];
        double rightX = landmarks[8], rightY = landmarks[9];
        double mouthX = (leftX + rightX) * 0.5;
        double mouthY = (leftY + rightY) * 0.5;
        double mouthWidth = Math.hypot(rightX - leftX, rightY - leftY);
        double vertical = Math.abs(mouthY - noseY);
        if (!Double.isFinite(mouthWidth) || !Double.isFinite(vertical)
                || mouthWidth < 2.0 || vertical < 2.0) return;

        // Include the lips and a modest area immediately around them, while
        // avoiding a broad lower-face patch that would erase the swapped jaw.
        double centerX = mouthX;
        double centerY = mouthY + 0.12 * vertical;
        double radiusX = 0.86 * mouthWidth;
        double radiusY = 0.78 * vertical;
        int x1 = clamp((int) Math.floor(centerX - radiusX - 2), 0, width);
        int y1 = clamp((int) Math.floor(centerY - radiusY - 2), 0, height);
        int x2 = clamp((int) Math.ceil(centerX + radiusX + 2), 0, width);
        int y2 = clamp((int) Math.ceil(centerY + radiusY + 2), 0, height);
        double feather = Math.max(2.0, Math.min(radiusX, radiusY) * 0.18);

        for (int y = y1; y < y2; y++) {
            for (int x = x1; x < x2; x++) {
                double nx = (x - centerX) / radiusX;
                double ny = (y - centerY) / radiusY;
                double radial = Math.sqrt(nx * nx + ny * ny);
                if (radial >= 1.0) continue;
                double edge = (1.0 - radial) * Math.min(radiusX, radiusY);
                double alpha = smoothstep(0.0, feather, edge);
                int index = y * width + x;
                composed[index] = blend(composed[index], original[index], alpha);
            }
        }
    }

    /**
     * Approximate face oval in the 128px INSwapper crop. Half-width is
     * widest across the cheekbones and progressively narrows toward chin.
     * The lower boundary ends at the chin rather than extending into neck
     * and shoulder pixels. Edge feathering keeps the transition soft.
     */
    private static double faceMaskAlpha(double x, double y, int cropSize,
            int featherPixels) {
        if (cropSize <= 0) return 0.0;
        double scale = 128.0 / cropSize;
        double px = x * scale;
        double py = y * scale;
        double center = 63.5;
        // Slightly tighter contour: the previous fixed profile reached too far
        // beyond the aligned cheeks on narrow or angled faces, making the pasted
        // head appear larger than the target. Keep the chin taper and reduce only
        // the lateral cheek/temple reach.
        double[][] profile = DEFAULT_FACE_PROFILE;
        if (py <= profile[0][0] || py >= profile[profile.length - 1][0]) {
            return 0.0;
        }
        double halfWidth = profile[profile.length - 1][1];
        for (int i = 0; i < profile.length - 1; i++) {
            if (py >= profile[i][0] && py <= profile[i + 1][0]) {
                double span = profile[i + 1][0] - profile[i][0];
                double t = (py - profile[i][0]) / span;
                halfWidth = profile[i][1]
                        + (profile[i + 1][1] - profile[i][1]) * t;
                break;
            }
        }
        double edge = Math.min(Math.min(px - (center - halfWidth),
                (center + halfWidth) - px), Math.min(py - 2.0, 125.0 - py));
        // Keep only a narrow anti-alias transition. The previous full feather width
        // softened the whole face boundary and made the pasted mask look blurry.
        double feather = Math.max(1.0, featherPixels * scale * 0.55);
        return smoothstep(0.0, feather, edge);
    }

    /** Builds a crop-space face contour from 68 landmarks. */
    private static double[][] buildLandmarkMask(float[] points, double a, double b,
            double tx, double c, double d, double ty) {
        if (points == null) return null;
        if (points.length == 478 * 2) return buildMeshLandmarkMask(points, a, b, tx, c, d, ty);
        if (points.length != 136) return null;
        for (float value : points) if (!Float.isFinite(value)) return null;
        double[][] jaw = new double[17][2];
        for (int i = 0; i <= 16; i++)
            jaw[i] = mapPoint(points[i * 2], points[i * 2 + 1], a, b, tx, c, d, ty);
        double[] leftEye = average(points, 36, 42);
        double[] rightEye = average(points, 42, 48);
        double eyeDistance = Math.hypot(rightEye[0] - leftEye[0], rightEye[1] - leftEye[1]);
        if (!Double.isFinite(eyeDistance) || eyeDistance < 4.0) return null;
        double[] leftBrow = mapPoint(points[34], points[35], a, b, tx, c, d, ty);
        double[] rightBrow = mapPoint(points[52], points[53], a, b, tx, c, d, ty);
        double[] leftEyeCrop = mapPoint(leftEye[0], leftEye[1], a, b, tx, c, d, ty);
        double[] rightEyeCrop = mapPoint(rightEye[0], rightEye[1], a, b, tx, c, d, ty);
        if (distance(jaw[0], leftBrow) > 65 || distance(jaw[16], rightBrow) > 65
                || distance(leftBrow, rightBrow) < 8) return null;
        double foreheadLift = Math.max(8.0, Math.min(25.0, eyeDistance * 0.78));
        double centerX = (leftBrow[0] + rightBrow[0]) * 0.5;
        double centerY = (leftBrow[1] + rightBrow[1]) * 0.5 - foreheadLift;
        // Jawline 0..16, then a smooth estimated forehead arc from right to left.
        double[][] polygon = new double[30][2];
        int n = 0;
        for (double[] p : jaw) polygon[n++] = p;
        for (int i = 0; i <= 12; i++) {
            double t = 1.0 - i / 12.0;
            double one = 1.0 - t;
            double x = one * one * leftBrow[0] + 2 * one * t * centerX + t * t * rightBrow[0];
            double y = one * one * leftBrow[1] + 2 * one * t * centerY + t * t * rightBrow[1];
            polygon[n++] = new double[] {x, y};
        }
        if (n != polygon.length) return null;
        // If landmarks are implausible or eyes fall outside, retain the old mask.
        if (!insidePolygon(leftEyeCrop[0], leftEyeCrop[1], polygon)
                || !insidePolygon(rightEyeCrop[0], rightEyeCrop[1], polygon)) return null;
        return polygon;
    }

    /**
     * Mild high-frequency lift inside eye-local ellipses. It cannot recover
     * detail absent from the 128px model output, but can reduce softness from
     * model output and resampling without globally sharpening facial skin.
     */
    private static float[] sharpenFacialDetails(float[] chw, int size, float[] points,
            double a, double b, double tx, double c, double d, double ty,
            float[] outputScratch) {
        if (chw == null || points == null || size < 3) return chw;
        if (points.length == 478 * 2) return sharpenMeshDetails(chw, size, points, a, b, tx, c, d, ty, outputScratch);
        if (points.length != 136) return chw;
        double[] left = average(points, 36, 42);
        double[] right = average(points, 42, 48);
        double[] leftCrop = mapPoint(left[0], left[1], a, b, tx, c, d, ty);
        double[] rightCrop = mapPoint(right[0], right[1], a, b, tx, c, d, ty);
        double eyeDistance = distance(leftCrop, rightCrop);
        if (!Double.isFinite(eyeDistance) || eyeDistance < 8.0) return chw;

        // Keep sharpening tightly local: eyes get a mild lift; the nose bridge
        // and tip get a gentler lift so pores/skin are not made crunchy.
        double[] nose = average(points, 27, 36);
        double[] noseCrop = mapPoint(nose[0], nose[1], a, b, tx, c, d, ty);
        double eyeRadiusX = Math.max(3.0, Math.min(10.0, eyeDistance * 0.24));
        double eyeRadiusY = Math.max(2.0, Math.min(6.0, eyeDistance * 0.14));
        double noseRadiusX = Math.max(2.5, Math.min(6.0, eyeDistance * 0.15));
        double noseRadiusY = Math.max(4.0, Math.min(10.0, eyeDistance * 0.25));

        double[][] centers = {leftCrop, rightCrop, noseCrop};
        double[] radiiX = {eyeRadiusX, eyeRadiusX, noseRadiusX};
        double[] radiiY = {eyeRadiusY, eyeRadiusY, noseRadiusY};
        double[] strengths = {0.18, 0.18, 0.12};
        int plane = size * size;
        float[] result = outputScratch != null && outputScratch.length == chw.length
                && outputScratch != chw ? outputScratch : new float[chw.length];
        System.arraycopy(chw, 0, result, 0, chw.length);

        for (int region = 0; region < centers.length; region++) {
            double[] center = centers[region];
            double radiusX = radiiX[region], radiusY = radiiY[region];
            int x1 = clamp((int) Math.floor(center[0] - radiusX - 1), 1, size - 1);
            int y1 = clamp((int) Math.floor(center[1] - radiusY - 1), 1, size - 1);
            int x2 = clamp((int) Math.ceil(center[0] + radiusX + 1), 1, size - 1);
            int y2 = clamp((int) Math.ceil(center[1] + radiusY + 1), 1, size - 1);
            for (int y = y1; y < y2; y++) {
                for (int x = x1; x < x2; x++) {
                    double nx = (x - center[0]) / radiusX;
                    double ny = (y - center[1]) / radiusY;
                    double radial = Math.sqrt(nx * nx + ny * ny);
                    if (radial >= 1.0) continue;
                    double gate = 1.0 - smoothstep(0.72, 1.0, radial);
                    int index = y * size + x;
                    for (int channel = 0; channel < 3; channel++) {
                        int offset = channel * plane;
                        double sum = 0.0;
                        for (int ky = -1; ky <= 1; ky++) {
                            for (int kx = -1; kx <= 1; kx++) {
                                double weight = (kx == 0 ? 2.0 : 1.0)
                                        * (ky == 0 ? 2.0 : 1.0);
                                sum += chw[offset + (y + ky) * size + x + kx] * weight;
                            }
                        }
                        double blurred = sum / 16.0;
                        double original = chw[offset + index];
                        double enhanced = original + strengths[region] * gate * (original - blurred);
                        result[offset + index] = (float) Math.max(0.0, Math.min(1.0, enhanced));
                    }
                }
            }
        }
        return result;
    }

    /** Builds a crop-space contour from MediaPipe's 478-point face oval. */
    private static double[][] buildMeshLandmarkMask(float[] points, double a, double b,
            double tx, double c, double d, double ty) {
        if (points == null || points.length != 478 * 2) return null;
        for (float value : points) if (!Float.isFinite(value)) return null;
        int[] oval = {10,338,297,332,284,251,389,356,454,323,361,288,
                397,365,379,378,400,377,152,148,176,149,150,136,172,
                58,132,93,234,127,162,21,54,103,67,109};
        double[][] polygon = new double[oval.length][2];
        for (int i = 0; i < oval.length; i++) {
            int k = oval[i] * 2;
            polygon[i] = mapPoint(points[k], points[k + 1], a, b, tx, c, d, ty);
        }
        double[] eyeA = averageIndices(points, new int[]{33,133,159,145});
        double[] eyeB = averageIndices(points, new int[]{362,263,386,374});
        double[] left = mapPoint(eyeA[0], eyeA[1], a, b, tx, c, d, ty);
        double[] right = mapPoint(eyeB[0], eyeB[1], a, b, tx, c, d, ty);
        if (distance(left, right) < 4.0
                || !insidePolygon(left[0], left[1], polygon)
                || !insidePolygon(right[0], right[1], polygon)) return null;
        return polygon;
    }

    private static double[] averageIndices(float[] points, int[] indices) {
        if (points == null || points.length != 478 * 2 || indices == null || indices.length == 0)
            return new double[]{Double.NaN, Double.NaN};
        double x = 0.0, y = 0.0;
        for (int index : indices) {
            if (index < 0 || index >= 478) return new double[]{Double.NaN, Double.NaN};
            x += points[index * 2];
            y += points[index * 2 + 1];
        }
        return new double[]{x / indices.length, y / indices.length};
    }

    private static float[] sharpenMeshDetails(float[] chw, int size, float[] points,
            double a, double b, double tx, double c, double d, double ty,
            float[] outputScratch) {
        double[] eyeA = averageIndices(points, new int[]{33,133,159,145});
        double[] eyeB = averageIndices(points, new int[]{362,263,386,374});
        double[] left = mapPoint(eyeA[0], eyeA[1], a, b, tx, c, d, ty);
        double[] right = mapPoint(eyeB[0], eyeB[1], a, b, tx, c, d, ty);
        double[] nosePoint = mapPoint(points[2], points[3], a, b, tx, c, d, ty);
        // Add restrained detail recovery to the upper forehead and both cheeks.
        // These are local high-frequency lifts only; they do not move landmarks,
        // alter the ArcFace crop template, or synthesize missing model detail.
        double[] forehead = mapPoint(points[10 * 2], points[10 * 2 + 1],
                a, b, tx, c, d, ty);
        double[] leftCheek = mapPoint(points[50 * 2], points[50 * 2 + 1],
                a, b, tx, c, d, ty);
        double[] rightCheek = mapPoint(points[280 * 2], points[280 * 2 + 1],
                a, b, tx, c, d, ty);
        double eyeDistance = distance(left, right);
        if (!Double.isFinite(eyeDistance) || eyeDistance < 8.0) return chw;
        double rx = Math.max(3.0, Math.min(10.0, eyeDistance * 0.24));
        double ry = Math.max(2.0, Math.min(6.0, eyeDistance * 0.14));
        double nrx = Math.max(2.5, Math.min(6.0, eyeDistance * 0.15));
        double nry = Math.max(4.0, Math.min(10.0, eyeDistance * 0.25));
        double broadRadius = Math.max(4.0, Math.min(9.0, eyeDistance * 0.22));
        double[][] centers = {left, right, nosePoint, forehead, leftCheek, rightCheek};
        double[] radiiX = {rx, rx, nrx, broadRadius, broadRadius, broadRadius};
        double[] radiiY = {ry, ry, nry, broadRadius * 0.72,
                broadRadius * 0.82, broadRadius * 0.82};
        double[] strengths = {0.48, 0.48, 0.30, 0.10, 0.08, 0.08};
        int plane = size * size;
        float[] result = outputScratch != null && outputScratch.length == chw.length
                && outputScratch != chw ? outputScratch : new float[chw.length];
        System.arraycopy(chw, 0, result, 0, chw.length);
        for (int region = 0; region < centers.length; region++) {
            double[] center = centers[region];
            int x1 = clamp((int)Math.floor(center[0]-radiiX[region]-1),1,size-1);
            int y1 = clamp((int)Math.floor(center[1]-radiiY[region]-1),1,size-1);
            int x2 = clamp((int)Math.ceil(center[0]+radiiX[region]+1),1,size-1);
            int y2 = clamp((int)Math.ceil(center[1]+radiiY[region]+1),1,size-1);
            for (int y=y1;y<y2;y++) for (int x=x1;x<x2;x++) {
                double nx=(x-center[0])/radiiX[region], ny=(y-center[1])/radiiY[region];
                double radial=Math.sqrt(nx*nx+ny*ny);
                if(radial>=1.0) continue;
                double gate=1.0-smoothstep(0.72,1.0,radial);
                int index=y*size+x;
                for(int channel=0;channel<3;channel++){
                    int offset=channel*plane; double sum=0.0;
                    for(int ky=-1;ky<=1;ky++) for(int kx=-1;kx<=1;kx++){
                        double weight=(kx==0?2.0:1.0)*(ky==0?2.0:1.0);
                        sum+=chw[offset+(y+ky)*size+x+kx]*weight;
                    }
                    double original=chw[offset+index];
                    result[offset+index]=(float)Math.max(0.0,Math.min(1.0,
                            original+strengths[region]*gate*(original-sum/16.0)));
                }
            }
        }
        return result;
    }

    /**
     * Conservative per-channel transfer from three skin-only regions in the
     * aligned target crop. The gain/offset are damped to avoid washing out
     * the generated identity or importing target facial features.
     */
    private static float[] matchSkinColor(float[] generated, int[] reference, int size,
            float[] outputScratch) {
        if (generated == null || reference == null || generated.length != 3 * size * size
                || reference.length != size * size || size < 32) return generated;
        int plane = size * size;
        double[] sumG = new double[3], sumR = new double[3];
        double[] sumG2 = new double[3], sumR2 = new double[3];
        int count = 0;
        // Left cheek, right cheek, and forehead; avoid eyes, nose, and mouth.
        double[][] patches = {{0.31,0.62,0.105,0.13},{0.69,0.62,0.105,0.13},
                {0.50,0.30,0.13,0.075}};
        for (int y = 0; y < size; y++) for (int x = 0; x < size; x++) {
            double nx = (x + 0.5) / size, ny = (y + 0.5) / size;
            boolean use = false;
            for (double[] p : patches) {
                double dx = (nx - p[0]) / p[2], dy = (ny - p[1]) / p[3];
                if (dx * dx + dy * dy <= 1.0) { use = true; break; }
            }
            if (!use) continue;
            int argb = reference[y * size + x];
            double red = ((argb >>> 16) & 255) / 255.0;
            double green = ((argb >>> 8) & 255) / 255.0;
            double blue = (argb & 255) / 255.0;
            int index = y * size + x;
            for (int ch = 0; ch < 3; ch++) {
                double gv = Math.max(0.0, Math.min(1.0, generated[ch * plane + index]));
                double rv = ch == 0 ? red : (ch == 1 ? green : blue);
                sumG[ch] += gv; sumG2[ch] += gv * gv;
                sumR[ch] += rv; sumR2[ch] += rv * rv;
            }
            count++;
        }
        if (count < 20) return generated;
        double[] meanG = new double[3], meanR = new double[3];
        double[] stdG = new double[3], stdR = new double[3], gain = new double[3];
        for (int ch = 0; ch < 3; ch++) {
            meanG[ch] = sumG[ch] / count; meanR[ch] = sumR[ch] / count;
            stdG[ch] = Math.sqrt(Math.max(1.0e-5, sumG2[ch] / count - meanG[ch] * meanG[ch]));
            stdR[ch] = Math.sqrt(Math.max(1.0e-5, sumR2[ch] / count - meanR[ch] * meanR[ch]));
            double raw = stdR[ch] / stdG[ch];
            gain[ch] = Math.max(0.82, Math.min(1.22, 1.0 + (raw - 1.0) * 0.55));
        }
        float[] out = outputScratch != null && outputScratch.length == generated.length
                && outputScratch != generated ? outputScratch : new float[generated.length];
        System.arraycopy(generated, 0, out, 0, generated.length);
        for (int i = 0; i < plane; i++) for (int ch = 0; ch < 3; ch++) {
            double v = generated[ch * plane + i];
            double adjusted = meanG[ch] + (v - meanG[ch]) * gain[ch]
                    + (meanR[ch] - meanG[ch]) * 0.68;
            out[ch * plane + i] = (float)Math.max(0.0, Math.min(1.0, adjusted));
        }
        return out;
    }

    /**
     * Adds only high-frequency luminance/chroma residuals from the aligned
     * target skin to the generated identity. The broad facial color and shape
     * remain generated; only subtle local texture is borrowed from the target.
     * Eye, brow, nose, and mouth zones are intentionally excluded.
     */
    private static void transferNaturalSkinTexture(float[] generated, int[] reference, int size) {
        if (generated == null || reference == null || size < 8
                || generated.length != 3 * size * size
                || reference.length != size * size) return;
        int plane = size * size;
        // A restrained luminance-only detail pass avoids colored halos and grain.
        final double strength = 0.055;
        for (int y = 2; y < size - 2; y++) {
            double ny = (y + 0.5) / size;
            for (int x = 2; x < size - 2; x++) {
                double nx = (x + 0.5) / size;
                // Soft cheek and forehead zones; avoid eyes, brows, nose and mouth.
                double left = ellipse(nx, ny, 0.31, 0.62, 0.105, 0.13);
                double right = ellipse(nx, ny, 0.69, 0.62, 0.105, 0.13);
                double forehead = ellipse(nx, ny, 0.50, 0.30, 0.13, 0.075);
                double gate = Math.max(left, Math.max(right, forehead));
                if (gate <= 0.0) continue;

                double centerLuma = 0.0;
                double lowLuma = 0.0;
                for (int ky = -1; ky <= 1; ky++) {
                    for (int kx = -1; kx <= 1; kx++) {
                        int pixel = reference[(y + ky) * size + x + kx];
                        double red = (pixel >>> 16) & 255;
                        double green = (pixel >>> 8) & 255;
                        double blue = pixel & 255;
                        double luma = (0.299 * red + 0.587 * green + 0.114 * blue) / 255.0;
                        double weight = (kx == 0 ? 2.0 : 1.0)
                                * (ky == 0 ? 2.0 : 1.0);
                        lowLuma += luma * weight;
                        if (kx == 0 && ky == 0) centerLuma = luma;
                    }
                }
                double detail = Math.max(-0.12, Math.min(0.12, centerLuma - lowLuma / 16.0));
                double delta = detail * strength * gate;
                int index = y * size + x;
                for (int channel = 0; channel < 3; channel++) {
                    int offset = channel * plane + index;
                    generated[offset] = (float) Math.max(0.0,
                            Math.min(1.0, generated[offset] + delta));
                }
            }
        }
    }

    private static double ellipse(double x, double y, double cx, double cy,
            double rx, double ry) {
        double dx = (x - cx) / rx, dy = (y - cy) / ry;
        double distance = Math.sqrt(dx * dx + dy * dy);
        return 1.0 - smoothstep(0.72, 1.0, distance);
    }

    private static double[] average(float[] points, int start, int end) {
        double x = 0, y = 0;
        for (int i = start; i < end; i++) { x += points[i * 2]; y += points[i * 2 + 1]; }
        return new double[] {x / (end - start), y / (end - start)};
    }

    private static double[] mapPoint(double x, double y, double a, double b,
            double tx, double c, double d, double ty) {
        return new double[] {a * x + b * y + tx, c * x + d * y + ty};
    }

    private static double distance(double[] p, double[] q) {
        return Math.hypot(p[0] - q[0], p[1] - q[1]);
    }

    /** Feather only inside the contour, keeping generated pixels off shoulders/background. */
    private static double faceMaskAlpha(double x, double y, double[][] polygon,
            int featherPixels) {
        if (!insidePolygon(x, y, polygon)) return 0.0;
        double minDistance = Double.POSITIVE_INFINITY;
        for (int i = 0; i < polygon.length; i++) {
            double[] p = polygon[i], q = polygon[(i + 1) % polygon.length];
            double dx = q[0] - p[0], dy = q[1] - p[1];
            double length2 = dx * dx + dy * dy;
            double t = length2 <= 1.0e-9 ? 0.0
                    : Math.max(0.0, Math.min(1.0, ((x - p[0]) * dx + (y - p[1]) * dy) / length2));
            minDistance = Math.min(minDistance, Math.hypot(x - (p[0] + t * dx), y - (p[1] + t * dy)));
        }
        double feather = Math.max(2.0, Math.min(9.0, featherPixels * 0.72));
        return smoothstep(0.0, feather, minDistance);
    }

    private static boolean insidePolygon(double x, double y, double[][] polygon) {
        boolean inside = false;
        for (int i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
            double xi = polygon[i][0], yi = polygon[i][1];
            double xj = polygon[j][0], yj = polygon[j][1];
            if ((yi > y) != (yj > y)
                    && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
        }
        return inside;
    }

    /** FaceFusion model output is [1,3,H,W] RGB with values expected in [0,1]. */
    private static int sampleRgb(float[] chw, int size, double x, double y) {
        int plane = size * size;
        int r = channelCubic(chw, 0, size, x, y);
        int g = channelCubic(chw, plane, size, x, y);
        int b = channelCubic(chw, 2 * plane, size, x, y);
        return 0xff000000 | (r << 16) | (g << 8) | b;
    }

    /**
     * Catmull-Rom bicubic reconstruction for the 128px generated face.
     * Bilinear reconstruction softened fine eye/nose edges after the local
     * detail pass; cubic reconstruction retains more edge contrast while
     * clamping ringing/overshoot to the valid RGB range.
     */
    private static int channelCubic(float[] data, int offset, int size,
            double x, double y) {
        int baseX = (int) Math.floor(x);
        int baseY = (int) Math.floor(y);
        double fx = x - baseX;
        double fy = y - baseY;
        double value = 0.0;
        for (int j = 0; j < 4; j++) {
            int sy = clamp(baseY + j - 1, 0, size - 1);
            double wy = cubicWeight(fy, j);
            for (int i = 0; i < 4; i++) {
                int sx = clamp(baseX + i - 1, 0, size - 1);
                double wx = cubicWeight(fx, i);
                value += unit(data[offset + sy * size + sx]) * wx * wy;
            }
        }
        return clamp((int) Math.round(Math.max(0.0, Math.min(1.0, value)) * 255.0),
                0, 255);
    }

    /** Returns one Catmull-Rom weight without allocating a per-pixel array. */
    private static double cubicWeight(double t, int index) {
        double t2 = t * t;
        double t3 = t2 * t;
        switch (index) {
            case 0: return -0.5 * t + t2 - 0.5 * t3;
            case 1: return 1.0 - 2.5 * t2 + 1.5 * t3;
            case 2: return 0.5 * t + 2.0 * t2 - 1.5 * t3;
            case 3: return -0.5 * t2 + 0.5 * t3;
            default: throw new IllegalArgumentException("Cubic weight index must be 0..3.");
        }
    }

    private static double unit(float value) {
        if (!Float.isFinite(value)) throw new IllegalArgumentException("Model output contains a non-finite value.");
        return Math.max(0.0, Math.min(1.0, value));
    }


    private static int blend(int original, int generated, double alpha) {
        int r = mix((original >>> 16) & 255, (generated >>> 16) & 255, alpha);
        int g = mix((original >>> 8) & 255, (generated >>> 8) & 255, alpha);
        int b = mix(original & 255, generated & 255, alpha);
        return 0xff000000 | (r << 16) | (g << 8) | b;
    }

    private static int mix(int from, int to, double alpha) {
        return clamp((int) Math.round(from + (to - from) * alpha), 0, 255);
    }

    private static double smoothstep(double low, double high, double value) {
        double t = Math.max(0.0, Math.min(1.0, (value - low) / (high - low)));
        return t * t * (3.0 - 2.0 * t);
    }

    private static int clamp(int value, int low, int high) {
        return Math.max(low, Math.min(high, value));
    }
}
