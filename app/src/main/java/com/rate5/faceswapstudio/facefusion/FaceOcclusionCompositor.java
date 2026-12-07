package com.rate5.faceswapstudio.facefusion;

import android.graphics.Bitmap;

/**
 * Final foreground-preservation layer shared by hand, object, and mouth/tongue
 * segmentation. A mask value of 0 keeps the swapped frame; 1 restores the
 * untouched target frame. The model-specific detectors must produce masks in
 * original-frame pixel coordinates before calling this compositor.
 */
public final class FaceOcclusionCompositor {
    private FaceOcclusionCompositor() { }

    /**
     * Restores foreground pixels over a face-swapped frame using a soft mask.
     * The input mask is one float per pixel, row-major, in [0, 1].
     */
    public static Bitmap composite(Bitmap originalFrame, Bitmap swappedFrame,
            float[] preservationMask) {
        if (originalFrame == null || swappedFrame == null
                || originalFrame.isRecycled() || swappedFrame.isRecycled()) {
            throw new IllegalArgumentException("Original and swapped frames must be valid bitmaps.");
        }
        int width = originalFrame.getWidth();
        int height = originalFrame.getHeight();
        if (swappedFrame.getWidth() != width || swappedFrame.getHeight() != height) {
            throw new IllegalArgumentException("Original and swapped frames must have matching dimensions.");
        }
        int pixelCount = Math.multiplyExact(width, height);
        if (preservationMask == null || preservationMask.length != pixelCount) {
            throw new IllegalArgumentException("Preservation mask must contain one value per frame pixel.");
        }

        int[] original = new int[pixelCount];
        int[] swapped = new int[pixelCount];
        int[] output = new int[pixelCount];
        originalFrame.getPixels(original, 0, width, 0, 0, width, height);
        swappedFrame.getPixels(swapped, 0, width, 0, 0, width, height);

        for (int i = 0; i < pixelCount; i++) {
            float alpha = preservationMask[i];
            if (!Float.isFinite(alpha)) alpha = 0.0f;
            alpha = Math.max(0.0f, Math.min(1.0f, alpha));
            output[i] = blend(swapped[i], original[i], alpha);
        }

        Bitmap result = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        result.setPixels(output, 0, width, 0, 0, width, height);
        return result;
    }

    /** Combines independent hand, object, and tongue masks without erasing coverage. */
    public static float[] combineMasks(float[] handMask, float[] objectMask,
            float[] tongueMask, int pixelCount) {
        if (pixelCount <= 0) {
            throw new IllegalArgumentException("Pixel count must be positive.");
        }
        validateOptionalMask(handMask, pixelCount, "hand");
        validateOptionalMask(objectMask, pixelCount, "object");
        validateOptionalMask(tongueMask, pixelCount, "tongue");
        float[] combined = new float[pixelCount];
        for (int i = 0; i < pixelCount; i++) {
            float hand = valueAt(handMask, i);
            float object = valueAt(objectMask, i);
            float tongue = valueAt(tongueMask, i);
            combined[i] = Math.max(hand, Math.max(object, tongue));
        }
        return combined;
    }

    private static void validateOptionalMask(float[] mask, int pixelCount, String name) {
        if (mask != null && mask.length != pixelCount) {
            throw new IllegalArgumentException(name + " mask dimensions do not match the frame.");
        }
    }

    private static float valueAt(float[] mask, int index) {
        if (mask == null || !Float.isFinite(mask[index])) return 0.0f;
        return Math.max(0.0f, Math.min(1.0f, mask[index]));
    }

    private static int blend(int background, int foreground, float alpha) {
        int inverse = 255 - Math.round(alpha * 255.0f);
        int a = channel(background >>> 24, foreground >>> 24, alpha, inverse);
        int r = channel((background >>> 16) & 255, (foreground >>> 16) & 255, alpha, inverse);
        int g = channel((background >>> 8) & 255, (foreground >>> 8) & 255, alpha, inverse);
        int b = channel(background & 255, foreground & 255, alpha, inverse);
        return (a << 24) | (r << 16) | (g << 8) | b;
    }

    private static int channel(int background, int foreground, float alpha, int inverse) {
        return (background * inverse + foreground * Math.round(alpha * 255.0f) + 127) / 255;
    }
}
