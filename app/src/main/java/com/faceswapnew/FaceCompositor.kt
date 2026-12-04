package com.faceswapnew

import android.graphics.Bitmap
import kotlin.math.sqrt

/**
 * Projects an aligned 128x128 swap result back onto its original video frame.
 * Uses the same five-point similarity transform as FaceAligner and a feathered
 * elliptical mask to avoid a hard rectangular edge. This is a per-frame compositor;
 * it does not perform video decoding, identity tracking, or video encoding.
 */
object FaceCompositor {
    private val reference112 = arrayOf(
        38.2946f to 51.6963f,
        73.5318f to 51.5014f,
        56.0252f to 71.7366f,
        41.5493f to 92.3655f,
        70.7299f to 92.2041f
    )

    fun composite(original: Bitmap, landmarks: List<Pair<Float, Float>>, swapped128: Bitmap): Bitmap {
        require(landmarks.size == 5) { "Exactly five facial landmarks are required" }
        require(swapped128.width == 128 && swapped128.height == 128) {
            "The swapped face must be 128x128"
        }
        val scale = 128f / 112f
        val dst = reference112.map { (x, y) -> (x * scale) to (y * scale) }
        val srcCx = landmarks.map { it.first }.average().toFloat()
        val srcCy = landmarks.map { it.second }.average().toFloat()
        val dstCx = dst.map { it.first }.average().toFloat()
        val dstCy = dst.map { it.second }.average().toFloat()
        var denominator = 0.0
        var aNumerator = 0.0
        var bNumerator = 0.0
        for (i in 0 until 5) {
            val sx = landmarks[i].first - srcCx
            val sy = landmarks[i].second - srcCy
            val dx = dst[i].first - dstCx
            val dy = dst[i].second - dstCy
            denominator += (sx * sx + sy * sy).toDouble()
            aNumerator += (sx * dx + sy * dy).toDouble()
            bNumerator += (sx * dy - sy * dx).toDouble()
        }
        require(denominator > 1e-8) { "Facial landmarks are degenerate" }
        val a = (aNumerator / denominator).toFloat()
        val b = (bNumerator / denominator).toFloat()
        val tx = dstCx - a * srcCx + b * srcCy
        val ty = dstCy - b * srcCx - a * srcCy
        val det = a * a + b * b
        require(det > 1e-10f && det.isFinite()) { "Invalid face transform" }

        // Map the aligned square's four corners back to frame coordinates.
        fun inverse(u: Float, v: Float): Pair<Float, Float> {
            val x = (a * (u - tx) + b * (v - ty)) / det
            val y = (-b * (u - tx) + a * (v - ty)) / det
            return x to y
        }
        val corners = listOf(
            inverse(0f, 0f), inverse(127f, 0f),
            inverse(0f, 127f), inverse(127f, 127f)
        )
        val left = (corners.minOf { it.first }.toInt() - 2).coerceIn(0, original.width - 1)
        val top = (corners.minOf { it.second }.toInt() - 2).coerceIn(0, original.height - 1)
        val right = (corners.maxOf { it.first }.toInt() + 3).coerceIn(left + 1, original.width)
        val bottom = (corners.maxOf { it.second }.toInt() + 3).coerceIn(top + 1, original.height)

        val result = original.copy(Bitmap.Config.ARGB_8888, true)
        val originalPixels = IntArray((right - left) * (bottom - top))
        result.getPixels(originalPixels, 0, right - left, left, top, right - left, bottom - top)
        val swapPixels = IntArray(128 * 128)
        swapped128.getPixels(swapPixels, 0, 128, 0, 0, 128, 128)

        for (y in top until bottom) {
            for (x in left until right) {
                val u = a * x - b * y + tx
                val v = b * x + a * y + ty
                if (u < 0f || v < 0f || u >= 127f || v >= 127f) continue
                val nx = (u - 63.5f) / 59f
                val ny = (v - 63.5f) / 63f
                val radius = sqrt(nx * nx + ny * ny)
                if (radius >= 1f) continue
                val alpha = when {
                    radius <= 0.78f -> 1f
                    else -> ((1f - radius) / 0.22f).coerceIn(0f, 1f)
                }
                val sx = u.toInt().coerceIn(0, 126)
                val sy = v.toInt().coerceIn(0, 126)
                val fx = u - sx
                val fy = v - sy
                val c00 = swapPixels[sy * 128 + sx]
                val c10 = swapPixels[sy * 128 + sx + 1]
                val c01 = swapPixels[(sy + 1) * 128 + sx]
                val c11 = swapPixels[(sy + 1) * 128 + sx + 1]
                val index = (y - top) * (right - left) + (x - left)
                val base = originalPixels[index]
                fun channel(shift: Int): Int {
                    fun ch(c: Int) = (c shr shift) and 255
                    val p0 = ch(c00) + (ch(c10) - ch(c00)) * fx
                    val p1 = ch(c01) + (ch(c11) - ch(c01)) * fx
                    val swapped = p0 + (p1 - p0) * fy
                    return (ch(base) + (swapped - ch(base)) * alpha).toInt().coerceIn(0, 255)
                }
                originalPixels[index] = (0xFF shl 24) or
                    (channel(16) shl 16) or (channel(8) shl 8) or channel(0)
            }
        }
        result.setPixels(originalPixels, 0, right - left, left, top, right - left, bottom - top)
        return result
    }
}
