package com.faceswapnew

import android.graphics.Bitmap
import kotlin.math.abs

/** Five-point similarity alignment using the standard InsightFace ArcFace landmark template. */
object FaceAligner {
    private val reference112 = arrayOf(
        38.2946f to 51.6963f,
        73.5318f to 51.5014f,
        56.0252f to 71.7366f,
        41.5493f to 92.3655f,
        70.7299f to 92.2041f
    )

    fun align(bitmap: Bitmap, landmarks: List<Pair<Float, Float>>, size: Int): Bitmap {
        require(size == 112 || size == 128) { "Supported aligned face sizes are 112 and 128" }
        require(landmarks.size == 5) { "SCRFD must provide all five facial landmarks" }
        val scale = size / 112f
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
        val determinant = a * a + b * b
        require(determinant > 1e-10f && abs(determinant).isFinite()) {
            "Could not calculate a stable face alignment transform"
        }

        val pixels = IntArray(size * size)
        for (y in 0 until size) {
            for (x in 0 until size) {
                val u = x - tx
                val v = y - ty
                val sx = (a * u + b * v) / determinant
                val sy = (-b * u + a * v) / determinant
                pixels[y * size + x] = sampleBilinear(bitmap, sx, sy)
            }
        }
        return Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888).apply {
            setPixels(pixels, 0, size, 0, 0, size, size)
        }
    }

    private fun sampleBilinear(bitmap: Bitmap, x: Float, y: Float): Int {
        val px = x.coerceIn(0f, (bitmap.width - 1).toFloat())
        val py = y.coerceIn(0f, (bitmap.height - 1).toFloat())
        val x0 = px.toInt()
        val y0 = py.toInt()
        val x1 = (x0 + 1).coerceAtMost(bitmap.width - 1)
        val y1 = (y0 + 1).coerceAtMost(bitmap.height - 1)
        val fx = px - x0
        val fy = py - y0
        val c00 = bitmap.getPixel(x0, y0)
        val c10 = bitmap.getPixel(x1, y0)
        val c01 = bitmap.getPixel(x0, y1)
        val c11 = bitmap.getPixel(x1, y1)
        fun channel(shift: Int): Int {
            val p00 = (c00 shr shift) and 255
            val p10 = (c10 shr shift) and 255
            val p01 = (c01 shr shift) and 255
            val p11 = (c11 shr shift) and 255
            val top = p00 + (p10 - p00) * fx
            val bottom = p01 + (p11 - p01) * fx
            return (top + (bottom - top) * fy).toInt().coerceIn(0, 255)
        }
        return (channel(24) shl 24) or (channel(16) shl 16) or
            (channel(8) shl 8) or channel(0)
    }
}
