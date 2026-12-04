package com.faceswapnew

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.NodeInfo
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

data class ScrfdFace(
    val left: Float, val top: Float, val right: Float, val bottom: Float, val score: Float,
    val landmarks: List<Pair<Float, Float>> = emptyList()
)

class ScrfdDetector(private val env: OrtEnvironment, modelPath: String) : AutoCloseable {
    private val session: OrtSession = env.createSession(modelPath, OrtSession.SessionOptions())
    private val inputName = session.inputInfo.keys.first()
    private val inputSize = 640
    private val threshold = 0.35f

    private data class OutputSpec(val name: String, val count: Int, val channels: Int)

    private fun outputSpec(name: String, node: NodeInfo): OutputSpec? {
        val shape = (node.info as? TensorInfo)?.shape ?: return null
        if (shape.isEmpty() || shape.any { it <= 0L }) return null
        // SCRFD exports commonly encode confidence tensors as [1, N]
        // while box tensors are [1, N, 4]. Treat [1, N] as N one-channel scores.
        // The previous parser treated N as the channel count and silently discarded
        // every confidence tensor in this common layout.
        if (shape.size == 2 && shape[0] == 1L && shape[1] > 0L) {
            return OutputSpec(name, shape[1].toInt(), 1)
        }
        val channels = shape.last().toInt()
        if (channels !in intArrayOf(1, 4, 10)) return null
        val elements = shape.fold(1L) { a, b -> a * b }
        if (elements % channels != 0L) return null
        val count = (elements / channels).toInt()
        return OutputSpec(name, count, channels)
    }

    fun detect(bitmap: Bitmap): List<ScrfdFace> {
        val scale = min(inputSize.toFloat() / bitmap.width, inputSize.toFloat() / bitmap.height)
        val resizedW = max(1, (bitmap.width * scale).toInt())
        val resizedH = max(1, (bitmap.height * scale).toInt())
        val resized = Bitmap.createScaledBitmap(bitmap, resizedW, resizedH, true)
        val pixels = IntArray(resizedW * resizedH)
        resized.getPixels(pixels, 0, resizedW, 0, 0, resizedW, resizedH)
        if (resized !== bitmap) resized.recycle()

        // SCRFD/InsightFace preprocessing: RGB planes, normalized around 127.5.
        // Letterbox padding is placed at the top-left; the inverse mapping below
        // uses the same scale and therefore maps boxes back to the original frame.
        val input = FloatArray(3 * inputSize * inputSize)
        val plane = inputSize * inputSize
        for (y in 0 until resizedH) {
            for (x in 0 until resizedW) {
                val color = pixels[y * resizedW + x]
                val index = y * inputSize + x
                input[index] = (((color shr 16) and 255) - 127.5f) / 128f
                input[plane + index] = (((color shr 8) and 255) - 127.5f) / 128f
                input[2 * plane + index] = ((color and 255) - 127.5f) / 128f
            }
        }

        val tensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(input),
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        )
        try {
            session.run(mapOf(inputName to tensor)).use { result ->
                val specs = session.outputInfo.mapNotNull { (name, node) -> outputSpec(name, node) }
                val faces = mutableListOf<ScrfdFace>()
                for (stride in intArrayOf(8, 16, 32)) {
                    val grid = inputSize / stride
                    val count = grid * grid * 2
                    val scoreSpec = specs.firstOrNull { it.count == count && it.channels == 1 } ?: continue
                    val boxSpec = specs.firstOrNull { it.count == count && it.channels == 4 } ?: continue
                    val landmarkSpec = specs.firstOrNull { it.count == count && it.channels == 10 }
                    val scoreTensor = result.get(scoreSpec.name).get() as OnnxTensor
                    val boxTensor = result.get(boxSpec.name).get() as OnnxTensor
                    val landmarkTensor = landmarkSpec?.let { result.get(it.name).get() as OnnxTensor }
                    val scores = scoreTensor.floatBuffer.duplicate().apply { rewind() }
                    val boxes = boxTensor.floatBuffer.duplicate().apply { rewind() }
                    val landmarkValues = landmarkTensor?.floatBuffer?.duplicate()?.apply { rewind() }

                    for (gy in 0 until grid) {
                        for (gx in 0 until grid) {
                            for (anchor in 0..1) {
                                val i = (gy * grid + gx) * 2 + anchor
                                if (i >= scores.limit() || i * 4 + 3 >= boxes.limit()) continue
                                val score = scores.get(i)
                                if (!score.isFinite() || score < threshold) continue

                                val cx = gx * stride.toFloat()
                                val cy = gy * stride.toFloat()
                                val base = i * 4
                                val left = (cx - boxes.get(base) * stride) / scale
                                val top = (cy - boxes.get(base + 1) * stride) / scale
                                val right = (cx + boxes.get(base + 2) * stride) / scale
                                val bottom = (cy + boxes.get(base + 3) * stride) / scale
                                if (!left.isFinite() || !top.isFinite() ||
                                    !right.isFinite() || !bottom.isFinite()) continue
                                val l = left.coerceIn(0f, bitmap.width.toFloat())
                                val t = top.coerceIn(0f, bitmap.height.toFloat())
                                val r = right.coerceIn(0f, bitmap.width.toFloat())
                                val b = bottom.coerceIn(0f, bitmap.height.toFloat())
                                if (r > l && b > t) {
                                    val points = mutableListOf<Pair<Float, Float>>()
                                    if (landmarkValues != null && i * 10 + 9 < landmarkValues.limit()) {
                                        for (point in 0 until 5) {
                                            val px = (cx + landmarkValues.get(i * 10 + point * 2) * stride) / scale
                                            val py = (cy + landmarkValues.get(i * 10 + point * 2 + 1) * stride) / scale
                                            if (px.isFinite() && py.isFinite()) {
                                                points += px.coerceIn(0f, bitmap.width.toFloat()) to
                                                    py.coerceIn(0f, bitmap.height.toFloat())
                                            }
                                        }
                                    }
                                    faces += ScrfdFace(l, t, r, b, score, points)
                                }
                            }
                        }
                    }
                }
                return nms(faces)
            }
        } finally {
            tensor.close()
        }
    }

    private fun nms(input: List<ScrfdFace>): List<ScrfdFace> {
        val sorted = input.sortedByDescending { it.score }
        val kept = mutableListOf<ScrfdFace>()
        for (face in sorted) {
            if (kept.none { iou(it, face) > 0.40f }) kept += face
            if (kept.size >= 50) break
        }
        return kept
    }

    private fun iou(a: ScrfdFace, b: ScrfdFace): Float {
        val w = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val h = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val intersection = w * h
        val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)
        val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
        val union = areaA + areaB - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    override fun close() = session.close()
}
