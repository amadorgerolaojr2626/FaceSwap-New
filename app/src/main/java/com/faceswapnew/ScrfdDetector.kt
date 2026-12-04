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

data class ScrfdFace(val left: Float, val top: Float, val right: Float, val bottom: Float, val score: Float)

class ScrfdDetector(private val env: OrtEnvironment, modelPath: String) : AutoCloseable {
    private val session: OrtSession = env.createSession(modelPath, OrtSession.SessionOptions())
    private val inputName = session.inputInfo.keys.first()
    private val inputSize = 640
    private val threshold = 0.50f

    fun detect(bitmap: Bitmap): List<ScrfdFace> {
        val scale = min(inputSize.toFloat() / bitmap.width, inputSize.toFloat() / bitmap.height)
        val resizedW = max(1, (bitmap.width * scale).toInt())
        val resizedH = max(1, (bitmap.height * scale).toInt())
        val resized = Bitmap.createScaledBitmap(bitmap, resizedW, resizedH, true)
        val pixels = IntArray(resizedW * resizedH)
        resized.getPixels(pixels, 0, resizedW, 0, 0, resizedW, resizedH)
        if (resized !== bitmap) resized.recycle()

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
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()))
        try {
            session.run(mapOf(inputName to tensor)).use { result ->
                val outputs = session.outputInfo
                val faces = mutableListOf<ScrfdFace>()
                for (stride in intArrayOf(8, 16, 32)) {
                    val count = (inputSize / stride) * (inputSize / stride) * 2
                    val scoreName = outputs.entries.firstOrNull { shape(it.value) == longArrayOf(count.toLong(), 1) }?.key ?: continue
                    val boxName = outputs.entries.firstOrNull { shape(it.value) == longArrayOf(count.toLong(), 4) }?.key ?: continue
                    val scoreTensor = result.get(scoreName).get() as OnnxTensor
                    val boxTensor = result.get(boxName).get() as OnnxTensor
                    val scores = scoreTensor.floatBuffer
                    val boxes = boxTensor.floatBuffer
                    val grid = inputSize / stride
                    for (gy in 0 until grid) {
                        for (gx in 0 until grid) {
                            for (anchor in 0..1) {
                                val i = (gy * grid + gx) * 2 + anchor
                                val score = scores.get(i)
                                if (score < threshold) continue
                                val cx = gx * stride.toFloat()
                                val cy = gy * stride.toFloat()
                                val base = i * 4
                                val left = (cx - boxes.get(base) * stride) / scale
                                val top = (cy - boxes.get(base + 1) * stride) / scale
                                val right = (cx + boxes.get(base + 2) * stride) / scale
                                val bottom = (cy + boxes.get(base + 3) * stride) / scale
                                faces += ScrfdFace(
                                    left.coerceIn(0f, bitmap.width.toFloat()),
                                    top.coerceIn(0f, bitmap.height.toFloat()),
                                    right.coerceIn(0f, bitmap.width.toFloat()),
                                    bottom.coerceIn(0f, bitmap.height.toFloat()),
                                    score
                                )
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

    private fun shape(node: NodeInfo): LongArray? =
        (node.info as? TensorInfo)?.shape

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
