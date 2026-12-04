package com.faceswapnew

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.sqrt

/**
 * Core InsightFace-style ArcFace -> emap -> INSwapper inference.
 * Input bitmaps must already be aligned using the five SCRFD landmarks.
 * This class intentionally does not claim to perform video tracking or paste-back.
 */
class FaceSwapInference(
    private val env: OrtEnvironment,
    recognizerPath: String,
    swapperPath: String,
    emapPath: String
) : AutoCloseable {
    private val recognizer = env.createSession(recognizerPath, OrtSession.SessionOptions())
    private val swapper = env.createSession(swapperPath, OrtSession.SessionOptions())
    private val emap = NpyMatrix512.load(File(emapPath))

    private val arcInput = recognizer.inputNames.firstOrNull()
        ?: error("ArcFace model has no input")
    private val arcOutput = recognizer.outputNames.firstOrNull()
        ?: error("ArcFace model has no output")
    private val swapTargetInput = swapper.inputNames.firstOrNull { it == "target" }
        ?: error("INSwapper target input is missing")
    private val swapSourceInput = swapper.inputNames.firstOrNull { it == "source" }
        ?: error("INSwapper source input is missing")
    private val swapOutput = swapper.outputNames.firstOrNull()
        ?: error("INSwapper output is missing")

    init {
        require(recognizer.inputInfo.size == 1) { "ArcFace must have exactly one input" }
        require(recognizer.outputInfo.size >= 1) { "ArcFace must have an output" }
        require(swapper.inputInfo.size == 2) { "INSwapper must have target and source inputs" }
        require(recognizer.inputInfo[arcInput]!!.info.toString().contains("112")) {
            "ArcFace input is not the expected 112x112 tensor"
        }
        require(swapper.inputInfo[swapTargetInput]!!.info.toString().contains("128")) {
            "INSwapper target input is not the expected 128x128 tensor"
        }
    }

    /** aligned112: RGB/BGR choice is controlled by the model export; InsightFace ArcFace uses RGB. */
    fun createIdentity(aligned112: Bitmap): FloatArray {
        require(aligned112.width == 112 && aligned112.height == 112) {
            "ArcFace requires an aligned 112x112 face"
        }
        val input = imageTensorData(aligned112, 112, normalizeArcFace = true)
        val tensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(input), longArrayOf(1, 3, 112, 112)
        )
        try {
            recognizer.run(mapOf(arcInput to tensor)).use { result ->
                val out = result.get(arcOutput).orElseThrow() as OnnxTensor
                val raw = FloatArray(512)
                val buffer = out.floatBuffer.duplicate().apply { rewind() }
                require(buffer.remaining() >= 512) { "ArcFace output contains fewer than 512 values" }
                for (i in raw.indices) raw[i] = buffer.get()
                val norm = sqrt(raw.sumOf { (it * it).toDouble() }).toFloat()
                require(norm > 1e-12f && norm.isFinite()) { "ArcFace produced an invalid identity vector" }
                val normalized = FloatArray(512) { raw[it] / norm }
                return emap.transform(normalized).also { mapped ->
                    val mappedNorm = sqrt(mapped.sumOf { (it * it).toDouble() }).toFloat()
                    require(mappedNorm > 1e-12f && mappedNorm.isFinite()) {
                        "emap produced an invalid identity vector"
                    }
                    for (i in mapped.indices) mapped[i] /= mappedNorm
                }
            }
        } finally {
            tensor.close()
        }
    }

    /** aligned128: aligned target face. Returns a 128x128 RGB bitmap from INSwapper. */
    fun swapAligned(aligned128: Bitmap, identity: FloatArray): Bitmap {
        require(aligned128.width == 128 && aligned128.height == 128) {
            "INSwapper requires an aligned 128x128 target face"
        }
        require(identity.size == 512) { "INSwapper source identity must contain 512 values" }
        val targetData = imageTensorData(aligned128, 128, normalizeArcFace = false)
        val targetTensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(targetData), longArrayOf(1, 3, 128, 128)
        )
        val sourceTensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(identity), longArrayOf(1, 512)
        )
        try {
            swapper.run(mapOf(
                swapTargetInput to targetTensor,
                swapSourceInput to sourceTensor
            )).use { result ->
                val output = result.get(swapOutput).orElseThrow() as OnnxTensor
                val values = FloatArray(3 * 128 * 128)
                val buffer = output.floatBuffer.duplicate().apply { rewind() }
                require(buffer.remaining() >= values.size) {
                    "INSwapper output has fewer than 3x128x128 values"
                }
                for (i in values.indices) values[i] = buffer.get()
                return tensorToBitmap(values, 128)
            }
        } finally {
            targetTensor.close()
            sourceTensor.close()
        }
    }

    private fun imageTensorData(bitmap: Bitmap, size: Int, normalizeArcFace: Boolean): FloatArray {
        val scaled = if (bitmap.width == size && bitmap.height == size) bitmap
            else Bitmap.createScaledBitmap(bitmap, size, size, true)
        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        if (scaled !== bitmap) scaled.recycle()
        val plane = size * size
        val data = FloatArray(3 * plane)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = ((p shr 16) and 255).toFloat()
            val g = ((p shr 8) and 255).toFloat()
            val b = (p and 255).toFloat()
            if (normalizeArcFace) {
                data[i] = (r - 127.5f) / 127.5f
                data[plane + i] = (g - 127.5f) / 127.5f
                data[2 * plane + i] = (b - 127.5f) / 127.5f
            } else {
                data[i] = r / 255f
                data[plane + i] = g / 255f
                data[2 * plane + i] = b / 255f
            }
        }
        return data
    }

    private fun tensorToBitmap(values: FloatArray, size: Int): Bitmap {
        val plane = size * size
        val pixels = IntArray(plane)
        for (i in 0 until plane) {
            // InsightFace INSwapper exports RGB output in [0,1].
            val r = (values[i] * 255f).toInt().coerceIn(0, 255)
            val g = (values[plane + i] * 255f).toInt().coerceIn(0, 255)
            val b = (values[2 * plane + i] * 255f).toInt().coerceIn(0, 255)
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888).apply {
            setPixels(pixels, 0, size, 0, 0, size, size)
        }
    }

    override fun close() {
        recognizer.close()
        swapper.close()
    }
}

/** Strict reader for the InsightFace emap NumPy matrix. */
private class NpyMatrix512 private constructor(private val values: FloatArray) {
    fun transform(vector: FloatArray): FloatArray {
        require(vector.size == 512)
        val out = FloatArray(512)
        // InsightFace applies a row-vector embedding multiplied by emap.
        for (row in 0 until 512) {
            var sum = 0.0
            val offset = row * 512
            for (col in 0 until 512) sum += vector[col].toDouble() * values[offset + col]
            out[row] = sum.toFloat()
        }
        return out
    }

    companion object {
        fun load(file: File): NpyMatrix512 {
            require(file.isFile && file.length() >= 128L) { "emap.npy is missing or truncated" }
            val bytes = file.readBytes()
            val magic = byteArrayOf(0x93.toByte(), 0x4E, 0x55, 0x4D, 0x50, 0x59)
            require(bytes.copyOfRange(0, 6).contentEquals(magic)) { "Invalid NumPy file signature" }
            val major = bytes[6].toInt() and 255
            val minor = bytes[7].toInt() and 255
            val headerLength: Int
            val headerStart: Int
            when (major) {
                1 -> {
                    headerLength = (bytes[8].toInt() and 255) or
                        ((bytes[9].toInt() and 255) shl 8)
                    headerStart = 10
                }
                2, 3 -> {
                    require(bytes.size >= 12) { "Truncated NumPy v2/v3 header" }
                    headerLength = ByteBuffer.wrap(bytes, 8, 4).order(ByteOrder.LITTLE_ENDIAN).int
                    headerStart = 12
                }
                else -> error("Unsupported NumPy format version $major.$minor")
            }
            require(headerLength > 0 && headerStart + headerLength <= bytes.size) {
                "Invalid NumPy header length"
            }
            val header = String(bytes, headerStart, headerLength, Charsets.US_ASCII)
            require(header.contains("'fortran_order': False") ||
                header.contains("\"fortran_order\": False")) {
                "emap.npy must be C-order (row-major)"
            }
            require(Regex("['\"]descr['\"]\\s*:\\s*['\"]<f4['\"]").containsMatchIn(header) ||
                Regex("['\"]descr['\"]\\s*:\\s*['\"]=f4['\"]").containsMatchIn(header)) {
                "emap.npy must contain little-endian float32 values"
            }
            val shapeMatch = Regex("['\"]shape['\"]\\s*:\\s*\\(\\s*512\\s*,\\s*512\\s*\\)")
                .containsMatchIn(header)
            require(shapeMatch) { "emap.npy shape must be exactly (512, 512); header: $header" }
            val dataStart = headerStart + headerLength
            val expectedBytes = 512 * 512 * 4
            require(bytes.size - dataStart == expectedBytes) {
                "emap.npy data length does not match a 512x512 float32 matrix"
            }
            val buffer = ByteBuffer.wrap(bytes, dataStart, expectedBytes).order(ByteOrder.LITTLE_ENDIAN)
            val matrix = FloatArray(512 * 512)
            for (i in matrix.indices) {
                val value = buffer.float
                require(value.isFinite()) { "emap.npy contains a non-finite value at index $i" }
                matrix[i] = value
            }
            return NpyMatrix512(matrix)
        }
    }
}
