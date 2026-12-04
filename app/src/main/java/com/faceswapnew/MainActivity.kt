package com.faceswapnew

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.os.Bundle
import android.content.Intent
import android.net.Uri
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File

class MainActivity : Activity() {
    private val modelUris = mutableMapOf<String, Uri>()
    private val modelLabels = linkedMapOf(
        "detector" to "SCRFD face detector",
        "recognizer" to "ArcFace identity model",
        "swapper" to "ReSwapper / INSwapper model"
    )
    private var emapUri: Uri? = null
    private lateinit var sourceStatus: TextView
    private lateinit var videoStatus: TextView
    private lateinit var modelStatus: TextView
    private lateinit var resultStatus: TextView
    private lateinit var inspectButton: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildScreen()
    }

    private fun buildScreen() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(28, 32, 28, 28)
            setBackgroundColor(0xFF10141D.toInt())
        }
        fun text(value: String, size: Float, color: Int = 0xFFFFFFFF.toInt()) =
            TextView(this).apply { text = value; textSize = size; setTextColor(color) }

        root.addView(text("FaceSwap New", 28f), matchWrap())
        root.addView(text("Offline video face replacement", 15f, 0xFFB8C2D6.toInt()), matchWrap())

        sourceStatus = text("Source face: not selected", 14f, 0xFFB8C2D6.toInt())
        root.addView(sourceStatus, matchWrap())
        root.addView(Button(this).apply {
            text = "Choose source face photo"
            setOnClickListener { pick(REQUEST_SOURCE, "image/*") }
        }, matchWrap())

        videoStatus = text("Target video: not selected", 14f, 0xFFB8C2D6.toInt())
        root.addView(videoStatus, matchWrap())
        root.addView(Button(this).apply {
            text = "Choose target video"
            setOnClickListener { pick(REQUEST_VIDEO, "video/*") }
        }, matchWrap())

        root.addView(text("Import the model files separately:", 16f), matchWrap())
        modelStatus = text(modelSummary(), 13f, 0xFFB8C2D6.toInt())
        root.addView(modelStatus, matchWrap())

        root.addView(Button(this).apply {
            text = "Import SCRFD detector (.onnx)"
            setOnClickListener { pick(REQUEST_DETECTOR, "application/octet-stream") }
        }, matchWrap())
        root.addView(Button(this).apply {
            text = "Import ArcFace recognizer (.onnx)"
            setOnClickListener { pick(REQUEST_RECOGNIZER, "application/octet-stream") }
        }, matchWrap())
        root.addView(Button(this).apply {
            text = "Import face swapper (.onnx)"
            setOnClickListener { pick(REQUEST_SWAPPER, "application/octet-stream") }
        }, matchWrap())
        root.addView(Button(this).apply {
            text = "Import emap.npy (if supplied with swapper)"
            setOnClickListener { pick(REQUEST_EMAP, "application/octet-stream") }
        }, matchWrap())

        inspectButton = Button(this).apply {
            text = "Inspect imported models"
            isEnabled = false
            setOnClickListener { inspectModels() }
        }
        root.addView(inspectButton, matchWrap())

        resultStatus = text(
            "No face replacement is enabled yet. This step checks the actual model files and tensor shapes before implementing inference.",
            13f, 0xFFFFD28A.toInt()
        )
        root.addView(resultStatus, matchWrap())
        root.addView(text("Media and model files are processed locally on this device.", 12f, 0xFF8E9AAF.toInt()), matchWrap())

        val scroll = ScrollView(this).apply { addView(root) }
        setContentView(scroll)
        refreshModelState()
    }

    private fun matchWrap() = LinearLayout.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
    ).apply { bottomMargin = 16 }

    private fun modelSummary(): String = modelLabels.entries.joinToString("\n") { (key, label) ->
        "$label: " + if (modelUris.containsKey(key)) "selected" else "missing"
    } + "\nemap.npy: " + if (emapUri != null) "selected" else "missing"

    private fun refreshModelState() {
        modelStatus.text = modelSummary()
        inspectButton.isEnabled = modelUris.isNotEmpty() || emapUri != null
    }

    private fun pick(code: Int, type: String) {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            this.type = type
        }
        startActivityForResult(intent, code)
    }

    @Deprecated("Deprecated Android API retained for broad device compatibility")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        when (requestCode) {
            REQUEST_SOURCE -> sourceStatus.text = "Source face photo: selected"
            REQUEST_VIDEO -> videoStatus.text = "Target video: selected"
            REQUEST_DETECTOR -> modelUris["detector"] = uri
            REQUEST_RECOGNIZER -> modelUris["recognizer"] = uri
            REQUEST_SWAPPER -> modelUris["swapper"] = uri
            REQUEST_EMAP -> emapUri = uri
        }
        refreshModelState()
    }

    private fun inspectModels() {
        inspectButton.isEnabled = false
        resultStatus.text = "Copying model files and inspecting ONNX inputs/outputs…"
        Thread {
            val report = StringBuilder()
            try {
                val directory = File(filesDir, "models").apply { mkdirs() }
                val env = OrtEnvironment.getEnvironment()
                for ((key, uri) in modelUris) {
                    val label = modelLabels[key] ?: key
                    val modelFile = File(directory, "$key.onnx")
                    contentResolver.openInputStream(uri).use { input ->
                        requireNotNull(input) { "Cannot open $label" }
                        modelFile.outputStream().use { output -> input.copyTo(output) }
                    }
                    require(modelFile.length() > 0L) { "$label is empty" }
                    val session = env.createSession(modelFile.absolutePath, OrtSession.SessionOptions())
                    report.append("\n\n$label\n")
                    report.append("Inputs:\n")
                    session.inputInfo.forEach { (name, info) -> report.append("$name: ${info.info}\n") }
                    report.append("Outputs:\n")
                    session.outputInfo.forEach { (name, info) -> report.append("$name: ${info.info}\n") }
                    session.close()
                }
                emapUri?.let { uri ->
                    val emapFile = File(directory, "emap.npy")
                    contentResolver.openInputStream(uri).use { input ->
                        requireNotNull(input) { "Cannot open emap.npy" }
                        emapFile.outputStream().use { output -> input.copyTo(output) }
                    }
                    require(emapFile.length() >= 10L) { "emap.npy is too small to be a valid NumPy file" }
                    val magic = emapFile.inputStream().use { input -> ByteArray(6).also { input.read(it) } }
                    require(magic.contentEquals(byteArrayOf(0x93.toByte(), 0x4E, 0x55, 0x4D, 0x50, 0x59))) {
                        "emap file does not have the NumPy .npy signature"
                    }
                    report.append("\n\nemap.npy copied; NumPy signature is valid. Shape and numeric compatibility still need checking.")
                }
                runOnUiThread {
                    resultStatus.text = "Model files imported successfully. ONNX metadata follows:$report\n\nThis is a compatibility inspection only; it does not perform face swapping."
                    inspectButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    resultStatus.text = "Model inspection failed: ${e.message ?: "Unknown error"}\n$report"
                    inspectButton.isEnabled = true
                }
            }
        }.start()
    }

    companion object {
        private const val REQUEST_SOURCE = 101
        private const val REQUEST_VIDEO = 102
        private const val REQUEST_DETECTOR = 103
        private const val REQUEST_RECOGNIZER = 104
        private const val REQUEST_SWAPPER = 105
        private const val REQUEST_EMAP = 106
    }
}
