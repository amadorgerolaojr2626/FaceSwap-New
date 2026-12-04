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
import android.widget.TextView
import java.io.File

class MainActivity : Activity() {
    private var sourceUri: Uri? = null
    private var videoUri: Uri? = null
    private var modelUri: Uri? = null
    private lateinit var sourceStatus: TextView
    private lateinit var videoStatus: TextView
    private lateinit var modelStatus: TextView
    private lateinit var resultStatus: TextView
    private lateinit var runButton: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildScreen()
    }

    private fun buildScreen() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(28, 36, 28, 28)
            setBackgroundColor(0xFF10141D.toInt())
        }
        fun text(value: String, size: Float, color: Int = 0xFFFFFFFF.toInt()) =
            TextView(this).apply { text = value; textSize = size; setTextColor(color) }

        root.addView(text("FaceSwap New", 28f), matchWrap())
        root.addView(text("Offline video face replacement", 15f, 0xFFB8C2D6.toInt()), matchWrap())

        sourceStatus = text("No source face selected", 14f, 0xFFB8C2D6.toInt())
        root.addView(sourceStatus, matchWrap())
        root.addView(Button(this).apply {
            text = "Choose source face photo"
            setOnClickListener { pick(REQUEST_SOURCE, "image/*") }
        }, matchWrap())

        videoStatus = text("No target video selected", 14f, 0xFFB8C2D6.toInt())
        root.addView(videoStatus, matchWrap())
        root.addView(Button(this).apply {
            text = "Choose target video"
            setOnClickListener { pick(REQUEST_VIDEO, "video/*") }
        }, matchWrap())

        modelStatus = text("No ONNX swap model imported", 14f, 0xFFB8C2D6.toInt())
        root.addView(modelStatus, matchWrap())
        root.addView(Button(this).apply {
            text = "Import ONNX model"
            setOnClickListener { pick(REQUEST_MODEL, "application/octet-stream") }
        }, matchWrap())

        runButton = Button(this).apply {
            text = "Check model compatibility"
            isEnabled = false
            setOnClickListener { inspectModel() }
        }
        root.addView(runButton, matchWrap())

        resultStatus = text(
            "Model compatibility check only. Face replacement is not enabled until a compatible detector, alignment and swap pipeline is verified.",
            13f, 0xFFFFD28A.toInt()
        )
        root.addView(resultStatus, matchWrap())
        root.addView(text("Selected media and imported models stay on this device.", 12f, 0xFF8E9AAF.toInt()), matchWrap())
        setContentView(root)
    }

    private fun matchWrap() = LinearLayout.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
    ).apply { bottomMargin = 18 }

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
            REQUEST_SOURCE -> {
                sourceUri = uri
                sourceStatus.text = "Source face: selected"
            }
            REQUEST_VIDEO -> {
                videoUri = uri
                videoStatus.text = "Target video: selected"
            }
            REQUEST_MODEL -> {
                modelUri = uri
                modelStatus.text = "ONNX model: selected"
            }
        }
        runButton.isEnabled = modelUri != null
    }

    private fun inspectModel() {
        val uri = modelUri ?: return
        runButton.isEnabled = false
        resultStatus.text = "Importing and inspecting model…"
        Thread {
            try {
                val modelFile = File(cacheDir, "imported_swap_model.onnx")
                contentResolver.openInputStream(uri).use { input ->
                    requireNotNull(input) { "Could not open selected model." }
                    modelFile.outputStream().use { output -> input.copyTo(output) }
                }
                require(modelFile.length() > 0L) { "The selected model file is empty." }

                val env = OrtEnvironment.getEnvironment()
                val options = OrtSession.SessionOptions()
                val session = env.createSession(modelFile.absolutePath, options)
                val inputs = session.inputInfo.entries.joinToString("\n") { (name, info) ->
                    "$name: ${info.info}"
                }
                val outputs = session.outputInfo.entries.joinToString("\n") { (name, info) ->
                    "$name: ${info.info}"
                }
                session.close()
                runOnUiThread {
                    resultStatus.text = "ONNX model loads successfully.\nInputs:\n$inputs\nOutputs:\n$outputs\n\nThis confirms the file can be opened, not that it is compatible with a face-swap pipeline."
                    runButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    resultStatus.text = "Model check failed: ${e.message ?: "Unknown error"}"
                    runButton.isEnabled = true
                }
            }
        }.start()
    }

    companion object {
        private const val REQUEST_SOURCE = 101
        private const val REQUEST_VIDEO = 102
        private const val REQUEST_MODEL = 103
    }
}
