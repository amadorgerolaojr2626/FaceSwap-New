package com.faceswapnew

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.os.Bundle
import android.content.Intent
import android.content.ClipData
import android.content.ClipboardManager
import android.net.Uri
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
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
    private lateinit var detectButton: Button
    private lateinit var detectVideoButton: Button
    private lateinit var copyLogsButton: Button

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
            setOnClickListener { pick(REQUEST_DETECTOR, "*/*") }
        }, matchWrap())
        root.addView(Button(this).apply {
            text = "Import ArcFace recognizer (.onnx)"
            setOnClickListener { pick(REQUEST_RECOGNIZER, "*/*") }
        }, matchWrap())
        root.addView(Button(this).apply {
            text = "Import face swapper (.onnx)"
            setOnClickListener { pick(REQUEST_SWAPPER, "*/*") }
        }, matchWrap())
        root.addView(Button(this).apply {
            text = "Import emap.npy (if supplied with swapper)"
            setOnClickListener { pick(REQUEST_EMAP, "*/*") }
        }, matchWrap())

        inspectButton = Button(this).apply {
            text = "Inspect imported models"
            isEnabled = false
            setOnClickListener { inspectModels() }
        }
        root.addView(inspectButton, matchWrap())

        detectButton = Button(this).apply {
            text = "Detect faces in source photo"
            isEnabled = false
            setOnClickListener { detectSourceFaces() }
        }
        root.addView(detectButton, matchWrap())

        detectVideoButton = Button(this).apply {
            text = "Scan faces in target video"
            isEnabled = false
            setOnClickListener { detectVideoFaces() }
        }
        root.addView(detectVideoButton, matchWrap())

        resultStatus = text(
            "Video scanning samples frames locally with SCRFD. Face replacement is not enabled yet.",
            13f, 0xFFFFD28A.toInt()
        )
        root.addView(resultStatus, matchWrap())
        copyLogsButton = Button(this).apply {
            text = "Copy logs"
            setOnClickListener {
                val logs = resultStatus.text?.toString().orEmpty()
                if (logs.isBlank()) {
                    Toast.makeText(this@MainActivity, "No logs to copy yet", Toast.LENGTH_SHORT).show()
                } else {
                    val clipboard = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
                    clipboard.setPrimaryClip(ClipData.newPlainText("FaceSwap logs", logs))
                    Toast.makeText(this@MainActivity, "Logs copied to clipboard", Toast.LENGTH_SHORT).show()
                }
            }
        }
        root.addView(copyLogsButton, matchWrap())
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
        try {
            val flags = data.flags and (Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)
            contentResolver.takePersistableUriPermission(uri, flags and Intent.FLAG_GRANT_READ_URI_PERMISSION)
        } catch (_: Exception) {
            // Some document providers do not offer persistable grants; copy immediately below instead.
        }
        when (requestCode) {
            REQUEST_SOURCE -> copyMedia(uri, "source-face") { file ->
                sourceStatus.text = "Source face photo saved locally (${file.length() / 1024} KB)"
            }
            REQUEST_VIDEO -> copyMedia(uri, "target-video") { file ->
                videoStatus.text = "Target video saved locally (${file.length() / (1024 * 1024)} MB)"
                detectVideoButton.isEnabled = File(filesDir, "models/detector.onnx").exists()
            }
            REQUEST_DETECTOR -> modelUris["detector"] = uri
            REQUEST_RECOGNIZER -> modelUris["recognizer"] = uri
            REQUEST_SWAPPER -> modelUris["swapper"] = uri
            REQUEST_EMAP -> emapUri = uri
        }
        refreshModelState()
    }

    private fun copyMedia(uri: Uri, name: String, onSaved: (File) -> Unit) {
        resultStatus.text = "Copying selected media into private app storage…"
        Thread {
            try {
                val directory = File(filesDir, "media").apply { mkdirs() }
                val file = File(directory, name)
                contentResolver.openInputStream(uri).use { input ->
                    requireNotNull(input) { "Cannot open selected media" }
                    file.outputStream().use { output -> input.copyTo(output) }
                }
                require(file.length() > 0L) { "Selected file is empty" }
                runOnUiThread {
                    onSaved(file)
                    resultStatus.text = "Media is stored locally and ready for the processing pipeline."
                }
            } catch (e: Exception) {
                runOnUiThread { resultStatus.text = "Could not save media: ${e.message ?: "Unknown error"}" }
            }
        }.start()
    }

    private fun detectSourceFaces() {
        val imageFile = File(filesDir, "media/source-face")
        val modelFile = File(filesDir, "models/detector.onnx")
        if (!imageFile.exists() || !modelFile.exists()) {
            resultStatus.text = "Select a source face photo and import SCRFD, then inspect models first."
            return
        }
        detectButton.isEnabled = false
        resultStatus.text = "Running SCRFD face detection locally…"
        Thread {
            try {
                val bitmap = BitmapFactory.decodeFile(imageFile.absolutePath)
                    ?: throw IllegalArgumentException("Could not decode the selected source photo")
                val faces = ScrfdDetector(OrtEnvironment.getEnvironment(), modelFile.absolutePath).use {
                    it.detect(bitmap)
                }
                bitmap.recycle()
                runOnUiThread {
                    resultStatus.text = if (faces.isEmpty()) {
                        "SCRFD ran successfully, but no face passed the detection threshold. Try a clear, front-facing photo."
                    } else {
                        "SCRFD detected ${faces.size} face(s) in the source photo.\n" +
                            faces.take(5).mapIndexed { index, face ->
                                "Face ${index + 1}: confidence ${"%.2f".format(face.score)}; " +
                                    "box [${face.left.toInt()}, ${face.top.toInt()}, ${face.right.toInt()}, ${face.bottom.toInt()}]"
                            }.joinToString("\n") +
                            "\n\nFace detection is now running. Face alignment, ArcFace embedding, and swapping are still next."
                    }
                    detectButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    resultStatus.text = "SCRFD detection failed: ${e.message ?: "Unknown error"}"
                    detectButton.isEnabled = true
                }
            }
        }.start()
    }


    // Samples the target video at one-second intervals and runs SCRFD on each frame.
    // This is frame detection only; temporal face tracking is a later stage.
    private fun detectVideoFaces() {
        val videoFile = File(filesDir, "media/target-video")
        val modelFile = File(filesDir, "models/detector.onnx")
        if (!videoFile.exists() || !modelFile.exists()) {
            resultStatus.text = "Choose a target video and import the SCRFD detector first."
            return
        }
        detectVideoButton.isEnabled = false
        resultStatus.text = "Scanning target video frames with SCRFD…"
        Thread {
            val retriever = MediaMetadataRetriever()
            var scanned = 0
            var framesWithFaces = 0
            var totalFaces = 0
            val samples = mutableListOf<String>()
            try {
                retriever.setDataSource(videoFile.absolutePath)
                val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: throw IllegalArgumentException("Could not read video duration")
                require(durationMs > 0L) { "Video duration is zero" }
                val detector = ScrfdDetector(OrtEnvironment.getEnvironment(), modelFile.absolutePath)
                try {
                    var timeMs = 0L
                    while (timeMs < durationMs && scanned < 60) {
                        val frame = retriever.getFrameAtTime(timeMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                        if (frame != null) {
                            try {
                                val faces = detector.detect(frame)
                                scanned++
                                if (faces.isNotEmpty()) {
                                    framesWithFaces++
                                    totalFaces += faces.size
                                    samples += "At ${timeMs / 1000}s: ${faces.size} face(s)"
                                }
                            } finally {
                                frame.recycle()
                            }
                        }
                        timeMs += 1000L
                    }
                } finally {
                    detector.close()
                }
                runOnUiThread {
                    resultStatus.text = if (scanned == 0) {
                        "No video frames could be decoded."
                    } else if (totalFaces == 0) {
                        "Scanned $scanned video frames; SCRFD found no faces. Tracking and swapping are not implemented yet."
                    } else {
                        "Video scan complete. Frames scanned: $scanned (maximum 60). Frames containing faces: $framesWithFaces. Total detections: $totalFaces.\n" +
                            samples.take(12).joinToString("\n") +
                            "\n\nThis is frame-by-frame detection only. Face tracking and face replacement are still next."
                    }
                    detectVideoButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    resultStatus.text = "Video face scan failed: ${e.message ?: "Unknown error"}"
                    detectVideoButton.isEnabled = true
                }
            } finally {
                retriever.release()
            }
        }.start()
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
                    try {
                        report.append("\n\n$label (${modelFile.length() / (1024 * 1024)} MB)\n")
                        report.append("Inputs:\n")
                        session.inputInfo.forEach { (name, info) -> report.append("$name: ${info.info}\n") }
                        report.append("Outputs:\n")
                        session.outputInfo.forEach { (name, info) -> report.append("$name: ${info.info}\n") }
                        if (key == "detector") {
                            report.append(ScrfdModelContract.inspect(session.inputInfo, session.outputInfo))
                        }
                    } finally {
                        session.close()
                    }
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
                    resultStatus.text = "Model files imported. Copy this report back so the correct inference pipeline can be implemented:\n$report\n\nMetadata inspection only; face swapping is not enabled yet."
                    inspectButton.isEnabled = true
                    detectButton.isEnabled = File(filesDir, "models/detector.onnx").exists() && File(filesDir, "media/source-face").exists()
                    detectVideoButton.isEnabled = File(filesDir, "models/detector.onnx").exists() && File(filesDir, "media/target-video").exists()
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
