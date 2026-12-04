package com.faceswapnew

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.os.Bundle
import android.content.Intent
import android.content.ContentValues
import android.os.Environment
import android.provider.MediaStore
import android.content.ClipData
import android.content.ClipboardManager
import android.net.Uri
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.ImageView
import android.widget.HorizontalScrollView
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
    private lateinit var trackFaceButton: Button
    private lateinit var swapPreviewButton: Button
    private lateinit var exportVideoButton: Button
    private lateinit var swapPreview: ImageView
    private var sourceFaceDetections: List<ScrfdFace> = emptyList()
    private lateinit var faceChoiceStatus: TextView
    private lateinit var faceChoicesContainer: LinearLayout
    private var selectedFaceIndex: Int = -1
    private val faceChoiceBitmaps = mutableListOf<Bitmap>()
    private var firstFaceDetections: List<ScrfdFace> = emptyList()
    private var firstFaceFrameTimeMs: Long = 0L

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

        faceChoiceStatus = text("Target face: scan the video to choose a person", 14f, 0xFFB8C2D6.toInt())
        root.addView(faceChoiceStatus, matchWrap())
        val faceScroll = HorizontalScrollView(this)
        faceChoicesContainer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        faceScroll.addView(faceChoicesContainer)
        root.addView(faceScroll, matchWrap())
        trackFaceButton = Button(this).apply {
            text = "Track selected person through video"
            isEnabled = false
            setOnClickListener { trackSelectedPerson() }
        }
        root.addView(trackFaceButton, matchWrap())

        swapPreviewButton = Button(this).apply {
            text = "Run AI face-swap preview"
            isEnabled = true
            setOnClickListener { runSwapPreview() }
        }
        root.addView(swapPreviewButton, matchWrap())
        exportVideoButton = Button(this).apply {
            text = "Process full video and export MP4"
            isEnabled = true
            setOnClickListener { exportSwappedVideo() }
        }
        root.addView(exportVideoButton, matchWrap())
        swapPreview = ImageView(this).apply {
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(0xFF202938.toInt())
        }
        root.addView(swapPreview, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 560
        ).apply { bottomMargin = 16 })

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
                    sourceFaceDetections = faces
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


    // Samples the target video and builds selectable face thumbnails from the first frame
    // containing faces. Selection is a UI choice; temporal identity tracking is still required.
    private fun detectVideoFaces() {
        val videoFile = File(filesDir, "media/target-video")
        val modelFile = File(filesDir, "models/detector.onnx")
        if (!videoFile.exists() || !modelFile.exists()) {
            resultStatus.text = "Choose a target video and import the SCRFD detector first."
            return
        }
        detectVideoButton.isEnabled = false
        selectedFaceIndex = -1
        firstFaceDetections = emptyList()
        trackFaceButton.isEnabled = false
        faceChoiceStatus.text = "Scanning…"
        faceChoicesContainer.removeAllViews()
        faceChoiceBitmaps.forEach { if (!it.isRecycled) it.recycle() }
        faceChoiceBitmaps.clear()
        resultStatus.text = "Scanning target video frames with SCRFD…"
        Thread {
            val retriever = MediaMetadataRetriever()
            var scanned = 0
            var framesWithFaces = 0
            var totalFaces = 0
            val samples = mutableListOf<String>()
            val firstFaceCrops = mutableListOf<Bitmap>()
            var firstFrameFaces: List<ScrfdFace> = emptyList()
            var firstFrameTimeMs = 0L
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
                                    if (firstFaceCrops.isEmpty()) {
                                        firstFrameFaces = faces
                                        firstFrameTimeMs = timeMs
                                        faces.take(12).forEach { face ->
                                            val left = face.left.toInt().coerceIn(0, frame.width - 1)
                                            val top = face.top.toInt().coerceIn(0, frame.height - 1)
                                            val right = face.right.toInt().coerceIn(left + 1, frame.width)
                                            val bottom = face.bottom.toInt().coerceIn(top + 1, frame.height)
                                            val padX = ((right - left) * 0.18f).toInt()
                                            val padY = ((bottom - top) * 0.18f).toInt()
                                            val cropLeft = (left - padX).coerceAtLeast(0)
                                            val cropTop = (top - padY).coerceAtLeast(0)
                                            val cropRight = (right + padX).coerceAtMost(frame.width)
                                            val cropBottom = (bottom + padY).coerceAtMost(frame.height)
                                            firstFaceCrops += Bitmap.createBitmap(
                                                frame, cropLeft, cropTop,
                                                cropRight - cropLeft, cropBottom - cropTop
                                            )
                                        }
                                    }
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
                    faceChoiceBitmaps.addAll(firstFaceCrops)
                    firstFaceDetections = firstFrameFaces
                    firstFaceFrameTimeMs = firstFrameTimeMs
                    faceChoicesContainer.removeAllViews()
                    faceChoiceBitmaps.forEachIndexed { index, bitmap ->
                        val item = LinearLayout(this).apply {
                            orientation = LinearLayout.VERTICAL
                            gravity = Gravity.CENTER
                            setPadding(8, 8, 8, 8)
                            setBackgroundColor(if (index == selectedFaceIndex) 0xFF315B8A.toInt() else 0xFF202938.toInt())
                        }
                        val preview = ImageView(this).apply {
                            setImageBitmap(bitmap)
                            scaleType = ImageView.ScaleType.CENTER_CROP
                        }
                        item.addView(preview, LinearLayout.LayoutParams(112, 112))
                        item.addView(TextView(this).apply {
                            text = "Face ${index + 1}"
                            textSize = 14f
                            setTextColor(0xFFFFFFFF.toInt())
                            gravity = Gravity.CENTER
                        }, LinearLayout.LayoutParams(112, ViewGroup.LayoutParams.WRAP_CONTENT))
                        item.setOnClickListener {
                            selectedFaceIndex = index
                            for (i in 0 until faceChoicesContainer.childCount) {
                                faceChoicesContainer.getChildAt(i).setBackgroundColor(
                                    if (i == index) 0xFF315B8A.toInt() else 0xFF202938.toInt()
                                )
                            }
                            faceChoiceStatus.text = "Selected target: Face ${index + 1}"
                            trackFaceButton.isEnabled = true
                            resultStatus.text = "Target Face ${index + 1} selected from the first detected video frame. Tracking this same person across the video is the next processing step."
                        }
                        faceChoicesContainer.addView(item, LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT
                        ).apply { rightMargin = 12 })
                    }
                    faceChoiceStatus.text = if (faceChoiceBitmaps.isEmpty()) {
                        "No selectable faces found. Try another video or a clearer frame."
                    } else {
                        "Choose the person to swap: tap a face below"
                    }
                    resultStatus.text = if (scanned == 0) {
                        "No video frames could be decoded."
                    } else if (totalFaces == 0) {
                        "Scanned $scanned video frames; SCRFD found no faces."
                    } else {
                        "Video scan complete. Frames scanned: $scanned (maximum 60). Frames containing faces: $framesWithFaces. Total detections: $totalFaces.\n" +
                            samples.take(12).joinToString("\n") +
                            "\n\nChoose a face thumbnail above. Selection is saved for the next tracking/swapping stage; tracking and replacement are not implemented yet."
                    }
                    detectVideoButton.isEnabled = true
                }
            } catch (e: Exception) {
                firstFaceCrops.forEach { if (!it.isRecycled) it.recycle() }
                runOnUiThread {
                    resultStatus.text = "Video face scan failed: ${e.message ?: "Unknown error"}"
                    faceChoiceStatus.text = "Face selection unavailable until a successful scan."
                    detectVideoButton.isEnabled = true
                }
            } finally {
                retriever.release()
            }
        }.start()
    }


    /**
     * Tracks the selected face from the first face-containing sample through later
     * video samples using bounding-box overlap, center displacement and scale change.
     * This is a lightweight geometric tracker; ArcFace identity matching is a later stage.
     */
    private fun trackSelectedPerson() {
        val videoFile = File(filesDir, "media/target-video")
        val modelFile = File(filesDir, "models/detector.onnx")
        val seed = firstFaceDetections.getOrNull(selectedFaceIndex)
        if (!videoFile.exists() || !modelFile.exists()) {
            resultStatus.text = "Scan the video and select a face before tracking."
            return
        }
        val seedFace = seed ?: run {
            resultStatus.text = "Scan the video and select a face before tracking."
            return
        }
        trackFaceButton.isEnabled = false
        resultStatus.text = "Tracking selected person across video samples…"
        Thread {
            val retriever = MediaMetadataRetriever()
            val log = mutableListOf<String>()
            var sampled = 0
            var matched = 0
            var missed = 0
            var lastFace: ScrfdFace = seedFace
            try {
                retriever.setDataSource(videoFile.absolutePath)
                val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: throw IllegalArgumentException("Could not read video duration")
                val detector = ScrfdDetector(OrtEnvironment.getEnvironment(), modelFile.absolutePath)
                try {
                    var timeMs = firstFaceFrameTimeMs + 1000L
                    while (timeMs < durationMs && sampled < 600) {
                        val frame = retriever.getFrameAtTime(timeMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                        if (frame != null) {
                            try {
                                sampled++
                                val faces = detector.detect(frame)
                                val candidate = faces.minByOrNull { trackingCost(lastFace, it, frame.width, frame.height) }
                                if (candidate != null &&
                                    trackingCost(lastFace, candidate, frame.width, frame.height) < 0.62f
                                ) {
                                    lastFace = candidate
                                    matched++
                                    log += "${timeMs / 1000}s: tracked (confidence ${"%.2f".format(candidate.score)})"
                                } else {
                                    missed++
                                    log += "${timeMs / 1000}s: target not confidently matched"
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
                    resultStatus.text = "Tracking scan finished for Face ${selectedFaceIndex + 1}. Samples checked: $sampled; matched: $matched; missed: $missed.\n" +
                        log.take(80).joinToString("\n") +
                        "\n\nThis is geometric tracking only. It does not perform face replacement; ArcFace identity matching and the INSwapper inference pipeline are still required."
                    faceChoiceStatus.text = "Selected Face ${selectedFaceIndex + 1} — tracking pass complete"
                    trackFaceButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    resultStatus.text = "Face tracking failed: ${e.message ?: "Unknown error"}"
                    trackFaceButton.isEnabled = true
                }
            } finally {
                retriever.release()
            }
        }.start()
    }

    private fun runSwapPreview() {
        val sourceFile = File(filesDir, "media/source-face")
        val videoFile = File(filesDir, "media/target-video")
        val models = File(filesDir, "models")
        val recognizerFile = File(models, "recognizer.onnx")
        val swapperFile = File(models, "swapper.onnx")
        val emapFile = File(models, "emap.npy")
        val sourceFace = sourceFaceDetections.firstOrNull()
        val targetFace = firstFaceDetections.getOrNull(selectedFaceIndex)
        if (!sourceFile.exists() || !videoFile.exists()) {
            resultStatus.text = "Choose the source photo and target video first."
            return
        }
        if (sourceFace == null || sourceFace.landmarks.size != 5) {
            resultStatus.text = "First tap 'Detect faces in source photo'. The source face needs five SCRFD landmarks."
            return
        }
        if (targetFace == null || targetFace.landmarks.size != 5) {
            resultStatus.text = "Scan the target video and select a face with five SCRFD landmarks first."
            return
        }
        if (!recognizerFile.exists() || !swapperFile.exists() || !emapFile.exists()) {
            resultStatus.text = "Import ArcFace, INSwapper and emap.npy, then tap 'Inspect imported models'."
            return
        }
        swapPreviewButton.isEnabled = false
        resultStatus.text = "Running ArcFace identity extraction, emap transform and INSwapper inference on the selected face…"
        Thread {
            var sourceBitmap: Bitmap? = null
            var targetFrame: Bitmap? = null
            var alignedSource: Bitmap? = null
            var alignedTarget: Bitmap? = null
            var output: Bitmap? = null
            val retriever = MediaMetadataRetriever()
            try {
                val decodedSource = BitmapFactory.decodeFile(sourceFile.absolutePath)
                    ?: error("Could not decode source photo")
                sourceBitmap = decodedSource
                retriever.setDataSource(videoFile.absolutePath)
                val decodedTarget = retriever.getFrameAtTime(
                    firstFaceFrameTimeMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST
                ) ?: error("Could not decode the selected target video frame")
                targetFrame = decodedTarget
                val sourceAligned = FaceAligner.align(decodedSource, sourceFace.landmarks, 112)
                alignedSource = sourceAligned
                val targetAligned = FaceAligner.align(decodedTarget, targetFace.landmarks, 128)
                alignedTarget = targetAligned
                FaceSwapInference(
                    OrtEnvironment.getEnvironment(),
                    recognizerFile.absolutePath,
                    swapperFile.absolutePath,
                    emapFile.absolutePath
                ).use { engine ->
                    val identity = engine.createIdentity(sourceAligned)
                    output = engine.swapAligned(targetAligned, identity)
                }
                val swappedCrop = output ?: error("INSwapper did not return an output image")
                val compositedFrame = FaceCompositor.composite(
                    decodedTarget, targetFace.landmarks, swappedCrop
                )
                swappedCrop.recycle()
                output = compositedFrame
                runOnUiThread {
                    swapPreview.setImageBitmap(compositedFrame)
                    resultStatus.text = "Face swap composited onto the selected video frame. This is a single-frame preview only; full-video tracking, frame processing, audio preservation and export are not yet implemented."
                    swapPreviewButton.isEnabled = true
                }
                output = null // ImageView now owns the composited preview bitmap.
            } catch (e: Exception) {
                runOnUiThread {
                    resultStatus.text = "AI face-swap preview failed: ${e.message ?: "Unknown error"}"
                    swapPreviewButton.isEnabled = true
                }
            } finally {
                retriever.release()
                sourceBitmap?.recycle()
                targetFrame?.recycle()
                alignedSource?.recycle()
                alignedTarget?.recycle()
                output?.recycle()
            }
        }.start()
    }

    private fun exportSwappedVideo() {
        val sourceFile = File(filesDir, "media/source-face")
        val videoFile = File(filesDir, "media/target-video")
        val models = File(filesDir, "models")
        val sourceFace = sourceFaceDetections.firstOrNull()
        val targetFace = firstFaceDetections.getOrNull(selectedFaceIndex)
        val detector = File(models, "detector.onnx")
        val recognizer = File(models, "recognizer.onnx")
        val swapper = File(models, "swapper.onnx")
        val emap = File(models, "emap.npy")
        if (!sourceFile.exists() || !videoFile.exists() || sourceFace == null ||
            targetFace == null || sourceFace.landmarks.size != 5 || targetFace.landmarks.size != 5) {
            resultStatus.text = "Choose source photo, scan the target video, select the target person, and detect the source face first."
            return
        }
        if (!detector.exists() || !recognizer.exists() || !swapper.exists() || !emap.exists()) {
            resultStatus.text = "Import SCRFD, ArcFace, INSwapper and emap.npy, then inspect the models first."
            return
        }
        exportVideoButton.isEnabled = false
        resultStatus.text = "Preparing offline video processing…"
        Thread {
            var sourceBitmap: Bitmap? = null
            try {
                sourceBitmap = BitmapFactory.decodeFile(sourceFile.absolutePath)
                    ?: error("Cannot decode source photo")
                val output = File(getExternalFilesDir(Environment.DIRECTORY_MOVIES) ?: filesDir,
                    "FaceSwap-" + System.currentTimeMillis() + ".mp4")
                VideoSwapExporter(
                    videoFile, output, detector.absolutePath, recognizer.absolutePath,
                    swapper.absolutePath, emap.absolutePath, sourceBitmap,
                    sourceFace, targetFace, firstFaceFrameTimeMs
                ) { message ->
                    runOnUiThread { resultStatus.text = message }
                }.run()
                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, output.name)
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/FaceSwapNew")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
                val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                    ?: error("Video processed but could not be added to Gallery")
                contentResolver.openOutputStream(uri).use { stream ->
                    requireNotNull(stream) { "Cannot open Gallery output" }
                    output.inputStream().use { input -> input.copyTo(stream) }
                }
                values.clear()
                values.put(MediaStore.Video.Media.IS_PENDING, 0)
                contentResolver.update(uri, values, null, null)
                output.delete()
                runOnUiThread {
                    resultStatus.text = "FULL VIDEO EXPORT COMPLETE. Saved to Movies/FaceSwapNew. Original audio retained when present."
                    exportVideoButton.isEnabled = true
                    Toast.makeText(this, "Face-swapped video saved to Gallery", Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    resultStatus.text = "Video export failed: " + (e.message ?: "Unknown error")
                    exportVideoButton.isEnabled = true
                }
            } finally {
                sourceBitmap?.recycle()
            }
        }.start()
    }

    private fun trackingCost(previous: ScrfdFace, current: ScrfdFace, width: Int, height: Int): Float {
        val previousCx = (previous.left + previous.right) / 2f
        val previousCy = (previous.top + previous.bottom) / 2f
        val currentCx = (current.left + current.right) / 2f
        val currentCy = (current.top + current.bottom) / 2f
        val diagonal = kotlin.math.sqrt((width * width + height * height).toFloat()).coerceAtLeast(1f)
        val centerDistance = kotlin.math.sqrt(
            (previousCx - currentCx) * (previousCx - currentCx) +
                (previousCy - currentCy) * (previousCy - currentCy)
        ) / diagonal
        val previousArea = ((previous.right - previous.left) * (previous.bottom - previous.top)).coerceAtLeast(1f)
        val currentArea = ((current.right - current.left) * (current.bottom - current.top)).coerceAtLeast(1f)
        val scaleChange = kotlin.math.abs(kotlin.math.ln(currentArea / previousArea))
        val overlap = trackingIou(previous, current)
        return centerDistance * 1.8f + scaleChange * 0.12f + (1f - overlap) * 0.35f
    }

    private fun trackingIou(a: ScrfdFace, b: ScrfdFace): Float {
        val left = maxOf(a.left, b.left)
        val top = maxOf(a.top, b.top)
        val right = minOf(a.right, b.right)
        val bottom = minOf(a.bottom, b.bottom)
        val intersection = (right - left).coerceAtLeast(0f) * (bottom - top).coerceAtLeast(0f)
        val areaA = (a.right - a.left).coerceAtLeast(0f) * (a.bottom - a.top).coerceAtLeast(0f)
        val areaB = (b.right - b.left).coerceAtLeast(0f) * (b.bottom - b.top).coerceAtLeast(0f)
        val union = areaA + areaB - intersection
        return if (union <= 0f) 0f else intersection / union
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
