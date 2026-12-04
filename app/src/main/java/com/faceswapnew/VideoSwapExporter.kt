package com.faceswapnew

import android.graphics.Bitmap
import android.media.*
import android.os.SystemClock
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min

/** Offline sampled-frame face swap exporter. AVC output is 15 fps; original audio is remuxed. */
class VideoSwapExporter(
    private val videoFile: File, private val outputFile: File,
    private val detectorPath: String, private val recognizerPath: String,
    private val swapperPath: String, private val emapPath: String,
    private val sourcePhoto: Bitmap, private val sourceFace: ScrfdFace,
    private val seedFace: ScrfdFace, private val seedTimeMs: Long,
    private val onProgress: (String) -> Unit
) {
    companion object { private const val FPS = 15; private const val BIT_RATE = 4_000_000 }

    fun run() {
        val retriever = MediaMetadataRetriever()
        var detector: ScrfdDetector? = null
        var engine: FaceSwapInference? = null
        var codec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var extractor: MediaExtractor? = null
        var srcAligned: Bitmap? = null
        var seedAligned: Bitmap? = null
        try {
            onProgress("Stage 1/6: opening video and reading duration…")
            retriever.setDataSource(videoFile.absolutePath)
            val duration = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull()
                ?: error("Cannot read video duration")
            require(duration > 0)
            val first = retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST)
                ?: error("Cannot decode first video frame")
            val w = first.width and -2
            val h = first.height and -2
            first.recycle()
            require(w >= 128 && h >= 128) { "Video resolution is too small" }

            onProgress("Stage 2/6: aligning source and selected target faces…")
            val seedFrame = retriever.getFrameAtTime(seedTimeMs * 1000, MediaMetadataRetriever.OPTION_CLOSEST)
                ?: error("Cannot decode selected target frame")
            seedAligned = try { FaceAligner.align(seedFrame, seedFace.landmarks, 112) }
                finally { seedFrame.recycle() }
            srcAligned = FaceAligner.align(sourcePhoto, sourceFace.landmarks, 112)

            onProgress("Stage 3/6: loading AI models and extracting face identities…")
            detector = ScrfdDetector(ai.onnxruntime.OrtEnvironment.getEnvironment(), detectorPath)
            engine = FaceSwapInference(ai.onnxruntime.OrtEnvironment.getEnvironment(),
                recognizerPath, swapperPath, emapPath)
            val sourceId = engine.createIdentity(srcAligned)
            val targetId = engine.createIdentity(seedAligned)

            outputFile.parentFile?.mkdirs()
            if (outputFile.exists()) outputFile.delete()
            val mime = MediaFormat.MIMETYPE_VIDEO_AVC
            val encInfo = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.firstOrNull { info ->
                info.isEncoder && info.supportedTypes.any { it.equals(mime, true) } &&
                    runCatching { info.getCapabilitiesForType(mime).colorFormats.contains(
                        MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar) }.getOrDefault(false)
            } ?: error("No AVC YUV420 semi-planar encoder found on this phone")
            val fmt = MediaFormat.createVideoFormat(mime, w, h).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar)
                setInteger(MediaFormat.KEY_BIT_RATE, BIT_RATE)
                setInteger(MediaFormat.KEY_FRAME_RATE, FPS)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            }
            codec = MediaCodec.createByCodecName(encInfo.name)
            codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()

            extractor = MediaExtractor().apply { setDataSource(videoFile.absolutePath) }
            var audioIndex = -1
            var audioFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                if (f.getString(MediaFormat.KEY_MIME).orEmpty().startsWith("audio/")) {
                    audioIndex = i; audioFormat = f; break
                }
            }
            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            val enc = Encoder(codec, muxer, audioFormat)
            val stepUs = 1_000_000L / FPS
            val frameCount = ((duration * 1000L + stepUs - 1) / stepUs).toInt()
            var previous = seedFace
            onProgress("Stage 4/6: processing $frameCount frames at $FPS FPS…")

            for (i in 0 until frameCount) {
                val pts = i * stepUs
                onProgress("Processing ${(i + 1) * 100 / frameCount}% — frame ${i + 1}/$frameCount (decoding)")
                val frame = retriever.getFrameAtTime(pts, MediaMetadataRetriever.OPTION_CLOSEST)
                    ?: error("Could not decode video frame ${i + 1}/$frameCount")
                var merged: Bitmap? = null
                var resized: Bitmap? = null
                try {
                    var frameOut = frame
                    if (pts / 1000L >= seedTimeMs) {
                        onProgress("Processing ${(i + 1) * 100 / frameCount}% — frame ${i + 1}/$frameCount (detecting face)")
                        // First choose the geometrically closest candidate, then run one ArcFace
                        // check. Running three identity inferences on every frame was too slow.
                        val candidate = detector.detect(frame)
                            .filter { it.landmarks.size == 5 }
                            .minByOrNull { geom(previous, it, frame.width, frame.height) }
                        if (candidate != null) {
                            onProgress("Processing ${(i + 1) * 100 / frameCount}% — frame ${i + 1}/$frameCount (checking identity)")
                            val alignedId = FaceAligner.align(frame, candidate.landmarks, 112)
                            val similarity = try {
                                val id = engine.createIdentity(alignedId)
                                cosine(targetId, id)
                            } finally { alignedId.recycle() }
                            val geometry = geom(previous, candidate, frame.width, frame.height)
                            // Conservative gate: do not swap an uncertain or different person.
                            if (similarity >= 0.35f && geometry < 0.62f) {
                                previous = candidate
                                onProgress("Processing ${(i + 1) * 100 / frameCount}% — frame ${i + 1}/$frameCount (swapping face)")
                                val aligned = FaceAligner.align(frame, candidate.landmarks, 128)
                                val swapped = try { engine.swapAligned(aligned, sourceId) }
                                    finally { aligned.recycle() }
                                merged = try { FaceCompositor.composite(frame, candidate.landmarks, swapped) }
                                    finally { swapped.recycle() }
                                frameOut = merged!!
                            }
                        }
                    }
                    if (frameOut.width != w || frameOut.height != h) {
                        resized = Bitmap.createScaledBitmap(frameOut, w, h, true)
                        frameOut = resized!!
                    }
                    onProgress("Processing ${(i + 1) * 100 / frameCount}% — frame ${i + 1}/$frameCount (encoding)")
                    enc.push(toNv12(frameOut), pts)
                } finally {
                    resized?.recycle(); merged?.recycle(); frame.recycle()
                }
            }

            onProgress("Stage 5/6: finalizing video encoder…")
            enc.finish()
            if (audioIndex >= 0) {
                onProgress("Stage 6/6: preserving original audio…")
                extractor.selectTrack(audioIndex)
                copyAudio(extractor, muxer, enc.audioTrack, enc.started)
            }
            enc.release()
            muxer = null
            require(outputFile.isFile && outputFile.length() > 1024L) {
                "Encoder finished but the MP4 output is missing or empty"
            }
            onProgress("Export complete: ${outputFile.length() / (1024 * 1024)} MB MP4 ready for Gallery")
        } finally {
            runCatching { codec?.stop() }; runCatching { codec?.release() }
            runCatching { muxer?.release() }; runCatching { extractor?.release() }
            runCatching { detector?.close() }; runCatching { engine?.close() }
            runCatching { retriever.release() }
            srcAligned?.recycle(); seedAligned?.recycle()
        }
    }

    private class Encoder(private val codec: MediaCodec, private val muxer: MediaMuxer,
                          private val audioFormat: MediaFormat?) {
        private val info = MediaCodec.BufferInfo()
        private var videoTrack = -1
        var audioTrack = -1; private set
        var started = false; private set
        private var eos = false
        fun push(data: ByteArray, pts: Long) {
            val deadline = SystemClock.elapsedRealtime() + 30_000L
            var index = codec.dequeueInputBuffer(10_000)
            while (index < 0) {
                drain(false)
                check(SystemClock.elapsedRealtime() < deadline) { "Video encoder stopped accepting frames (30-second timeout)" }
                index = codec.dequeueInputBuffer(10_000)
            }
            val input = codec.getInputBuffer(index) ?: error("Encoder input unavailable")
            input.clear()
            require(data.size <= input.capacity()) { "Encoder input buffer too small for this video resolution" }
            input.put(data)
            codec.queueInputBuffer(index, 0, data.size, pts, 0)
            drain(false)
        }
        fun finish() {
            val deadline = SystemClock.elapsedRealtime() + 30_000L
            var index = codec.dequeueInputBuffer(10_000)
            while (index < 0) {
                drain(false)
                check(SystemClock.elapsedRealtime() < deadline) { "Video encoder did not accept end-of-stream (30-second timeout)" }
                index = codec.dequeueInputBuffer(10_000)
            }
            codec.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            while (!eos) {
                drain(true)
                check(SystemClock.elapsedRealtime() < deadline) { "Video encoder did not finish the MP4 (30-second timeout)" }
            }
        }
        private fun drain(wait: Boolean) {
            when (val index = codec.dequeueOutputBuffer(info, if (wait) 10_000 else 0)) {
                MediaCodec.INFO_TRY_AGAIN_LATER -> Unit
                MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    check(!started)
                    videoTrack = muxer.addTrack(codec.outputFormat)
                    audioTrack = audioFormat?.let { muxer.addTrack(it) } ?: -1
                    muxer.start(); started = true
                }
                else -> if (index >= 0) {
                    val output = codec.getOutputBuffer(index)
                    if (info.size > 0 && output != null) {
                        check(started) { "Encoder produced data before output format was ready" }
                        output.position(info.offset); output.limit(info.offset + info.size)
                        muxer.writeSampleData(videoTrack, output, info)
                    }
                    if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) eos = true
                    codec.releaseOutputBuffer(index, false)
                }
            }
        }
        fun release() { check(started) { "Encoder never produced an output format" }; muxer.stop(); muxer.release() }
    }

    private fun copyAudio(extractor: MediaExtractor, muxer: MediaMuxer, track: Int, started: Boolean) {
        if (track < 0 || !started) return
        val buffer = ByteBuffer.allocate(4 * 1024 * 1024)
        val info = MediaCodec.BufferInfo()
        while (true) {
            buffer.clear()
            val size = extractor.readSampleData(buffer, 0)
            if (size < 0) break
            info.set(0, size, extractor.sampleTime, extractor.sampleFlags)
            muxer.writeSampleData(track, buffer, info)
            extractor.advance()
        }
    }

    private fun cosine(a: FloatArray, b: FloatArray): Float {
        var dot = 0f; var aa = 0f; var bb = 0f
        for (i in a.indices) { dot += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i] }
        return if (aa <= 0f || bb <= 0f) -1f else dot / kotlin.math.sqrt(aa * bb)
    }
    private fun geom(a: ScrfdFace, b: ScrfdFace, w: Int, h: Int): Float {
        val ax = (a.left + a.right) / 2; val ay = (a.top + a.bottom) / 2
        val bx = (b.left + b.right) / 2; val by = (b.top + b.bottom) / 2
        val diag = kotlin.math.sqrt((w * w + h * h).toFloat()).coerceAtLeast(1f)
        val dist = kotlin.math.sqrt((ax-bx)*(ax-bx) + (ay-by)*(ay-by)) / diag
        val aa = ((a.right-a.left)*(a.bottom-a.top)).coerceAtLeast(1f)
        val ab = ((b.right-b.left)*(b.bottom-b.top)).coerceAtLeast(1f)
        val scale = kotlin.math.abs(kotlin.math.ln(ab / aa))
        return dist * 1.6f + scale * 0.1f + (1f - overlap(a,b)) * 0.3f
    }
    private fun overlap(a: ScrfdFace, b: ScrfdFace): Float {
        val l=max(a.left,b.left); val t=max(a.top,b.top); val r=min(a.right,b.right); val bot=min(a.bottom,b.bottom)
        val inter=(r-l).coerceAtLeast(0f)*(bot-t).coerceAtLeast(0f)
        val aa=(a.right-a.left).coerceAtLeast(0f)*(a.bottom-a.top).coerceAtLeast(0f)
        val ab=(b.right-b.left).coerceAtLeast(0f)*(b.bottom-b.top).coerceAtLeast(0f)
        val union=aa+ab-inter
        return if (union<=0f) 0f else inter/union
    }
    private fun toNv12(bitmap: Bitmap): ByteArray {
        val w=bitmap.width; val h=bitmap.height
        val pixels=IntArray(w*h); bitmap.getPixels(pixels,0,w,0,0,w,h)
        val out=ByteArray(w*h*3/2); var yi=0; var uv=w*h
        for (y in 0 until h) for (x in 0 until w) {
            val p=pixels[y*w+x]; val r=(p shr 16) and 255; val g=(p shr 8) and 255; val b=p and 255
            out[yi++]=((((66*r+129*g+25*b+128) shr 8)+16).coerceIn(0,255)).toByte()
            if (y%2==0 && x%2==0) {
                out[uv++]=((((-38*r-74*g+112*b+128) shr 8)+128).coerceIn(0,255)).toByte()
                out[uv++]=((((112*r-94*g-18*b+128) shr 8)+128).coerceIn(0,255)).toByte()
            }
        }
        return out
    }
}
