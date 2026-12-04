package com.faceswapnew

import android.graphics.Bitmap
import android.media.*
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

            val seedFrame = retriever.getFrameAtTime(seedTimeMs * 1000, MediaMetadataRetriever.OPTION_CLOSEST)
                ?: error("Cannot decode selected target frame")
            seedAligned = FaceAligner.align(seedFrame, seedFace.landmarks, 112)
            seedFrame.recycle()
            srcAligned = FaceAligner.align(sourcePhoto, sourceFace.landmarks, 112)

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
            } ?: error("No AVC YUV420 semi-planar encoder found")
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

            for (i in 0 until frameCount) {
                val pts = i * stepUs
                val frame = retriever.getFrameAtTime(pts, MediaMetadataRetriever.OPTION_CLOSEST) ?: continue
                var merged: Bitmap? = null
                var resized: Bitmap? = null
                try {
                    var frameOut = frame
                    if (pts / 1000L >= seedTimeMs) {
                        val candidates = detector.detect(frame).filter { it.landmarks.size == 5 }
                            .sortedBy { geom(previous, it, frame.width, frame.height) }.take(3)
                        var chosen: ScrfdFace? = null
                        var bestSimilarity = -1f
                        var bestScore = Float.MAX_VALUE
                        for (candidate in candidates) {
                            val aligned = FaceAligner.align(frame, candidate.landmarks, 112)
                            val id = try { engine.createIdentity(aligned) } finally { aligned.recycle() }
                            val sim = cosine(targetId, id)
                            val score = (1f - sim) * 0.75f +
                                geom(previous, candidate, frame.width, frame.height) * 0.25f
                            if (score < bestScore) { bestScore = score; bestSimilarity = sim; chosen = candidate }
                        }
                        val face = chosen
                        if (face != null && bestSimilarity >= 0.28f && bestScore < 0.95f) {
                            previous = face
                            val aligned = FaceAligner.align(frame, face.landmarks, 128)
                            val swapped = try { engine.swapAligned(aligned, sourceId) } finally { aligned.recycle() }
                            merged = try { FaceCompositor.composite(frame, face.landmarks, swapped) }
                                finally { swapped.recycle() }
                            frameOut = merged!!
                        }
                    }
                    if (frameOut.width != w || frameOut.height != h) {
                        resized = Bitmap.createScaledBitmap(frameOut, w, h, true)
                        frameOut = resized!!
                    }
                    enc.push(toNv12(frameOut), pts)
                } finally {
                    resized?.recycle(); merged?.recycle(); frame.recycle()
                }
                if (i % FPS == 0) onProgress("Processing " + (i / FPS) + "s of " +
                    (duration / 1000) + "s — frame " + (i + 1) + "/" + frameCount)
            }
            enc.finish()
            if (audioIndex >= 0) {
                extractor.selectTrack(audioIndex)
                copyAudio(extractor, muxer, enc.audioTrack, enc.started)
            }
            enc.release()
            muxer = null
            onProgress("Export complete: " + outputFile.absolutePath)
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
            var index = codec.dequeueInputBuffer(10_000)
            while (index < 0) { drain(false); index = codec.dequeueInputBuffer(10_000) }
            val input = codec.getInputBuffer(index) ?: error("Encoder input unavailable")
            input.clear()
            require(data.size <= input.capacity()) { "Encoder input buffer too small" }
            input.put(data)
            codec.queueInputBuffer(index, 0, data.size, pts, 0)
            drain(false)
        }
        fun finish() {
            var index = codec.dequeueInputBuffer(10_000)
            while (index < 0) { drain(false); index = codec.dequeueInputBuffer(10_000) }
            codec.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            while (!eos) drain(true)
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
                        check(started)
                        output.position(info.offset); output.limit(info.offset + info.size)
                        muxer.writeSampleData(videoTrack, output, info)
                    }
                    if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) eos = true
                    codec.releaseOutputBuffer(index, false)
                }
            }
        }
        fun release() { check(started); muxer.stop(); muxer.release() }
    }

    private fun copyAudio(extractor: MediaExtractor, muxer: MediaMuxer, track: Int, started: Boolean) {
        if (track < 0 || !started) return
        val buffer = ByteBuffer.allocate(1024 * 1024)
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
