package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaCodec;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import android.media.MediaMuxer;
import android.net.Uri;
import android.view.Surface;

import java.io.File;
import java.nio.ByteBuffer;
import java.util.List;

/**
 * Local selected-segment MP4 exporter. It applies the approved face-swap
 * pipeline at a user-selected 5 or 24 FPS, then muxes the original audio
 * segment when the input contains an audio track.
 */
public final class VideoMp4Exporter {
    private static final long MIN_DURATION_US = 200_000L;
    private static final int MAX_EDGE = 720;
    private static final String MIME = "video/avc";

    // Precomputed channel contributions keep the per-pixel YUV conversion
    // mathematically identical while avoiding repeated floating-point multiplies.
    private static final double[] Y_R = new double[256];
    private static final double[] Y_G = new double[256];
    private static final double[] Y_B = new double[256];
    private static final double[] U_R = new double[256];
    private static final double[] U_G = new double[256];
    private static final double[] U_B = new double[256];
    private static final double[] V_R = new double[256];
    private static final double[] V_G = new double[256];
    private static final double[] V_B = new double[256];

    static {
        for (int i = 0; i < 256; i++) {
            Y_R[i] = 0.299 * i;
            Y_G[i] = 0.587 * i;
            Y_B[i] = 0.114 * i;
            U_R[i] = -0.169 * i;
            U_G[i] = -0.331 * i;
            U_B[i] = 0.5 * i;
            V_R[i] = 0.5 * i;
            V_G[i] = -0.419 * i;
            V_B[i] = -0.081 * i;
        }
    }

    private VideoMp4Exporter() { }

    public interface ProgressListener {
        void onProgress(int completedFrames, int totalFrames);
        boolean isCancelled();
    }

    public static int exportSelectedSegment(
            Context context, Uri inputUri, File outputFile,
            File detectorModel, File arcFaceModel, File swapperModel, File landmarkModel, File meshModel,
            Bitmap sourceImage, ScrfdOutputDecoder.Detection sourceFace,
            Bitmap firstFrame, ScrfdOutputDecoder.Detection selectedTargetFace,
            float weight, int featherPixels, long startMs, long endMs, int fps, ProgressListener progressListener) throws Exception {
        if (context == null || inputUri == null || outputFile == null
                || sourceImage == null || sourceFace == null || firstFrame == null
                || selectedTargetFace == null) {
            throw new IllegalArgumentException("Video, selected faces, source image, and output are required.");
        }
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        MediaCodec encoder = null;
        MediaMuxer muxer = null;
        int encodedFrames = 0;
        long selectedStartUs = 0L;
        long selectedEndUs = 0L;
        File videoOnlyFile = new File(outputFile.getParentFile(), outputFile.getName() + ".video-only.mp4");
        try {
            retriever.setDataSource(context, inputUri);
            String durationValue = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            long durationMs = durationValue == null ? 0 : Long.parseLong(durationValue);
            if (durationMs <= 0) throw new IllegalArgumentException("Could not read the input video's duration.");
            if (fps != 5 && fps != 24) throw new IllegalArgumentException("FPS must be 5 or 24.");
            long startUs = Math.max(0L, startMs * 1000L);
            long endUs = Math.min(durationMs * 1000L, endMs * 1000L);
            selectedStartUs = startUs;
            selectedEndUs = endUs;
            if (endUs - startUs < MIN_DURATION_US) {
                throw new IllegalArgumentException("Selected video segment is too short.");
            }
            long frameIntervalUs = 1_000_000L / fps;
            long segmentDurationUs = endUs - startUs;
            int frameCount = (int) Math.max(1, (segmentDurationUs + frameIntervalUs - 1) / frameIntervalUs);

            int width = firstFrame.getWidth() & ~1;
            int height = firstFrame.getHeight() & ~1;
            if (width < 2 || height < 2) throw new IllegalArgumentException("Video frame is too small to encode.");
            if (width != firstFrame.getWidth() || height != firstFrame.getHeight()) {
                throw new IllegalArgumentException("Selected frame dimensions must be even for MP4 encoding.");
            }
            outputFile.getParentFile().mkdirs();
            if (outputFile.exists() && !outputFile.delete()) {
                throw new IllegalStateException("Could not replace the previous temporary MP4.");
            }
            if (videoOnlyFile.exists() && !videoOnlyFile.delete()) {
                throw new IllegalStateException("Could not replace the previous temporary video track.");
            }

            MediaFormat format = MediaFormat.createVideoFormat(MIME, width, height);
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfoCompat.COLOR_FORMAT_YUV420_FLEXIBLE);
            format.setInteger(MediaFormat.KEY_BIT_RATE, Math.max(1_000_000, width * height * fps / 8));
            format.setInteger(MediaFormat.KEY_FRAME_RATE, fps);
            format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
            encoder = MediaCodec.createEncoderByType(MIME);
            encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            encoder.start();
            muxer = new MediaMuxer(videoOnlyFile.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);

            MuxState state = new MuxState();
            // Reuse one full-frame pixel buffer for the entire export instead of
            // allocating width*height integers again for every encoded frame.
            int[] encoderPixelScratch = new int[Math.multiplyExact(width, height)];
            try (VideoFrameSwapProcessor processor = new VideoFrameSwapProcessor(
                    context, meshModel, detectorModel, arcFaceModel, swapperModel,
                    swapperModel, landmarkModel, firstFrame, selectedTargetFace,
                    weight, featherPixels)) {
                for (int i = 0; i < frameCount; i++) {
                    if (progressListener != null && progressListener.isCancelled()) {
                        throw new InterruptedException("Video export cancelled by user.");
                    }
                    long sourceTimeUs = Math.min(startUs + i * frameIntervalUs, Math.max(startUs, endUs - 1));
                    long outputTimeUs = i * frameIntervalUs;
                    Bitmap decoded;
                    if (i == 0 && startUs == 0L) {
                        decoded = firstFrame;
                    } else {
                        decoded = retriever.getFrameAtTime(sourceTimeUs, MediaMetadataRetriever.OPTION_CLOSEST);
                        if (decoded == null) throw new IllegalStateException("Could not decode video frame " + i + ".");
                        Bitmap scaled = scaleTo(decoded, width, height);
                        if (scaled != decoded && !decoded.isRecycled()) decoded.recycle();
                        decoded = scaled;
                    }
                    Bitmap swapped = null;
                    try {
                        swapped = processor.process(decoded, sourceImage, sourceFace);
                        Bitmap frameToEncode = swapped == null ? decoded : swapped;
                        queueBitmap(encoder, frameToEncode, outputTimeUs, encoderPixelScratch);
                        encodedFrames++;
                        if (progressListener != null) progressListener.onProgress(encodedFrames, frameCount);
                    } finally {
                        if (swapped != null && !swapped.isRecycled()) swapped.recycle();
                        if (decoded != firstFrame && !decoded.isRecycled()) decoded.recycle();
                    }
                    drain(encoder, muxer, false, state);
                }
            }

            queueEndOfStream(encoder, frameCount * frameIntervalUs);
            while (!state.eos) drain(encoder, muxer, true, state);
            if (!state.started) throw new IllegalStateException("H.264 encoder produced no MP4 track.");
            if (state.outputSamples == 0) {
                throw new IllegalStateException("H.264 encoder produced an MP4 track but zero video samples. Check input frame submission.");
            }
        } finally {
            if (encoder != null) {
                try { encoder.stop(); } catch (Exception ignored) { }
                try { encoder.release(); } catch (Exception ignored) { }
            }
            if (muxer != null) {
                try { muxer.stop(); } catch (Exception ignored) { }
                try { muxer.release(); } catch (Exception ignored) { }
            }
            try { retriever.release(); } catch (Exception ignored) { }
            if (videoOnlyFile.exists() && videoOnlyFile.length() == 0) videoOnlyFile.delete();
        }
        if (progressListener != null && progressListener.isCancelled()) {
            if (videoOnlyFile.exists()) videoOnlyFile.delete();
            throw new InterruptedException("Video export cancelled before audio muxing.");
        }
        muxOriginalAudio(context, inputUri, videoOnlyFile, outputFile, selectedStartUs, selectedEndUs);
        if (videoOnlyFile.exists()) videoOnlyFile.delete();
        validatePlayableMp4(outputFile);
        return encodedFrames;
    }


    /**
     * Re-mux the encoded swapped video with the original audio samples from
     * the selected source interval. Audio timestamps are rebased to zero.
     * If the source has no audio track, the output remains a valid silent MP4.
     */
    private static void muxOriginalAudio(Context context, Uri inputUri, File videoOnlyFile,
                                         File outputFile, long startUs, long endUs) throws Exception {
        MediaExtractor videoExtractor = new MediaExtractor();
        MediaExtractor sourceExtractor = new MediaExtractor();
        MediaMuxer finalMuxer = null;
        boolean started = false;
        try {
            videoExtractor.setDataSource(videoOnlyFile.getAbsolutePath());
            sourceExtractor.setDataSource(context, inputUri, null);
            int videoTrack = findTrack(videoExtractor, "video/");
            if (videoTrack < 0) throw new IllegalStateException("Encoded video track is missing.");
            int audioTrack = findTrack(sourceExtractor, "audio/");
            videoExtractor.selectTrack(videoTrack);
            if (audioTrack >= 0) sourceExtractor.selectTrack(audioTrack);

            finalMuxer = new MediaMuxer(outputFile.getAbsolutePath(),
                    MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            int outputVideoTrack = finalMuxer.addTrack(videoExtractor.getTrackFormat(videoTrack));
            int outputAudioTrack = audioTrack >= 0
                    ? finalMuxer.addTrack(sourceExtractor.getTrackFormat(audioTrack)) : -1;
            finalMuxer.start();
            started = true;

            SampleCursor video = new SampleCursor(videoExtractor, outputVideoTrack,
                    videoExtractor.getTrackFormat(videoTrack), 0L, Long.MAX_VALUE);
            SampleCursor audio = audioTrack >= 0
                    ? new SampleCursor(sourceExtractor, outputAudioTrack,
                            sourceExtractor.getTrackFormat(audioTrack), startUs, endUs) : null;
            while (video.hasSample() || (audio != null && audio.hasSample())) {
                SampleCursor next;
                if (!video.hasSample()) next = audio;
                else if (audio == null || !audio.hasSample()) next = video;
                else next = video.timeUs() <= audio.timeUs() ? video : audio;
                next.write(finalMuxer);
                next.advance();
            }
        } finally {
            if (finalMuxer != null) {
                if (started) {
                    try { finalMuxer.stop(); } catch (Exception ignored) { }
                }
                try { finalMuxer.release(); } catch (Exception ignored) { }
            }
            try { videoExtractor.release(); } catch (Exception ignored) { }
            try { sourceExtractor.release(); } catch (Exception ignored) { }
        }
    }

    private static int findTrack(MediaExtractor extractor, String mimePrefix) {
        for (int i = 0; i < extractor.getTrackCount(); i++) {
            String mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith(mimePrefix)) return i;
        }
        return -1;
    }

    private static final class SampleCursor {
        private final MediaExtractor extractor;
        private final int outputTrack;
        private final long trimStartUs;
        private final long trimEndUs;
        private final ByteBuffer buffer;
        private final MediaCodec.BufferInfo bufferInfo = new MediaCodec.BufferInfo();
        private long sampleTimeUs;
        private boolean hasSample;

        SampleCursor(MediaExtractor extractor, int outputTrack, MediaFormat format,
                     long trimStartUs, long trimEndUs) {
            this.extractor = extractor;
            this.outputTrack = outputTrack;
            this.trimStartUs = trimStartUs;
            this.trimEndUs = trimEndUs;
            int capacity = format.containsKey(MediaFormat.KEY_MAX_INPUT_SIZE)
                    ? format.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE) : 1024 * 1024;
            buffer = ByteBuffer.allocateDirect(Math.max(256 * 1024, Math.min(capacity, 16 * 1024 * 1024)));
            if (trimStartUs > 0) {
                extractor.seekTo(trimStartUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
            }
            skipBeforeStart();
            refresh();
        }

        private void skipBeforeStart() {
            while (extractor.getSampleTrackIndex() >= 0
                    && extractor.getSampleTime() >= 0
                    && extractor.getSampleTime() < trimStartUs) {
                if (!extractor.advance()) break;
            }
        }

        private void refresh() {
            sampleTimeUs = extractor.getSampleTime();
            hasSample = sampleTimeUs >= 0 && sampleTimeUs < trimEndUs;
        }

        boolean hasSample() { return hasSample; }
        long timeUs() { return sampleTimeUs - trimStartUs; }

        void write(MediaMuxer muxer) {
            buffer.clear();
            int size = extractor.readSampleData(buffer, 0);
            if (size < 0) {
                hasSample = false;
                return;
            }
            bufferInfo.set(0, size, Math.max(0L, sampleTimeUs - trimStartUs),
                    extractor.getSampleFlags());
            buffer.position(0);
            buffer.limit(size);
            muxer.writeSampleData(outputTrack, buffer, bufferInfo);
        }

        void advance() {
            if (!extractor.advance()) {
                hasSample = false;
                return;
            }
            refresh();
        }
    }

    /** Verify that Android's own demuxer can reopen the finalized MP4. */
    private static void validatePlayableMp4(File file) throws Exception {
        if (file == null || !file.isFile() || file.length() < 1024) {
            throw new IllegalStateException("MP4 export is incomplete or empty.");
        }
        MediaMetadataRetriever check = new MediaMetadataRetriever();
        try {
            check.setDataSource(file.getAbsolutePath());
            String mime = check.extractMetadata(MediaMetadataRetriever.METADATA_KEY_MIMETYPE);
            String duration = check.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            String width = check.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH);
            String height = check.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT);
            Bitmap probe = null;
            boolean frameDecoded = false;
            try {
                probe = check.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC);
                frameDecoded = probe != null;
            } finally {
                if (probe != null && !probe.isRecycled()) probe.recycle();
            }
            boolean validMime = mime != null && mime.startsWith("video/");
            boolean validDuration = false;
            boolean validDimensions = false;
            try { validDuration = duration != null && Long.parseLong(duration) > 0; }
            catch (NumberFormatException ignored) { }
            try {
                validDimensions = width != null && height != null
                        && Integer.parseInt(width) >= 2 && Integer.parseInt(height) >= 2;
            } catch (NumberFormatException ignored) { }
            if (!validMime || !validDuration || !validDimensions || !frameDecoded) {
                throw new IllegalStateException("MP4 validation details: mime=" + mime
                        + ", durationMs=" + duration + ", width=" + width + ", height=" + height
                        + ", firstFrameDecoded=" + frameDecoded + ", bytes=" + file.length());
            }
        } finally {
            try { check.release(); } catch (Exception ignored) { }
        }
    }

    private static final class MuxState {
        final MediaCodec.BufferInfo bufferInfo = new MediaCodec.BufferInfo();
        int track = -1;
        boolean started;
        boolean eos;
        int outputSamples;
    }

    private static void queueBitmap(MediaCodec codec, Bitmap bitmap, long ptsUs,
                                     int[] pixelScratch) throws Exception {
        int index = codec.dequeueInputBuffer(10_000);
        if (index < 0) throw new IllegalStateException("Video encoder input buffer timed out.");
        android.media.Image image = codec.getInputImage(index);
        if (image == null) throw new IllegalStateException("Encoder did not provide a flexible YUV input image.");
        try {
            writeBitmapAsYuv420(bitmap, image, pixelScratch);
            // Submit the input while its Image is still open. Closing the Image
            // before queueInputBuffer can release the backing storage on some
            // vendor codecs, resulting in an MP4 containing a track but no frames.
            // Image planes contain the raw YUV frame; a zero-sized queued buffer
            // tells MediaCodec that there are no valid input bytes.
            int inputSize = Math.multiplyExact(bitmap.getWidth(), bitmap.getHeight()) * 3 / 2;
            codec.queueInputBuffer(index, 0, inputSize, ptsUs, 0);
        } finally {
            image.close();
        }
    }

    private static void queueEndOfStream(MediaCodec codec, long endTimestampUs) throws Exception {
        int index = codec.dequeueInputBuffer(10_000);
        if (index < 0) throw new IllegalStateException("Video encoder did not accept end-of-stream.");
        codec.queueInputBuffer(index, 0, 0, endTimestampUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
    }

    private static void drain(MediaCodec codec, MediaMuxer muxer, boolean wait,
                              MuxState state) throws Exception {
        MediaCodec.BufferInfo info = state.bufferInfo;
        while (true) {
            int outputIndex = codec.dequeueOutputBuffer(info, wait ? 10_000 : 0);
            if (outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!wait) return;
                continue;
            }
            if (outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (state.started) throw new IllegalStateException("Encoder output format changed more than once.");
                state.track = muxer.addTrack(codec.getOutputFormat());
                muxer.start();
                state.started = true;
                continue;
            }
            if (outputIndex < 0) return;
            ByteBuffer output = codec.getOutputBuffer(outputIndex);
            // Codec configuration is already carried in the track's csd-* format
            // entries. Do not write it again as a timed media sample.
            if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                info.size = 0;
            }
            if (output != null && info.size > 0) {
                if (!state.started) throw new IllegalStateException("Encoder emitted data before its output format.");
                output.position(info.offset);
                output.limit(info.offset + info.size);
                muxer.writeSampleData(state.track, output, info);
                state.outputSamples++;
            }
            if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) state.eos = true;
            codec.releaseOutputBuffer(outputIndex, false);
            if (state.eos) return;
        }
    }

    private static void writeBitmapAsYuv420(Bitmap bitmap, android.media.Image image,
                                             int[] pixels) {
        int width = bitmap.getWidth();
        int height = bitmap.getHeight();
        if (pixels == null || pixels.length != Math.multiplyExact(width, height)) {
            throw new IllegalArgumentException("Reusable encoder pixel buffer has the wrong dimensions.");
        }
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
        android.media.Image.Plane[] planes = image.getPlanes();
        if (planes.length != 3) throw new IllegalStateException("Encoder did not expose three YUV planes.");
        ByteBuffer yBuffer = planes[0].getBuffer();
        ByteBuffer uBuffer = planes[1].getBuffer();
        ByteBuffer vBuffer = planes[2].getBuffer();
        int yRow = planes[0].getRowStride(), yPixel = planes[0].getPixelStride();
        int uRow = planes[1].getRowStride(), uPixel = planes[1].getPixelStride();
        int vRow = planes[2].getRowStride(), vPixel = planes[2].getPixelStride();

        // Walk each row with incrementing offsets instead of recalculating
        // full-frame and plane indices for every pixel.
        for (int y = 0; y < height; y++) {
            int pixelIndex = y * width;
            int yPlaneIndex = y * yRow;
            for (int x = 0; x < width; x++, pixelIndex++, yPlaneIndex += yPixel) {
                int color = pixels[pixelIndex];
                int r = (color >> 16) & 255, g = (color >> 8) & 255, b = color & 255;
                int yy = clamp((int) (Y_R[r] + Y_G[g] + Y_B[b]));
                yBuffer.put(yPlaneIndex, (byte) yy);
            }
        }

        // The exporter validates even frame dimensions. Unroll each 2x2
        // chroma block: this keeps the same four-pixel average and conversion.
        for (int y = 0; y < height; y += 2) {
            int topRow = y * width;
            int bottomRow = topRow + width;
            int chromaRow = (y / 2) * uRow;
            int chromaRowV = (y / 2) * vRow;
            int uPlaneIndex = chromaRow;
            int vPlaneIndex = chromaRowV;
            for (int x = 0; x < width; x += 2,
                    uPlaneIndex += uPixel, vPlaneIndex += vPixel) {
                int topLeft = pixels[topRow + x];
                int topRight = pixels[topRow + x + 1];
                int bottomLeft = pixels[bottomRow + x];
                int bottomRight = pixels[bottomRow + x + 1];
                int rSum = ((topLeft >> 16) & 255) + ((topRight >> 16) & 255)
                        + ((bottomLeft >> 16) & 255) + ((bottomRight >> 16) & 255);
                int gSum = ((topLeft >> 8) & 255) + ((topRight >> 8) & 255)
                        + ((bottomLeft >> 8) & 255) + ((bottomRight >> 8) & 255);
                int bSum = (topLeft & 255) + (topRight & 255)
                        + (bottomLeft & 255) + (bottomRight & 255);
                int r = rSum / 4, g = gSum / 4, b = bSum / 4;
                int u = clamp((int) (U_R[r] + U_G[g] + U_B[b] + 128));
                int v = clamp((int) (V_R[r] + V_G[g] + V_B[b] + 128));
                uBuffer.put(uPlaneIndex, (byte) u);
                vBuffer.put(vPlaneIndex, (byte) v);
            }
        }
    }

    private static int clamp(int value) { return Math.max(0, Math.min(255, value)); }

    private static Bitmap scaleTo(Bitmap source, int width, int height) {
        if (source.getWidth() == width && source.getHeight() == height) return source;
        return Bitmap.createScaledBitmap(source, width, height, true);
    }

    private static final class MediaCodecInfoCompat {
        static final int COLOR_FORMAT_YUV420_FLEXIBLE = 0x7F420888;
    }
}
