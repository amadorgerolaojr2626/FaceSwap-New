package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaCodec;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import android.media.MediaMuxer;
import android.net.Uri;
import android.view.Surface;

import java.io.File;
import java.nio.ByteBuffer;
import java.util.List;

/**
 * Small proof-of-concept MP4 exporter. It samples the first two seconds at
 * 5 fps, applies the selected-face pipeline, and encodes silent H.264 output.
 * Original audio is intentionally not copied in this first export stage.
 */
public final class VideoMp4Exporter {
    private static final long MAX_DURATION_US = 2_000_000L;
    private static final long FRAME_INTERVAL_US = 200_000L;
    private static final int MAX_EDGE = 720;
    private static final String MIME = "video/avc";

    private VideoMp4Exporter() { }

    /** Backward-compatible export entry point using the five-point fallback. */
    public static int exportTwoSecondSilentTest(
            Context context, Uri inputUri, File outputFile,
            File detectorModel, File arcFaceModel, File swapperModel,
            Bitmap sourceImage, ScrfdOutputDecoder.Detection sourceFace,
            Bitmap firstFrame, ScrfdOutputDecoder.Detection selectedTargetFace,
            float weight, int featherPixels) throws Exception {
        return exportTwoSecondSilentTest(context, inputUri, outputFile,
                detectorModel, arcFaceModel, swapperModel, null,
                sourceImage, sourceFace, firstFrame, selectedTargetFace,
                weight, featherPixels);
    }

    /** Uses 68-point full-face landmarks when the 2DFAN4 model is supplied. */
    public static int exportTwoSecondSilentTest(
            Context context, Uri inputUri, File outputFile,
            File detectorModel, File arcFaceModel, File swapperModel, File landmarkModel,
            Bitmap sourceImage, ScrfdOutputDecoder.Detection sourceFace,
            Bitmap firstFrame, ScrfdOutputDecoder.Detection selectedTargetFace,
            float weight, int featherPixels) throws Exception {
        if (context == null || inputUri == null || outputFile == null
                || sourceImage == null || sourceFace == null || firstFrame == null
                || selectedTargetFace == null) {
            throw new IllegalArgumentException("Video, selected faces, source image, and output are required.");
        }
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        MediaCodec encoder = null;
        MediaMuxer muxer = null;
        int encodedFrames = 0;
        try {
            retriever.setDataSource(context, inputUri);
            String durationValue = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            long durationMs = durationValue == null ? 0 : Long.parseLong(durationValue);
            if (durationMs <= 0) throw new IllegalArgumentException("Could not read the input video's duration.");
            long endUs = Math.min(MAX_DURATION_US, durationMs * 1000L);
            int frameCount = (int) Math.max(1, (endUs + FRAME_INTERVAL_US - 1) / FRAME_INTERVAL_US);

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

            MediaFormat format = MediaFormat.createVideoFormat(MIME, width, height);
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfoCompat.COLOR_FORMAT_YUV420_FLEXIBLE);
            format.setInteger(MediaFormat.KEY_BIT_RATE, Math.max(700_000, width * height * 5));
            format.setInteger(MediaFormat.KEY_FRAME_RATE, 5);
            format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
            encoder = MediaCodec.createEncoderByType(MIME);
            encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            encoder.start();
            muxer = new MediaMuxer(outputFile.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);

            MuxState state = new MuxState();
            try (VideoFrameSwapProcessor processor = new VideoFrameSwapProcessor(
                    detectorModel, arcFaceModel, swapperModel, swapperModel, landmarkModel,
                    firstFrame, selectedTargetFace, weight, featherPixels)) {
                for (int i = 0; i < frameCount; i++) {
                    long timeUs = Math.min(i * FRAME_INTERVAL_US, Math.max(0, endUs - 1));
                    Bitmap decoded;
                    if (i == 0) {
                        decoded = firstFrame;
                    } else {
                        decoded = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST);
                        if (decoded == null) throw new IllegalStateException("Could not decode video frame " + i + ".");
                        Bitmap scaled = scaleTo(decoded, width, height);
                        if (scaled != decoded && !decoded.isRecycled()) decoded.recycle();
                        decoded = scaled;
                    }
                    Bitmap swapped = null;
                    try {
                        swapped = processor.process(decoded, sourceImage, sourceFace);
                        Bitmap frameToEncode = swapped == null ? decoded : swapped;
                        queueBitmap(encoder, frameToEncode, timeUs);
                        encodedFrames++;
                    } finally {
                        if (swapped != null && !swapped.isRecycled()) swapped.recycle();
                        if (decoded != firstFrame && !decoded.isRecycled()) decoded.recycle();
                    }
                    drain(encoder, muxer, false, state);
                }
            }

            queueEndOfStream(encoder);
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
            if (outputFile.exists() && outputFile.length() == 0) outputFile.delete();
        }
        validatePlayableMp4(outputFile);
        return encodedFrames;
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
        int track = -1;
        boolean started;
        boolean eos;
        int outputSamples;
    }

    private static void queueBitmap(MediaCodec codec, Bitmap bitmap, long ptsUs) throws Exception {
        int index = codec.dequeueInputBuffer(10_000);
        if (index < 0) throw new IllegalStateException("Video encoder input buffer timed out.");
        android.media.Image image = codec.getInputImage(index);
        if (image == null) throw new IllegalStateException("Encoder did not provide a flexible YUV input image.");
        try {
            writeBitmapAsYuv420(bitmap, image);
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

    private static void queueEndOfStream(MediaCodec codec) throws Exception {
        int index = codec.dequeueInputBuffer(10_000);
        if (index < 0) throw new IllegalStateException("Video encoder did not accept end-of-stream.");
        codec.queueInputBuffer(index, 0, 0, 2_000_000L, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
    }

    private static void drain(MediaCodec codec, MediaMuxer muxer, boolean wait,
                              MuxState state) throws Exception {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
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

    private static void writeBitmapAsYuv420(Bitmap bitmap, android.media.Image image) {
        int width = bitmap.getWidth();
        int height = bitmap.getHeight();
        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
        android.media.Image.Plane[] planes = image.getPlanes();
        if (planes.length != 3) throw new IllegalStateException("Encoder did not expose three YUV planes.");
        ByteBuffer yBuffer = planes[0].getBuffer();
        ByteBuffer uBuffer = planes[1].getBuffer();
        ByteBuffer vBuffer = planes[2].getBuffer();
        int yRow = planes[0].getRowStride(), yPixel = planes[0].getPixelStride();
        int uRow = planes[1].getRowStride(), uPixel = planes[1].getPixelStride();
        int vRow = planes[2].getRowStride(), vPixel = planes[2].getPixelStride();

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int color = pixels[y * width + x];
                int r = (color >> 16) & 255, g = (color >> 8) & 255, b = color & 255;
                int yy = clamp((int) (0.299 * r + 0.587 * g + 0.114 * b));
                yBuffer.put(y * yRow + x * yPixel, (byte) yy);
            }
        }
        for (int y = 0; y < height; y += 2) {
            for (int x = 0; x < width; x += 2) {
                int rSum = 0, gSum = 0, bSum = 0, count = 0;
                for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
                    int color = pixels[(y + dy) * width + x + dx];
                    rSum += (color >> 16) & 255;
                    gSum += (color >> 8) & 255;
                    bSum += color & 255;
                    count++;
                }
                int r = rSum / count, g = gSum / count, b = bSum / count;
                int u = clamp((int) (-0.169 * r - 0.331 * g + 0.5 * b + 128));
                int v = clamp((int) (0.5 * r - 0.419 * g - 0.081 * b + 128));
                int cx = x / 2, cy = y / 2;
                uBuffer.put(cy * uRow + cx * uPixel, (byte) u);
                vBuffer.put(cy * vRow + cx * vPixel, (byte) v);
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
