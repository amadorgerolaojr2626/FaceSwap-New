package com.rate5.faceswapstudio;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.os.IBinder;
import android.provider.MediaStore;

import com.rate5.faceswapstudio.facefusion.ScrfdOutputDecoder;
import com.rate5.faceswapstudio.facefusion.VideoMp4Exporter;

import java.io.File;
import java.io.FileInputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public final class VideoExportForegroundService extends Service {
    private static final String CHANNEL_ID = "faceswap_video_export";
    private static final int NOTIFICATION_ID = 8701;
    private static final String ACTION_START = "com.rate5.faceswapstudio.action.START_EXPORT";
    private static final String ACTION_CANCEL = "com.rate5.faceswapstudio.action.CANCEL_EXPORT";
    public static final String ACTION_PROGRESS = "com.rate5.faceswapstudio.action.EXPORT_PROGRESS";
    public static final String EXTRA_PERCENT = "percent";
    public static final String EXTRA_MESSAGE = "message";
    public static final String EXTRA_RUNNING = "running";
    private static volatile ExportRequest pendingRequest;
    private static volatile boolean exportRunning;
    private static volatile int lastProgressPercent;
    private static volatile String lastProgressMessage = "No video export is running.";

    public static boolean isExportRunning() { return exportRunning; }
    public static int getLastProgressPercent() { return lastProgressPercent; }
    public static String getLastProgressMessage() { return lastProgressMessage; }

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicBoolean cancelled = new AtomicBoolean(false);
    private NotificationManager notifications;
    private File outputFile;

    private static final class ExportRequest {
        final Uri videoUri;
        final File detector, arcFace, swapper, landmark, mesh;
        final Bitmap source, firstFrame;
        final ScrfdOutputDecoder.Detection sourceFace, targetFace;
        final long startMs, endMs;
        final int fps;
        ExportRequest(Uri videoUri, File detector, File arcFace, File swapper, File landmark, File mesh,
                Bitmap source, ScrfdOutputDecoder.Detection sourceFace, Bitmap firstFrame,
                ScrfdOutputDecoder.Detection targetFace, long startMs, long endMs, int fps) {
            this.videoUri=videoUri; this.detector=detector; this.arcFace=arcFace; this.swapper=swapper;
            this.landmark=landmark; this.mesh=mesh; this.source=source; this.sourceFace=sourceFace;
            this.firstFrame=firstFrame; this.targetFace=targetFace; this.startMs=startMs;
            this.endMs=endMs; this.fps=fps;
        }
    }

    public static void cancelExport(Context context) {
        Intent intent = new Intent(context, VideoExportForegroundService.class).setAction(ACTION_CANCEL);
        context.startService(intent);
    }

    public static synchronized void startExport(Context context, Uri videoUri,
            File detector, File arcFace, File swapper, File landmark, File mesh,
            Bitmap source, ScrfdOutputDecoder.Detection sourceFace, Bitmap firstFrame,
            ScrfdOutputDecoder.Detection targetFace, long startMs, long endMs, int fps) {
        if (exportRunning || pendingRequest != null) throw new IllegalStateException("A video export is already running.");
        exportRunning = true;
        lastProgressPercent = 0;
        lastProgressMessage = "Preparing video export…";
        pendingRequest = new ExportRequest(videoUri, detector, arcFace, swapper, landmark, mesh,
                source, sourceFace, firstFrame, targetFace, startMs, endMs, fps);
        Intent intent = new Intent(context, VideoExportForegroundService.class).setAction(ACTION_START);
        if (Build.VERSION.SDK_INT >= 26) context.startForegroundService(intent);
        else context.startService(intent);
    }

    @Override public void onCreate() {
        super.onCreate();
        notifications = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel channel = new NotificationChannel(CHANNEL_ID,
                    "Video export", NotificationManager.IMPORTANCE_LOW);
            channel.setDescription("FaceSwap Studio background video processing");
            notifications.createNotificationChannel(channel);
        }
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_CANCEL.equals(intent.getAction())) {
            cancelled.set(true);
            updateNotification("Cancelling video export…", 0, 0, false);
            return START_NOT_STICKY;
        }
        ExportRequest request = pendingRequest;
        pendingRequest = null;
        if (request == null) {
            stopSelf(startId);
            return START_NOT_STICKY;
        }
        Notification initial = buildNotification("Preparing video export…", 0, 0, true);
        if (Build.VERSION.SDK_INT >= 35) {
            startForeground(NOTIFICATION_ID, initial, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING);
        } else if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIFICATION_ID, initial, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        } else {
            startForeground(NOTIFICATION_ID, initial);
        }
        worker.execute(() -> runExport(request));
        return START_NOT_STICKY;
    }

    private void runExport(ExportRequest r) {
        outputFile = new File(getCacheDir(), "faceswap-background-export.mp4");
        try {
            int frames = VideoMp4Exporter.exportSelectedSegment(getApplicationContext(), r.videoUri,
                    outputFile, r.detector, r.arcFace, r.swapper, r.landmark, r.mesh,
                    r.source, r.sourceFace, r.firstFrame, r.targetFace, 0.5f, 12,
                    r.startMs, r.endMs, r.fps, new VideoMp4Exporter.ProgressListener() {
                        @Override public void onProgress(int done, int total) {
                            int percent = total <= 0 ? 0 : Math.min(99, done * 100 / total);
                            updateNotification("Swapping frames… " + done + "/" + total, percent, 100, true);
                        }
                        @Override public boolean isCancelled() { return cancelled.get(); }
                    });
            if (cancelled.get()) throw new InterruptedException("Cancelled by user.");
            if (!outputFile.isFile() || outputFile.length() <= 0 || frames <= 0) {
                throw new IllegalStateException("The encoder did not create a playable MP4.");
            }
            Uri saved = saveToDownloads(outputFile);
            if (saved == null) throw new IllegalStateException("Could not save the MP4 to Downloads.");
            updateNotification("Video saved to Downloads/FaceSwap Studio", 100, 100, false);
            sendProgress("Completed — saved to Downloads/FaceSwap Studio", 100, false);
            notifications.notify(NOTIFICATION_ID + 1, buildFinishedNotification(
                    "Video export complete", "Saved to Downloads/FaceSwap Studio"));
        } catch (InterruptedException error) {
            if (outputFile != null && outputFile.exists()) outputFile.delete();
            updateNotification("Video export cancelled", 0, 0, false);
            sendProgress("Cancelled", 0, false);
            notifications.notify(NOTIFICATION_ID + 1, buildFinishedNotification(
                    "Video export cancelled", "The temporary export was discarded."));
        } catch (Exception error) {
            String detail = error.getClass().getSimpleName() + ": " + error.getMessage();
            updateNotification("Video export failed", 0, 0, false);
            sendProgress("Export failed: " + error.getMessage(), 0, false);
            notifications.notify(NOTIFICATION_ID + 1, buildFinishedNotification(
                    "Video export failed", detail.length() > 120 ? detail.substring(0, 117) + "…" : detail));
        } finally {
            stopForeground(true);
            stopSelf();
        }
    }

    private Uri saveToDownloads(File source) throws Exception {
        if (Build.VERSION.SDK_INT < 29) throw new IllegalStateException("Automatic Downloads saving requires Android 10+.");
        String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        ContentValues values = new ContentValues();
        values.put(MediaStore.MediaColumns.DISPLAY_NAME, "FaceSwap_" + stamp + ".mp4");
        values.put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4");
        values.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/FaceSwap Studio");
        values.put(MediaStore.MediaColumns.IS_PENDING, 1);
        Uri uri = getContentResolver().insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
        if (uri == null) throw new IllegalStateException("Could not create the Downloads file.");
        try (FileInputStream input = new FileInputStream(source);
             OutputStream output = getContentResolver().openOutputStream(uri, "w")) {
            if (output == null) throw new IllegalStateException("Could not open the Downloads file.");
            byte[] buffer = new byte[64 * 1024];
            int count;
            while ((count = input.read(buffer)) != -1) {
                if (cancelled.get()) throw new InterruptedException("Cancelled while saving.");
                output.write(buffer, 0, count);
            }
            output.flush();
        } catch (Exception error) {
            getContentResolver().delete(uri, null, null);
            throw error;
        }
        ContentValues ready = new ContentValues();
        ready.put(MediaStore.MediaColumns.IS_PENDING, 0);
        getContentResolver().update(uri, ready, null, null);
        return uri;
    }

    private Notification buildNotification(String message, int progress, int max, boolean ongoing) {
        Intent cancel = new Intent(this, VideoExportForegroundService.class).setAction(ACTION_CANCEL);
        PendingIntent cancelPending = PendingIntent.getService(this, 8702, cancel,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder builder = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL_ID) : new Notification.Builder(this);
        builder.setSmallIcon(android.R.drawable.stat_sys_download)
                .setContentTitle("FaceSwap Studio").setContentText(message)
                .setOnlyAlertOnce(true).setOngoing(ongoing)
                .setProgress(max, progress, max == 0 && ongoing);
        if (ongoing) builder.addAction(android.R.drawable.ic_menu_close_clear_cancel, "Cancel", cancelPending);
        return builder.build();
    }

    private Notification buildFinishedNotification(String title, String message) {
        Notification.Builder builder = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL_ID) : new Notification.Builder(this);
        return builder.setSmallIcon(android.R.drawable.stat_sys_download_done)
                .setContentTitle(title).setContentText(message).setAutoCancel(true).build();
    }

    private void updateNotification(String message, int progress, int max, boolean ongoing) {
        if (notifications != null) notifications.notify(NOTIFICATION_ID,
                buildNotification(message, progress, max, ongoing));
        int percent = max <= 0 ? 0 : Math.max(0, Math.min(100, progress * 100 / max));
        sendProgress(message, percent, ongoing);
    }

    private void sendProgress(String message, int percent, boolean running) {
        exportRunning = running;
        lastProgressPercent = Math.max(0, Math.min(100, percent));
        lastProgressMessage = message == null ? "Video export" : message;
        Intent update = new Intent(ACTION_PROGRESS);
        update.setPackage(getPackageName());
        update.putExtra(EXTRA_MESSAGE, message);
        update.putExtra(EXTRA_PERCENT, percent);
        update.putExtra(EXTRA_RUNNING, running);
        sendBroadcast(update);
    }

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public void onDestroy() {
        if (exportRunning) {
            exportRunning = false;
            lastProgressMessage = "Processing stopped. Reopen the video export to try again.";
            lastProgressPercent = 0;
        }
        cancelled.set(true);
        worker.shutdownNow();
        super.onDestroy();
    }
}
