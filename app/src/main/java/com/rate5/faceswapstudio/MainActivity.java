package com.rate5.faceswapstudio;

import android.app.Activity;
import android.Manifest;
import android.content.pm.PackageManager;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.ContentValues;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import android.provider.DocumentsContract;
import android.content.ClipboardManager;
import android.content.ClipData;
import android.database.Cursor;
import android.provider.OpenableColumns;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.ImageView;
import android.widget.RadioButton;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.ArrayAdapter;
import android.widget.VideoView;
import android.widget.ProgressBar;
import android.widget.MediaController;
import android.media.MediaMetadataRetriever;
import android.view.MotionEvent;
import android.view.ViewParent;

import com.rate5.faceswapstudio.facefusion.ModelAssetStore;
import com.rate5.faceswapstudio.facefusion.ScrfdFaceDetector;
import com.rate5.faceswapstudio.facefusion.ScrfdOutputDecoder;

import java.io.InputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.ArrayList;
import java.util.List;
import java.util.HashMap;
import java.util.Map;

/**
 * Local-only image selection screen for the FaceFusion Android port.
 * Face detection and still-image swapping are enabled only after compatible
 * local model assets are imported and manually selected faces are confirmed.
 */
public final class MainActivity extends Activity {
    private static final int REQUEST_SOURCE_IMAGE = 4201;
    private static final int REQUEST_TARGET_IMAGE = 4202;
    private static final int PREVIEW_MAX_EDGE = 960;
    private static final int WORKING_MAX_EDGE = 1600;
    private static final int REQUEST_SCRFD_MODEL = 4203;
    private static final int REQUEST_ARCFACE_MODEL = 4204;
    private static final int REQUEST_INSWAPPER_MODEL = 4205;
    private static final int REQUEST_SAVE_RESULT = 4206;
    private static final int REQUEST_TARGET_VIDEO = 4207;
    private static final int REQUEST_SAVE_VIDEO = 4208;
    private static final int REQUEST_ALL_MODELS = 4209;
    private static final int REQUEST_2DFAN4_MODEL = 4210;
    private static final int REQUEST_MEDIAPIPE_MODEL = 4211;
    private static final int REQUEST_MODEL_FOLDER = 4212;
    private static final int REQUEST_HAND_LANDMARKER_MODEL = 4213;
    private final ExecutorService modelExecutor = Executors.newSingleThreadExecutor();

    private Uri sourceUri;
    private Uri targetUri;
    private Uri targetVideoUri;
    private java.io.File pendingVideoExport;
    private Bitmap sourceBitmap;
    private Bitmap targetBitmap;
    private List<ScrfdOutputDecoder.Detection> sourceFaces = new ArrayList<>();
    private List<ScrfdOutputDecoder.Detection> targetFaces = new ArrayList<>();
    private int selectedSourceFace = -1;
    private int selectedTargetFace = -1;
    private ImageView sourcePreview;
    private ImageView targetPreview;
    private TextView sourceLabel;
    private TextView targetLabel;
    private TextView status;
    private Button chooseSourceButton;
    private Button chooseTargetButton;
    private Button chooseTargetVideoButton;
    private Button analyzeVideoButton;
    private Button processVideoFrameButton;
    private Button exportVideoButton;
    private ProgressBar videoExportProgress;
    private TextView videoExportProgressLabel;
    private Button cancelVideoExportButton;
    private android.content.BroadcastReceiver exportProgressReceiver;
    private SeekBar exportDurationSeekBar;
    private TextView exportDurationLabel;
    private SeekBar exportStartSeekBar;
    private SeekBar exportEndSeekBar;
    private TextView exportStartLabel;
    private TextView exportEndLabel;
    private VideoView videoPreview;
    private long selectedExportStartMs;
    private long selectedExportEndMs;
    private Spinner exportFpsSpinner;
    private long videoDurationMs;
    private long selectedExportDurationMs = 2000L;
    private Button detectButton;
    private Button chooseSourceFaceButton;
    private Button chooseTargetFaceButton;
    private Button swapButton;
    private Button saveButton;
    private ImageView resultPreview;
    private Bitmap resultBitmap;
    private CheckBox consent;
    private final Map<Integer, TextView> modelLabels = new HashMap<>();
    private TextView logView;
    private final StringBuilder diagnosticLog = new StringBuilder();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 4301);
        }

        ScrollView scroll = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(20), dp(28), dp(20), dp(28));
        scroll.addView(root);

        TextView title = new TextView(this);
        title.setText("FaceSwap Studio");
        title.setTextSize(28);
        title.setGravity(Gravity.CENTER);
        root.addView(title, matchWrap());

        TextView intro = new TextView(this);
        intro.setText("FaceFusion 3.9.2 • INSwapper • On-device processing\\nModel weights have separate licenses; INSwapper is marked non-commercial.");
        intro.setTextSize(14);
        intro.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams introParams = matchWrap();
        introParams.topMargin = dp(8);
        root.addView(intro, introParams);

        consent = new CheckBox(this);
        consent.setText("I have permission from everyone whose face appears in both images.");
        consent.setTextSize(14);
        LinearLayout.LayoutParams consentParams = matchWrap();
        consentParams.topMargin = dp(20);
        root.addView(consent, consentParams);
        consent.setOnCheckedChangeListener((button, checked) -> updateControls());

        root.addView(sectionTitle("1. Source face"));
        sourcePreview = previewView();
        root.addView(sourcePreview, previewParams());
        sourceLabel = label("No source image selected.");
        root.addView(sourceLabel, matchWrap());
        chooseSourceButton = new Button(this);
        chooseSourceButton.setText("Choose source image");
        chooseSourceButton.setOnClickListener(view -> chooseImage(REQUEST_SOURCE_IMAGE));
        root.addView(chooseSourceButton, matchWrap());

        root.addView(sectionTitle("2. Target image"));
        targetPreview = previewView();
        root.addView(targetPreview, previewParams());
        targetLabel = label("No target image selected.");
        root.addView(targetLabel, matchWrap());
        chooseTargetButton = new Button(this);
        chooseTargetButton.setText("Choose target image");
        chooseTargetButton.setOnClickListener(view -> chooseImage(REQUEST_TARGET_IMAGE));
        root.addView(chooseTargetButton, matchWrap());
        LinearLayout videoPanel = verticalPanel();
        chooseTargetVideoButton = new Button(this);
        chooseTargetVideoButton.setText("Choose target MP4 video");
        chooseTargetVideoButton.setOnClickListener(view -> chooseTargetVideo());
        videoPanel.addView(chooseTargetVideoButton, matchWrap());
        TextView videoSettingsTitle = sectionTitle("Video Swap Settings");
        videoPanel.addView(videoSettingsTitle);
        TextView videoSettings = label("Mirrors the approved Image Swap configuration: MediaPipe 478 landmarks, ArcFace + INSwapper, swap strength 0.50, 12 px feather, target-aware skin-color matching, and the same face-mask compositing and restrained detail sharpening. Video-only tracking stabilizes the selected face between frames.");
        videoPanel.addView(videoSettings, matchWrap());
        TextView previewTitle = sectionTitle("Video preview");
        videoPanel.addView(previewTitle);
        videoPreview = new VideoView(this);
        int previewHeight = (int) (220 * getResources().getDisplayMetrics().density);
        videoPanel.addView(videoPreview, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, previewHeight));
        MediaController videoController = new MediaController(this);
        videoPreview.setMediaController(videoController);
        videoController.setAnchorView(videoPreview);
        TextView durationTitle = sectionTitle("Choose the section to swap");
        videoPanel.addView(durationTitle);
        exportStartLabel = label("Start: 0s");
        videoPanel.addView(exportStartLabel, matchWrap());
        exportStartSeekBar = new SeekBar(this);
        exportStartSeekBar.setMax(1000);
        exportStartSeekBar.setMinHeight(dp(40));
        exportStartSeekBar.setPadding(dp(8), dp(8), dp(8), dp(8));
        exportStartSeekBar.setEnabled(false);
        makeSeekBarDraggable(exportStartSeekBar);
        exportStartSeekBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar bar, int progress, boolean fromUser) {
                if (videoDurationMs <= 0) return;
                selectedExportStartMs = Math.round(videoDurationMs * progress / 1000.0);
                if (selectedExportEndMs - selectedExportStartMs < 2000L) {
                    selectedExportEndMs = Math.min(videoDurationMs, selectedExportStartMs + 2000L);
                    if (selectedExportEndMs - selectedExportStartMs < 2000L) {
                        selectedExportStartMs = Math.max(0L, selectedExportEndMs - 2000L);
                    }
                    if (exportEndSeekBar != null) exportEndSeekBar.setProgress(
                            (int) Math.round(selectedExportEndMs * 1000.0 / videoDurationMs));
                }
                updateVideoRangeLabels();
                if (fromUser) {
                    selectedTargetFace = -1;
                    targetFaces.clear();
                    if (chooseTargetFaceButton != null) chooseTargetFaceButton.setEnabled(false);
                    if (processVideoFrameButton != null) processVideoFrameButton.setEnabled(false);
                    if (exportVideoButton != null) exportVideoButton.setEnabled(false);
                    setStatus("Start point changed. Analyze this section again before swapping or exporting.");
                }
            }
            @Override public void onStartTrackingTouch(SeekBar bar) { }
            @Override public void onStopTrackingTouch(SeekBar bar) {
                if (videoPreview != null) {
                    videoPreview.pause();
                    videoPreview.seekTo((int) selectedExportStartMs);
                }
            }
        });
        videoPanel.addView(exportStartSeekBar, matchWrap());
        exportEndLabel = label("End: 2s");
        videoPanel.addView(exportEndLabel, matchWrap());
        exportEndSeekBar = new SeekBar(this);
        exportEndSeekBar.setMax(1000);
        exportEndSeekBar.setMinHeight(dp(40));
        exportEndSeekBar.setPadding(dp(8), dp(8), dp(8), dp(8));
        exportEndSeekBar.setEnabled(false);
        makeSeekBarDraggable(exportEndSeekBar);
        exportEndSeekBar.setProgress(1000);
        exportEndSeekBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar bar, int progress, boolean fromUser) {
                if (videoDurationMs <= 0) return;
                selectedExportEndMs = Math.round(videoDurationMs * progress / 1000.0);
                if (selectedExportEndMs - selectedExportStartMs < 2000L) {
                    selectedExportEndMs = Math.min(videoDurationMs, selectedExportStartMs + 2000L);
                    if (selectedExportEndMs - selectedExportStartMs < 2000L) {
                        selectedExportStartMs = Math.max(0L, selectedExportEndMs - 2000L);
                        if (exportStartSeekBar != null) exportStartSeekBar.setProgress(
                                (int) Math.round(selectedExportStartMs * 1000.0 / videoDurationMs));
                    }
                }
                updateVideoRangeLabels();
            }
            @Override public void onStartTrackingTouch(SeekBar bar) { }
            @Override public void onStopTrackingTouch(SeekBar bar) { }
        });
        videoPanel.addView(exportEndSeekBar, matchWrap());
        exportDurationLabel = label("Selected duration: 2 seconds");
        videoPanel.addView(exportDurationLabel, matchWrap());
        TextView fpsTitle = sectionTitle("Export frame rate");
        videoPanel.addView(fpsTitle);
        exportFpsSpinner = new Spinner(this);
        ArrayAdapter<String> fpsAdapter = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, new String[]{"5 FPS — quick test", "24 FPS — final"});
        fpsAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        exportFpsSpinner.setAdapter(fpsAdapter);
        exportFpsSpinner.setSelection(0);
        videoPanel.addView(exportFpsSpinner, matchWrap());
        analyzeVideoButton = new Button(this);
        analyzeVideoButton.setText("Analyze video (720p, 5 fps sampling)");
        analyzeVideoButton.setEnabled(false);
        analyzeVideoButton.setOnClickListener(view -> analyzeSelectedVideo());
        videoPanel.addView(analyzeVideoButton, matchWrap());
        processVideoFrameButton = new Button(this);
        processVideoFrameButton.setText("Swap selected first video frame");
        processVideoFrameButton.setEnabled(false);
        processVideoFrameButton.setOnClickListener(view -> processSelectedVideoFrame());
        videoPanel.addView(processVideoFrameButton, matchWrap());
        exportVideoButton = new Button(this);
        exportVideoButton.setText("Export selected video duration (5 or 24 FPS)");
        exportVideoButton.setEnabled(false);
        exportVideoButton.setOnClickListener(view -> exportSelectedVideo());
        videoPanel.addView(exportVideoButton, matchWrap());

        videoExportProgressLabel = label("Export progress: waiting");
        videoPanel.addView(videoExportProgressLabel, matchWrap());
        videoExportProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        videoExportProgress.setMax(100);
        videoExportProgress.setProgress(0);
        videoPanel.addView(videoExportProgress, matchWrap());
        cancelVideoExportButton = new Button(this);
        cancelVideoExportButton.setText("Cancel Processing");
        cancelVideoExportButton.setEnabled(false);
        cancelVideoExportButton.setOnClickListener(view -> VideoExportForegroundService.cancelExport(this));
        videoPanel.addView(cancelVideoExportButton, matchWrap());

        videoPanel.setVisibility(View.GONE);
        addCollapsibleSection(root, "Video swap workspace", "Choose a video, preview it, set the section, analyze, swap a frame, and export.", videoPanel);
        LinearLayout modelPanel = verticalPanel();
        Button installModelFolderButton = new Button(this);
        installModelFolderButton.setText("Choose Model Folder");
        installModelFolderButton.setAllCaps(false);
        installModelFolderButton.setOnClickListener(view -> chooseModelFolder());
        modelPanel.addView(installModelFolderButton, matchWrap());
        TextView batchHint = label("Choose the folder containing your model files. FaceSwap Studio scans the folder and its subfolders, identifies every supported model, validates each file, and installs the models it recognizes. You only need this one button.");
        modelPanel.addView(batchHint, matchWrap());

        modelPanel.setVisibility(View.GONE);
        addCollapsibleSection(root, "Model manager", "Install or update the local AI models used by the app.", modelPanel);

        root.addView(sectionTitle("4. Face selection and swap"));
        detectButton = new Button(this);
        detectButton.setText("Detect faces");
        detectButton.setEnabled(false);
        detectButton.setOnClickListener(view -> detectFaces());
        root.addView(detectButton, matchWrap());
        chooseSourceFaceButton = new Button(this);
        chooseSourceFaceButton.setText("Select source face");
        chooseSourceFaceButton.setEnabled(false);
        chooseSourceFaceButton.setOnClickListener(view -> showFaceChoices(true));
        root.addView(chooseSourceFaceButton, matchWrap());
        chooseTargetFaceButton = new Button(this);
        chooseTargetFaceButton.setText("Select target face");
        chooseTargetFaceButton.setEnabled(false);
        chooseTargetFaceButton.setOnClickListener(view -> showFaceChoices(false));
        root.addView(chooseTargetFaceButton, matchWrap());
        swapButton = new Button(this);
        swapButton.setText("Swap selected faces");
        swapButton.setEnabled(false);
        swapButton.setOnClickListener(view -> runSelectedFaceSwap());
        root.addView(swapButton, matchWrap());

        root.addView(sectionTitle("5. Result"));
        resultPreview = previewView();
        root.addView(resultPreview, previewParams());
        saveButton = new Button(this);
        saveButton.setText("Save result image");
        saveButton.setEnabled(false);
        saveButton.setOnClickListener(view -> chooseSaveLocation());
        root.addView(saveButton, matchWrap());

        status = label("Select both images, acknowledge permission, and install the three required models.");
        LinearLayout.LayoutParams statusParams = matchWrap();
        statusParams.topMargin = dp(14);
        root.addView(status, statusParams);

        LinearLayout diagnosticsPanel = verticalPanel();
        TextView logHint = label("Recent app events and error details. Logs remain on this screen until it closes.");
        diagnosticsPanel.addView(logHint, matchWrap());
        logView = label("No diagnostic events yet.");
        logView.setTextIsSelectable(true);
        logView.setTextSize(12);
        logView.setPadding(dp(10), dp(10), dp(10), dp(10));
        logView.setBackgroundColor(0xffeeeeee);
        LinearLayout.LayoutParams logParams = matchWrap();
        logParams.topMargin = dp(6);
        diagnosticsPanel.addView(logView, logParams);
        Button copyLogsButton = new Button(this);
        copyLogsButton.setText("Copy diagnostic logs");
        copyLogsButton.setOnClickListener(view -> copyDiagnosticLogs());
        diagnosticsPanel.addView(copyLogsButton, matchWrap());

        diagnosticsPanel.setVisibility(View.GONE);
        addCollapsibleSection(root, "Diagnostics", "View recent app events and copy logs when troubleshooting.", diagnosticsPanel);

        TextView privacy = label("Privacy: images are selected through Android's document picker and are processed locally. This app does not request internet access. Use only consensual, non-explicit face swaps. The checkbox is an acknowledgement, not proof of consent.");
        LinearLayout.LayoutParams privacyParams = matchWrap();
        privacyParams.topMargin = dp(22);
        root.addView(privacy, privacyParams);

        setContentView(scroll);
        exportProgressReceiver = new android.content.BroadcastReceiver() {
            @Override public void onReceive(android.content.Context context, Intent intent) {
                if (!VideoExportForegroundService.ACTION_PROGRESS.equals(intent.getAction())) return;
                int percent = intent.getIntExtra(VideoExportForegroundService.EXTRA_PERCENT, 0);
                String message = intent.getStringExtra(VideoExportForegroundService.EXTRA_MESSAGE);
                boolean running = intent.getBooleanExtra(VideoExportForegroundService.EXTRA_RUNNING, false);
                if (videoExportProgress != null) videoExportProgress.setProgress(Math.max(0, Math.min(100, percent)));
                if (videoExportProgressLabel != null) videoExportProgressLabel.setText(
                        (message == null ? "Video export" : message) + "  " + percent + "%");
                if (cancelVideoExportButton != null) cancelVideoExportButton.setEnabled(running);
                if (exportVideoButton != null) exportVideoButton.setEnabled(!running);
            }
        };
        android.content.IntentFilter exportFilter = new android.content.IntentFilter(VideoExportForegroundService.ACTION_PROGRESS);
        if (Build.VERSION.SDK_INT >= 33) registerReceiver(exportProgressReceiver, exportFilter, RECEIVER_NOT_EXPORTED);
        else registerReceiver(exportProgressReceiver, exportFilter);
        updateControls();
    }

    @Override
    protected void onDestroy() {
        if (exportProgressReceiver != null) {
            try { unregisterReceiver(exportProgressReceiver); } catch (IllegalArgumentException ignored) { }
        }
        super.onDestroy();
    }

    private void chooseImage(int requestCode) {
        if (consent == null || !consent.isChecked()) {
            setStatus("Please acknowledge that you have permission from everyone shown before selecting media.");
            return;
        }
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("image/*");
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, requestCode);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQUEST_ALL_MODELS) {
            if (resultCode == RESULT_OK && data != null) installSelectedModelBatch(data);
            else appendLog("Bulk model selection cancelled.");
            return;
        }
        if (requestCode == REQUEST_MODEL_FOLDER) {
            if (resultCode == RESULT_OK && data != null && data.getData() != null) {
                Uri treeUri = data.getData();
                try {
                    getContentResolver().takePersistableUriPermission(
                            treeUri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
                } catch (SecurityException ignored) { }
                scanAndInstallModelFolder(treeUri);
            } else {
                appendLog("Model folder selection cancelled.");
            }
            return;
        }
        if (resultCode != RESULT_OK || data == null || data.getData() == null) {
            if (requestCode == REQUEST_SCRFD_MODEL || requestCode == REQUEST_ARCFACE_MODEL
                    || requestCode == REQUEST_INSWAPPER_MODEL || requestCode == REQUEST_2DFAN4_MODEL
                    || requestCode == REQUEST_MEDIAPIPE_MODEL) {
                appendLog("Model picker cancelled or returned no file (request " + requestCode + ").");
            }
            return;
        }
        Uri uri = data.getData();
        appendLog("File selected for request " + requestCode + ": " + getDisplayName(uri));
        if (requestCode == REQUEST_SAVE_RESULT) {
            saveResultToUri(uri);
            return;
        }
        if (requestCode == REQUEST_SAVE_VIDEO) {
            saveVideoToUri(uri);
            return;
        }
        if (requestCode == REQUEST_TARGET_VIDEO) {
            try { getContentResolver().takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION); }
            catch (SecurityException ignored) { }
            targetVideoUri = uri;
            videoDurationMs = 0L;
            selectedExportStartMs = 0L;
            selectedExportEndMs = 0L;
            exportStartSeekBar.setProgress(0);
            exportEndSeekBar.setProgress(1000);
            exportStartSeekBar.setEnabled(false);
            exportEndSeekBar.setEnabled(false);
            updateVideoRangeLabels();
            if (videoPreview != null) {
                videoPreview.setVideoURI(uri);
                videoPreview.seekTo(0);
            }
            setStatus("Video selected. Reading its duration so you can drag the start and end markers…");
            loadSelectedVideoDuration(uri);
            updateControls();
            return;
        }
        if (requestCode == REQUEST_SCRFD_MODEL || requestCode == REQUEST_ARCFACE_MODEL
                || requestCode == REQUEST_INSWAPPER_MODEL || requestCode == REQUEST_2DFAN4_MODEL
                || requestCode == REQUEST_MEDIAPIPE_MODEL) {
            installModel(uri, requestCode);
            return;
        }
        try {
            getContentResolver().takePersistableUriPermission(
                    uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException ignored) {
            // Some document providers grant only a temporary read permission.
        }

        try {
            Bitmap preview = decodePreview(uri);
            if (requestCode == REQUEST_SOURCE_IMAGE) {
                sourceUri = uri;
                sourceBitmap = null;
                resultBitmap = null;
                resultPreview.setImageDrawable(null);
                saveButton.setEnabled(false);
                sourceFaces.clear();
                selectedSourceFace = -1;
                sourcePreview.setImageBitmap(preview);
                sourceLabel.setText("Source image selected.");
            } else if (requestCode == REQUEST_TARGET_IMAGE) {
                targetUri = uri;
                targetBitmap = null;
                resultBitmap = null;
                resultPreview.setImageDrawable(null);
                saveButton.setEnabled(false);
                targetFaces.clear();
                selectedTargetFace = -1;
                targetPreview.setImageBitmap(preview);
                targetLabel.setText("Target image selected.");
            } else {
                return;
            }
            setStatus("Image selected locally. Install the models, then run face detection.");
            updateControls();
        } catch (Exception error) {
            setStatus("Could not open image: " + error.getMessage());
        }
    }

    private Bitmap decodeWorkingImage(Uri uri) throws Exception {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            if (input == null) throw new IllegalStateException("Could not open image.");
            BitmapFactory.decodeStream(input, null, bounds);
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw new IllegalArgumentException("Selected file is not a readable image.");
        }
        int sample = 1;
        while (Math.max(bounds.outWidth / sample, bounds.outHeight / sample) > WORKING_MAX_EDGE) {
            sample *= 2;
        }
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inSampleSize = sample;
        options.inPreferredConfig = Bitmap.Config.ARGB_8888;
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            if (input == null) throw new IllegalStateException("Could not reopen image.");
            Bitmap bitmap = BitmapFactory.decodeStream(input, null, options);
            if (bitmap == null) throw new IllegalArgumentException("Could not decode image.");
            return bitmap;
        }
    }

    private void chooseTargetVideo() {
        if (consent == null || !consent.isChecked()) {
            setStatus("Please acknowledge permission from everyone shown before selecting video.");
            return;
        }
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        // Use the broad video MIME type: some Android document providers do not
        // advertise MP4 files under the exact video/mp4 filter.
        intent.setType("video/*");
        intent.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {
                "video/mp4", "video/3gpp", "video/webm", "video/quicktime"
        });
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        try {
            setStatus("Opening Android video picker…");
            startActivityForResult(intent, REQUEST_TARGET_VIDEO);
        } catch (android.content.ActivityNotFoundException | SecurityException pickerError) {
            appendLog("Document video picker unavailable: " + pickerError.getClass().getSimpleName());
            try {
                Intent fallback = new Intent(Intent.ACTION_GET_CONTENT);
                fallback.addCategory(Intent.CATEGORY_OPENABLE);
                fallback.setType("video/*");
                fallback.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                startActivityForResult(fallback, REQUEST_TARGET_VIDEO);
                setStatus("Opening alternate Android video picker…");
            } catch (Exception fallbackError) {
                setStatus("Could not open a video picker: " + fallbackError.getClass().getSimpleName()
                        + ". Try updating Files by Google or your phone's file manager.");
                appendLog("Fallback video picker failed: " + fallbackError.getMessage());
            }
        }
    }

    private void makeSeekBarDraggable(SeekBar seekBar) {
        seekBar.setOnTouchListener((view, event) -> {
            ViewParent parent = view.getParent();
            if (event.getAction() == MotionEvent.ACTION_DOWN
                    || event.getAction() == MotionEvent.ACTION_MOVE) {
                if (parent != null) parent.requestDisallowInterceptTouchEvent(true);
            } else if (event.getAction() == MotionEvent.ACTION_UP
                    || event.getAction() == MotionEvent.ACTION_CANCEL) {
                if (parent != null) parent.requestDisallowInterceptTouchEvent(false);
            }
            return false;
        });
    }

    private void loadSelectedVideoDuration(Uri uri) {
        modelExecutor.execute(() -> {
            MediaMetadataRetriever retriever = new MediaMetadataRetriever();
            long duration = 0L;
            String failure = null;
            try {
                retriever.setDataSource(getApplicationContext(), uri);
                String value = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
                if (value != null) duration = Long.parseLong(value);
                if (duration <= 0L) failure = "Android could not read this video's duration.";
            } catch (Exception error) {
                failure = "Could not read video duration: " + describeError(error);
            } finally {
                try { retriever.release(); } catch (Exception ignored) { }
            }
            final long foundDuration = duration;
            final String errorMessage = failure;
            runOnUiThread(() -> {
                if (targetVideoUri == null || !targetVideoUri.equals(uri)) return;
                if (foundDuration <= 0L) {
                    setStatus(errorMessage == null ? "Could not read video duration." : errorMessage);
                    appendLog(errorMessage == null ? "Video duration unavailable." : errorMessage);
                    return;
                }
                videoDurationMs = foundDuration;
                selectedExportStartMs = 0L;
                selectedExportEndMs = foundDuration;
                exportStartSeekBar.setProgress(0);
                exportEndSeekBar.setProgress(1000);
                exportStartSeekBar.setEnabled(true);
                exportEndSeekBar.setEnabled(true);
                updateVideoRangeLabels();
                setStatus("Video ready (" + formatDuration(foundDuration)
                        + "). Drag the Start and End sliders to choose the section, then analyze.");
            });
        });
    }

    private void analyzeSelectedVideo() {
        if (!consent.isChecked() || targetVideoUri == null || sourceUri == null) {
            setStatus("Select a source image and target MP4 first.");
            return;
        }
        java.io.File detectorFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.SCRFD);
        if (!detectorFile.isFile()) {
            setStatus("Install the SCRFD detector model first.");
            return;
        }
        analyzeVideoButton.setEnabled(false);
        final long analysisStartMs = selectedExportStartMs;
        setStatus("Sampling 2 seconds from " + formatDuration(analysisStartMs)
                + " and tracking faces locally…");
        modelExecutor.execute(() -> {
            Bitmap source = null;
            try (ScrfdFaceDetector detector = new ScrfdFaceDetector(
                    detectorFile.getAbsolutePath(), 640, 640)) {
                source = decodeWorkingImage(sourceUri);
                List<ScrfdOutputDecoder.Detection> foundSource = detector.detect(source, 0.5f);
                if (foundSource.isEmpty()) {
                    throw new IllegalStateException("No face found in the source image.");
                }
                com.rate5.faceswapstudio.facefusion.VideoFrameAnalyzer.Result result =
                        com.rate5.faceswapstudio.facefusion.VideoFrameAnalyzer.analyze(
                                getApplicationContext(), targetVideoUri, detector, analysisStartMs);
                Bitmap finalSource = source;
                runOnUiThread(() -> {
                    sourceBitmap = finalSource;
                    sourceFaces = foundSource;
                    targetBitmap = result.firstFrame;
                    targetFaces = result.firstFrameFaces;
                    videoDurationMs = result.durationMs;
                    selectedExportStartMs = Math.min(selectedExportStartMs, Math.max(0L, videoDurationMs - 200L));
                    selectedExportEndMs = Math.min(videoDurationMs,
                            Math.max(selectedExportStartMs + 200L, selectedExportEndMs));
                    exportStartSeekBar.setEnabled(videoDurationMs > 0L);
                    exportEndSeekBar.setEnabled(videoDurationMs > 0L);
                    if (videoDurationMs > 0L) {
                        exportStartSeekBar.setProgress((int) Math.round(selectedExportStartMs * 1000.0 / videoDurationMs));
                        exportEndSeekBar.setProgress((int) Math.round(selectedExportEndMs * 1000.0 / videoDurationMs));
                    }
                    updateVideoRangeLabels();
                    selectedSourceFace = -1;
                    selectedTargetFace = -1;
                    sourcePreview.setImageBitmap(finalSource);
                    targetPreview.setImageBitmap(result.firstFrame);
                    resultBitmap = null;
                    resultPreview.setImageDrawable(null);
                    saveButton.setEnabled(false);
                    chooseSourceFaceButton.setEnabled(!foundSource.isEmpty());
                    chooseTargetFaceButton.setEnabled(!result.firstFrameFaces.isEmpty());
                    setStatus("Video analysis complete: " + result.framesAnalyzed
                            + " frames sampled, " + result.framesWithFaces
                            + " frames contained faces, " + result.trackMatches
                            + " consecutive face-track matches. Duration: "
                            + result.durationMs + " ms. Select source and target faces.");
                    appendLog("MP4 frame sampling completed locally; no video was modified or exported.");
                    updateControls();
                });
            } catch (Exception error) {
                if (source != null && source != sourceBitmap && !source.isRecycled()) source.recycle();
                runOnUiThread(() -> {
                    setStatus("Video analysis failed: " + error.getClass().getSimpleName()
                            + ": " + error.getMessage());
                    updateControls();
                });
            }
        });
    }


    private void processSelectedVideoFrame() {
        if (!consent.isChecked() || sourceUri == null || targetVideoUri == null
                || sourceBitmap == null || targetBitmap == null
                || selectedSourceFace < 0 || selectedTargetFace < 0) {
            setStatus("Analyze the video, then select a source face and target face first.");
            return;
        }
        java.io.File detectorFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.SCRFD);
        java.io.File arcFaceFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.ARCFACE);
        java.io.File swapperFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.INSWAPPER);
        java.io.File landmarkFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.TWODFAN4);
        java.io.File meshFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.FACE_MESH);
        if (!detectorFile.isFile() || !arcFaceFile.isFile() || !swapperFile.isFile()) {
            setStatus("Install all three FaceFusion models before processing a video frame.");
            return;
        }
        if (!meshFile.isFile()) {
            setStatus("Install the same MediaPipe Face Mesh 478 model used by Image Swap before starting video.");
            return;
        }
        final Bitmap source = sourceBitmap;
        final Bitmap firstFrame = targetBitmap;
        final ScrfdOutputDecoder.Detection sourceFace = sourceFaces.get(selectedSourceFace);
        final ScrfdOutputDecoder.Detection targetFace = targetFaces.get(selectedTargetFace);
        processVideoFrameButton.setEnabled(false);
        setStatus(meshFile.isFile()
                ? "Using the same MediaPipe 478 + ArcFace + INSwapper image-swap pipeline and blend settings for this video frame…"
                : landmarkFile.isFile()
                    ? "MediaPipe model missing; using the optional 68-point video fallback…"
                    : "Dense landmark models missing; using five-point fallback…");
        modelExecutor.execute(() -> {
            Bitmap swapped = null;
            try (com.rate5.faceswapstudio.facefusion.VideoFrameSwapProcessor processor =
                    new com.rate5.faceswapstudio.facefusion.VideoFrameSwapProcessor(
                            getApplicationContext(), meshFile, detectorFile, arcFaceFile,
                            swapperFile, swapperFile, landmarkFile, firstFrame,
                            targetFace, 0.5f, 12)) {
                swapped = processor.process(firstFrame, source, sourceFace);
                if (swapped == null) {
                    throw new IllegalStateException("The selected target face could not be matched confidently in this frame.");
                }
                Bitmap finalSwapped = swapped;
                runOnUiThread(() -> {
                    resultBitmap = finalSwapped;
                    resultPreview.setImageBitmap(finalSwapped);
                    saveButton.setEnabled(true);
                    setStatus("Video-frame swap test succeeded. This is a still-frame preview only; MP4 encoding and audio preservation are not implemented yet.");
                    appendLog("Video frame inference and FaceFusion compositing succeeded; no MP4 was exported.");
                    updateControls();
                });
            } catch (Exception error) {
                if (swapped != null && swapped != resultBitmap && !swapped.isRecycled()) swapped.recycle();
                runOnUiThread(() -> {
                    setStatus("Video-frame swap failed: " + error.getClass().getSimpleName()
                            + ": " + error.getMessage());
                    updateControls();
                });
            }
        });
    }

    private void exportSelectedVideo() {
        if (!consent.isChecked() || targetVideoUri == null || sourceBitmap == null
                || targetBitmap == null || selectedSourceFace < 0 || selectedTargetFace < 0) {
            setStatus("Analyze the video and select both faces before exporting.");
            return;
        }
        java.io.File detectorFile = ModelAssetStore.getInstalledFile(getApplicationContext(), ModelAssetStore.Asset.SCRFD);
        java.io.File arcFaceFile = ModelAssetStore.getInstalledFile(getApplicationContext(), ModelAssetStore.Asset.ARCFACE);
        java.io.File swapperFile = ModelAssetStore.getInstalledFile(getApplicationContext(), ModelAssetStore.Asset.INSWAPPER);
        java.io.File landmarkFile = ModelAssetStore.getInstalledFile(getApplicationContext(), ModelAssetStore.Asset.TWODFAN4);
        java.io.File meshFile = ModelAssetStore.getInstalledFile(getApplicationContext(), ModelAssetStore.Asset.FACE_MESH);
        if (!detectorFile.isFile() || !arcFaceFile.isFile() || !swapperFile.isFile() || !meshFile.isFile()) {
            setStatus("Install SCRFD, ArcFace, INSwapper, and MediaPipe Face Mesh models before exporting.");
            return;
        }
        exportVideoButton.setEnabled(false);
        processVideoFrameButton.setEnabled(false);
        final long startMs = selectedExportStartMs;
        final long endMs = selectedExportEndMs > startMs ? selectedExportEndMs : Math.min(videoDurationMs, startMs + 2000L);
        final int fps = exportFpsSpinner != null && exportFpsSpinner.getSelectedItemPosition() == 1 ? 24 : 5;
        try {
            VideoExportForegroundService.startExport(this, targetVideoUri,
                    detectorFile, arcFaceFile, swapperFile, landmarkFile, meshFile,
                    sourceBitmap, sourceFaces.get(selectedSourceFace), targetBitmap,
                    targetFaces.get(selectedTargetFace), startMs, endMs, fps);
            setStatus("Video export is running in the background. Progress appears here and in the notification.");
            if (videoExportProgressLabel != null) videoExportProgressLabel.setText("Preparing export… 0%");
            if (videoExportProgress != null) videoExportProgress.setProgress(0);
            if (cancelVideoExportButton != null) cancelVideoExportButton.setEnabled(true);
            appendLog("Started foreground-service video export at " + fps + " FPS.");
        } catch (Exception error) {
            exportVideoButton.setEnabled(true);
            processVideoFrameButton.setEnabled(true);
            setStatus("Could not start background export: " + error.getMessage());
            appendLog("Foreground service start failed: " + describeError(error));
        }
    }

    private void updateVideoRangeLabels() {
        long duration = Math.max(0L, selectedExportEndMs - selectedExportStartMs);
        if (exportStartLabel != null) exportStartLabel.setText("Start: " + formatDuration(selectedExportStartMs));
        if (exportEndLabel != null) exportEndLabel.setText("End: " + formatDuration(selectedExportEndMs));
        if (exportDurationLabel != null) exportDurationLabel.setText(
                "Selected duration: " + formatDuration(duration)
                + ". Analyze again after changing the start point to refresh face selection.");
    }

    private String formatDuration(long durationMs) {
        long totalSeconds = Math.max(0, durationMs / 1000L);
        long minutes = totalSeconds / 60L;
        long seconds = totalSeconds % 60L;
        return minutes > 0 ? minutes + "m " + seconds + "s" : seconds + "s";
    }

    private void autoSaveVideoToDownloads(java.io.File sourceFile) {
        Uri savedUri = null;
        try {
            if (sourceFile == null || !sourceFile.isFile() || sourceFile.length() <= 0) {
                throw new IllegalStateException("The completed MP4 file is missing or empty.");
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                String stamp = new java.text.SimpleDateFormat("yyyyMMdd_HHmmss", java.util.Locale.US)
                        .format(new java.util.Date());
                ContentValues values = new ContentValues();
                values.put(MediaStore.MediaColumns.DISPLAY_NAME, "FaceSwap_" + stamp + ".mp4");
                values.put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4");
                values.put(MediaStore.MediaColumns.RELATIVE_PATH,
                        Environment.DIRECTORY_DOWNLOADS + "/FaceSwap Studio");
                values.put(MediaStore.MediaColumns.IS_PENDING, 1);
                savedUri = getContentResolver().insert(
                        MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
                if (savedUri == null) throw new IllegalStateException("Android could not create the Downloads file.");
                try (java.io.InputStream input = new java.io.FileInputStream(sourceFile);
                     java.io.OutputStream output = getContentResolver().openOutputStream(savedUri, "w")) {
                    if (output == null) throw new IllegalStateException("Could not open the Downloads file.");
                    byte[] buffer = new byte[64 * 1024];
                    int read;
                    while ((read = input.read(buffer)) != -1) output.write(buffer, 0, read);
                    output.flush();
                }
                ContentValues ready = new ContentValues();
                ready.put(MediaStore.MediaColumns.IS_PENDING, 0);
                getContentResolver().update(savedUri, ready, null, null);
            } else {
                throw new IllegalStateException("Automatic Downloads saving requires Android 10 or newer; use Save As on older Android versions.");
            }
            Uri finalUri = savedUri;
            runOnUiThread(() -> {
                setStatus("Video saved automatically to Downloads/FaceSwap Studio.");
                appendLog("Saved completed MP4 to Downloads: " + finalUri);
            });
        } catch (Exception error) {
            if (savedUri != null) {
                try { getContentResolver().delete(savedUri, null, null); } catch (Exception ignored) { }
            }
            String detail = error.getClass().getSimpleName() + ": " + error.getMessage();
            runOnUiThread(() -> {
                appendLog("Automatic Downloads save failed: " + detail);
                setStatus("Video export finished, but automatic saving failed: " + detail);
            });
        }
    }

    private void saveVideoToUri(Uri uri) {
        if (pendingVideoExport == null || !pendingVideoExport.isFile() || uri == null) {
            setStatus("No completed MP4 is waiting to be saved.");
            return;
        }
        try (java.io.InputStream input = new java.io.FileInputStream(pendingVideoExport);
             java.io.OutputStream output = getContentResolver().openOutputStream(uri)) {
            if (output == null) throw new IllegalStateException("Could not open the selected destination.");
            byte[] buffer = new byte[64 * 1024];
            int read;
            while ((read = input.read(buffer)) != -1) output.write(buffer, 0, read);
            output.flush();
            setStatus("Test MP4 saved. It is silent and contains only the first 2 seconds at 5 fps.");
            appendLog("Saved exported MP4 to the selected document location.");
        } catch (Exception error) {
            setStatus("Could not save MP4: " + error.getMessage());
            appendLog("Saving MP4 failed: " + describeError(error));
        }
    }

    private void detectFaces() {
        if (sourceUri == null || targetUri == null || !consent.isChecked()) return;
        java.io.File detectorFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.SCRFD);
        if (!detectorFile.isFile()) {
            setStatus("Install the SCRFD detector model first.");
            return;
        }
        detectButton.setEnabled(false);
        setStatus("Loading images and detecting faces on this device…");
        modelExecutor.execute(() -> {
            Bitmap source = null;
            Bitmap target = null;
            try (ScrfdFaceDetector detector = new ScrfdFaceDetector(
                    detectorFile.getAbsolutePath(), 640, 640)) {
                source = decodeWorkingImage(sourceUri);
                target = decodeWorkingImage(targetUri);
                List<ScrfdOutputDecoder.Detection> foundSource = detector.detect(source, 0.5f);
                List<ScrfdOutputDecoder.Detection> foundTarget = detector.detect(target, 0.5f);
                Bitmap finalSource = source;
                Bitmap finalTarget = target;
                runOnUiThread(() -> {
                    sourceBitmap = finalSource;
                    targetBitmap = finalTarget;
                    sourceFaces = foundSource;
                    targetFaces = foundTarget;
                    selectedSourceFace = -1;
                    selectedTargetFace = -1;
                    sourcePreview.setImageBitmap(finalSource);
                    targetPreview.setImageBitmap(finalTarget);
                    setStatus("SCRFD found " + foundSource.size() + " source face(s) and "
                            + foundTarget.size() + " target face(s). Select one face in each image.");
                    chooseSourceFaceButton.setEnabled(!foundSource.isEmpty());
                    chooseTargetFaceButton.setEnabled(!foundTarget.isEmpty());
                    updateControls();
                });
            } catch (Exception error) {
                if (source != null && source != sourceBitmap && !source.isRecycled()) source.recycle();
                if (target != null && target != targetBitmap && !target.isRecycled()) target.recycle();
                runOnUiThread(() -> {
                    setStatus("Face detection failed: "
                            + error.getClass().getSimpleName() + ": " + error.getMessage());
                    updateControls();
                });
            }
        });
    }

    private void showFaceChoices(boolean source) {
        List<ScrfdOutputDecoder.Detection> faces = source ? sourceFaces : targetFaces;
        Bitmap image = source ? sourceBitmap : targetBitmap;
        if (faces.isEmpty() || image == null) return;

        LinearLayout choices = new LinearLayout(this);
        choices.setOrientation(LinearLayout.VERTICAL);
        choices.setPadding(dp(12), dp(8), dp(12), dp(8));
        List<RadioButton> radios = new ArrayList<>();
        AlertDialog dialog = new AlertDialog.Builder(this)
                .setTitle(source ? "Choose source face" : "Choose target face")
                .setView(choices)
                .setNegativeButton("Cancel", null)
                .create();

        for (int i = 0; i < faces.size(); i++) {
            final int index = i;
            ScrfdOutputDecoder.Detection face = faces.get(i);
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(0, dp(8), 0, dp(8));

            RadioButton radio = new RadioButton(this);
            radio.setChecked(i == (source ? selectedSourceFace : selectedTargetFace));
            radios.add(radio);
            row.addView(radio, new LinearLayout.LayoutParams(dp(48), dp(56)));

            ImageView thumbnail = new ImageView(this);
            thumbnail.setScaleType(ImageView.ScaleType.CENTER_CROP);
            thumbnail.setImageBitmap(makeFaceThumbnail(image, face));
            row.addView(thumbnail, new LinearLayout.LayoutParams(dp(76), dp(76)));

            TextView details = label(String.format(java.util.Locale.US,
                    "Face %d\nConfidence %.2f", i + 1, face.score));
            details.setTextSize(15);
            LinearLayout.LayoutParams detailParams = new LinearLayout.LayoutParams(
                    0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
            detailParams.leftMargin = dp(12);
            row.addView(details, detailParams);

            View.OnClickListener select = view -> {
                for (RadioButton item : radios) item.setChecked(false);
                radio.setChecked(true);
                if (source) {
                    selectedSourceFace = index;
                    setStatus("Source face " + (index + 1) + " selected.");
                } else {
                    selectedTargetFace = index;
                    setStatus("Target face " + (index + 1) + " selected.");
                }
                updateControls();
                dialog.dismiss();
            };
            radio.setOnClickListener(select);
            thumbnail.setOnClickListener(select);
            details.setOnClickListener(select);
            row.setOnClickListener(select);
            choices.addView(row, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            if (i + 1 < faces.size()) {
                android.view.View separator = new android.view.View(this);
                separator.setBackgroundColor(0xffdddddd);
                choices.addView(separator, new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));
            }
        }
        dialog.show();
    }

    private Bitmap makeFaceThumbnail(Bitmap image, ScrfdOutputDecoder.Detection face) {
        int width = image.getWidth();
        int height = image.getHeight();
        float boxWidth = Math.max(1, face.box[2] - face.box[0]);
        float boxHeight = Math.max(1, face.box[3] - face.box[1]);
        int padX = Math.round(boxWidth * 0.22f);
        int padY = Math.round(boxHeight * 0.22f);
        int left = Math.max(0, (int) Math.floor(face.box[0]) - padX);
        int top = Math.max(0, (int) Math.floor(face.box[1]) - padY);
        int right = Math.min(width, (int) Math.ceil(face.box[2]) + padX);
        int bottom = Math.min(height, (int) Math.ceil(face.box[3]) + padY);
        if (right <= left || bottom <= top) return image;
        return Bitmap.createBitmap(image, left, top, right - left, bottom - top);
    }

    private void runSelectedFaceSwap() {
        if (!consent.isChecked() || sourceBitmap == null || targetBitmap == null
                || selectedSourceFace < 0 || selectedTargetFace < 0) return;
        java.io.File arcFaceFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.ARCFACE);
        java.io.File swapperFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.INSWAPPER);
        java.io.File meshFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.FACE_MESH);
        java.io.File landmarkFile = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.TWODFAN4);
        if (!arcFaceFile.isFile() || !swapperFile.isFile()) {
            setStatus("Install and validate the ArcFace and INSwapper models first.");
            return;
        }
        final Bitmap source = sourceBitmap;
        final Bitmap target = targetBitmap;
        final ScrfdOutputDecoder.Detection sourceFace = sourceFaces.get(selectedSourceFace);
        final ScrfdOutputDecoder.Detection targetFace = targetFaces.get(selectedTargetFace);
        swapButton.setEnabled(false);
        final boolean useMesh = meshFile.isFile();
        final boolean use68 = !useMesh && landmarkFile.isFile();
        setStatus(useMesh
                ? "Running MediaPipe 478-point face mesh, then FaceFusion still-image swap locally…"
                : use68
                    ? "MediaPipe is not installed; using the temporary 2DFAN4 68-point fallback…"
                    : "Dense landmarks are not installed; using the existing five-point fallback…");
        modelExecutor.execute(() -> {
            try (com.rate5.faceswapstudio.facefusion.ArcFaceOnnxRunner arcFace =
                         new com.rate5.faceswapstudio.facefusion.ArcFaceOnnxRunner(arcFaceFile.getAbsolutePath());
                 com.rate5.faceswapstudio.facefusion.InSwapperOnnxRunner swapper =
                         new com.rate5.faceswapstudio.facefusion.InSwapperOnnxRunner(swapperFile.getAbsolutePath());
                 com.rate5.faceswapstudio.facefusion.MediaPipeFaceMeshLandmarker mesh = useMesh
                         ? new com.rate5.faceswapstudio.facefusion.MediaPipeFaceMeshLandmarker(
                                 getApplicationContext(), meshFile) : null;
                 com.rate5.faceswapstudio.facefusion.TwoDfan4OnnxRunner landmarker = use68
                         ? new com.rate5.faceswapstudio.facefusion.TwoDfan4OnnxRunner(landmarkFile.getAbsolutePath()) : null) {
                float[] emap = com.rate5.faceswapstudio.facefusion.OnnxLastFloatInitializerReader.extractInSwapperEmap(swapperFile);
                Bitmap composed;
                if (useMesh) {
                    com.rate5.faceswapstudio.facefusion.MediaPipeFaceMeshLandmarker.Result sm =
                            mesh.detect(source, sourceFace);
                    com.rate5.faceswapstudio.facefusion.MediaPipeFaceMeshLandmarker.Result tm =
                            mesh.detect(target, targetFace);
                    if (sm.landmarkCount != 478 || tm.landmarkCount != 478) {
                        throw new IllegalStateException("MediaPipe did not return 478 landmarks for both selected faces.");
                    }
                    composed = com.rate5.faceswapstudio.facefusion.FaceFusionInSwapperPipeline
                            .swapSelectedTargetFaceAndCompositeWithMesh(source, sourceFace, sm.pointsXY,
                                    target, targetFace, tm.pointsXY, arcFace, swapper, emap, 0.5f, 12);
                    java.io.File handModel = ModelAssetStore.getInstalledFile(
                            getApplicationContext(), ModelAssetStore.Asset.HAND_LANDMARKER);
                    if (handModel.isFile()) {
                        try (com.rate5.faceswapstudio.facefusion.MediaPipeHandOcclusionDetector hands =
                                     new com.rate5.faceswapstudio.facefusion.MediaPipeHandOcclusionDetector(
                                             getApplicationContext(), handModel)) {
                            float[] handMask = hands.detectMask(target);
                            composed = com.rate5.faceswapstudio.facefusion.FaceOcclusionCompositor
                                    .composite(target, composed, handMask);
                        }
                    }
                } else if (use68) {
                    com.rate5.faceswapstudio.facefusion.TwoDfan4Landmarker.Result s68 =
                            com.rate5.faceswapstudio.facefusion.TwoDfan4Landmarker.detect(source, sourceFace, landmarker);
                    com.rate5.faceswapstudio.facefusion.TwoDfan4Landmarker.Result t68 =
                            com.rate5.faceswapstudio.facefusion.TwoDfan4Landmarker.detect(target, targetFace, landmarker);
                    if (s68.confidence < 0.35f || t68.confidence < 0.35f) {
                        throw new IllegalStateException("2DFAN4 landmark confidence is too low; check face visibility/angle.");
                    }
                    composed = com.rate5.faceswapstudio.facefusion.FaceFusionInSwapperPipeline
                            .swapSelectedTargetFaceAndComposite(source, sourceFace, s68.pointsXY,
                                    target, targetFace, t68.pointsXY, arcFace, swapper, emap, 0.5f, 12);
                } else {
                    composed = com.rate5.faceswapstudio.facefusion.FaceFusionInSwapperPipeline
                            .swapSelectedTargetFaceAndComposite(source, sourceFace, target, targetFace,
                                    arcFace, swapper, emap, 0.5f, 12);
                }
                final Bitmap completedBitmap = composed;
                runOnUiThread(() -> {
                    resultBitmap = completedBitmap;
                    resultPreview.setImageBitmap(completedBitmap);
                    saveButton.setEnabled(true);
                    setStatus(useMesh
                            ? "478-point MediaPipe-assisted still-image swap finished. Review the face contour and blend before saving."
                            : use68
                                ? "Temporary 68-point fallback still-image swap finished. Review before saving."
                                : "Still-image swap finished with five-point fallback. Review before saving.");
                    appendLog(useMesh
                            ? "Still-image swap used MediaPipe 478-point mesh for alignment and target face mask."
                            : use68 ? "Still-image swap used temporary 2DFAN4 68-point fallback."
                                    : "Still-image swap used SCRFD five-point alignment.");
                    updateControls();
                });
            } catch (Exception error) {
                runOnUiThread(() -> {
                    setStatus("Face swap failed: " + error.getClass().getSimpleName()
                            + ": " + error.getMessage());
                    appendLog("Still-image swap failed: " + describeError(error));
                    updateControls();
                });
            }
        });
    }

    private void chooseSaveLocation() {
        if (resultBitmap == null) return;
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("image/png");
        intent.putExtra(Intent.EXTRA_TITLE, "FaceSwapStudio-result.png");
        startActivityForResult(intent, REQUEST_SAVE_RESULT);
    }

    private void saveResultToUri(Uri uri) {
        if (resultBitmap == null || uri == null) return;
        try (java.io.OutputStream output = getContentResolver().openOutputStream(uri)) {
            if (output == null) throw new IllegalStateException("Could not open destination file.");
            if (!resultBitmap.compress(Bitmap.CompressFormat.PNG, 100, output)) {
                throw new IllegalStateException("PNG encoding failed.");
            }
            setStatus("Result saved. Make sure sharing or publishing it is consistent with everyone's permission.");
        } catch (Exception error) {
            setStatus("Could not save result: " + error.getMessage());
        }
    }

    private void addModelButton(LinearLayout root, String title, int requestCode) {
        Button button = new Button(this);
        button.setText(title);
        button.setOnClickListener(view -> chooseModel(requestCode));
        root.addView(button, matchWrap());

        TextView modelLabel = label("Not installed");
        LinearLayout.LayoutParams labelParams = matchWrap();
        labelParams.bottomMargin = dp(8);
        root.addView(modelLabel, labelParams);
        modelLabels.put(requestCode, modelLabel);
    }

    private void chooseModelFolder() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION
                | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, REQUEST_MODEL_FOLDER);
    }

    private void scanAndInstallModelFolder(Uri treeUri) {
        setStatus("Scanning selected model folder for supported files…");
        modelExecutor.execute(() -> {
            try {
                List<Uri> files = new ArrayList<>();
                String rootId = DocumentsContract.getTreeDocumentId(treeUri);
                collectModelDocuments(treeUri, rootId, files, 0);
                if (files.isEmpty()) {
                    runOnUiThread(() -> setStatus("No files found in that folder. Choose the folder containing SCRFD, ArcFace, INSwapper, and Face Mesh model files."));
                    return;
                }
                Intent batch = new Intent();
                android.content.ClipData clip = null;
                for (Uri fileUri : files) {
                    if (clip == null) {
                        clip = android.content.ClipData.newUri(getContentResolver(),
                                "FaceSwap model files", fileUri);
                    } else {
                        clip.addItem(new android.content.ClipData.Item(fileUri));
                    }
                }
                batch.setClipData(clip);
                runOnUiThread(() -> {
                    appendLog("Found " + files.size() + " candidate file(s) in selected folder.");
                    installSelectedModelBatch(batch);
                });
            } catch (Exception error) {
                String detail = describeError(error);
                runOnUiThread(() -> setStatus("Could not scan the selected model folder: " + detail));
            }
        });
    }

    private void collectModelDocuments(Uri treeUri, String parentDocumentId,
                                       List<Uri> output, int depth) throws Exception {
        if (depth > 5 || output.size() >= 100) return;
        Uri childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(
                treeUri, parentDocumentId);
        String[] projection = new String[] {
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE
        };
        try (Cursor cursor = getContentResolver().query(
                childrenUri, projection, null, null, null)) {
            if (cursor == null) return;
            int idColumn = cursor.getColumnIndexOrThrow(
                    DocumentsContract.Document.COLUMN_DOCUMENT_ID);
            int nameColumn = cursor.getColumnIndexOrThrow(
                    DocumentsContract.Document.COLUMN_DISPLAY_NAME);
            int mimeColumn = cursor.getColumnIndexOrThrow(
                    DocumentsContract.Document.COLUMN_MIME_TYPE);
            while (cursor.moveToNext() && output.size() < 100) {
                String documentId = cursor.getString(idColumn);
                String name = cursor.getString(nameColumn);
                String mime = cursor.getString(mimeColumn);
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    collectModelDocuments(treeUri, documentId, output, depth + 1);
                } else if (isSupportedModelFilename(name)) {
                    output.add(DocumentsContract.buildDocumentUriUsingTree(
                            treeUri, documentId));
                }
            }
        }
    }

    private boolean isSupportedModelFilename(String filename) {
        if (filename == null) return false;
        String name = filename.toLowerCase(java.util.Locale.US);
        return name.endsWith(".onnx") || name.endsWith(".task") || name.endsWith(".tflite");
    }

    private void chooseAllModels() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION
                | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, REQUEST_ALL_MODELS);
    }

    private void installSelectedModelBatch(Intent data) {
        List<Uri> selected = new ArrayList<>();
        if (data.getClipData() != null) {
            android.content.ClipData clip = data.getClipData();
            for (int i = 0; i < clip.getItemCount(); i++) {
                Uri item = clip.getItemAt(i).getUri();
                if (item != null) selected.add(item);
            }
        }
        if (data.getData() != null && selected.isEmpty()) selected.add(data.getData());
        if (selected.isEmpty()) {
            setStatus("No model files were selected.");
            return;
        }

        final Map<ModelAssetStore.Asset, Uri> matched = new java.util.EnumMap<>(ModelAssetStore.Asset.class);
        List<String> unrecognized = new ArrayList<>();
        for (Uri uri : selected) {
            String name = getDisplayName(uri).toLowerCase(java.util.Locale.US);
            ModelAssetStore.Asset asset = null;
            if (name.contains("det_10g") || name.contains("scrfd")) {
                asset = ModelAssetStore.Asset.SCRFD;
            } else if (name.contains("arcface")) {
                asset = ModelAssetStore.Asset.ARCFACE;
            } else if (name.contains("reswapper") || name.contains("inswapper")) {
                asset = ModelAssetStore.Asset.INSWAPPER;
            } else if (name.contains("2dfan4")) {
                asset = ModelAssetStore.Asset.TWODFAN4;
            } else if (name.contains("hand_landmarker") || name.contains("hand_landmark")) {
                asset = ModelAssetStore.Asset.HAND_LANDMARKER;
            } else if (name.contains("object_segmenter") || name.contains("image_segmenter")) {
                asset = ModelAssetStore.Asset.OBJECT_SEGMENTER;
            } else if (name.contains("face_landmarker") || name.contains("face_mesh") || name.contains("mediapipe")) {
                asset = ModelAssetStore.Asset.FACE_MESH;
            }
            if (asset == null) {
                unrecognized.add(getDisplayName(uri));
            } else if (matched.containsKey(asset)) {
                unrecognized.add(getDisplayName(uri) + " (duplicate " + asset.name() + ")");
            } else {
                matched.put(asset, uri);
                try {
                    getContentResolver().takePersistableUriPermission(
                            uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
                } catch (SecurityException ignored) { }
            }
        }

        if (matched.isEmpty()) {
            setStatus("Couldn't identify the selected files. Use filenames containing det_10g/SCRFD, arcface, and reswapper/inswapper.");
            return;
        }
        StringBuilder summary = new StringBuilder("Bulk import started: ");
        for (ModelAssetStore.Asset asset : ModelAssetStore.Asset.values()) {
            if (matched.containsKey(asset)) summary.append(asset.name()).append(" ");
        }
        if (!unrecognized.isEmpty()) summary.append("| Skipped: ").append(unrecognized);
        setStatus(summary.toString());
        modelExecutor.execute(() -> {
            int installed = 0;
            List<String> failures = new ArrayList<>();
            for (ModelAssetStore.Asset asset : ModelAssetStore.Asset.values()) {
                Uri uri = matched.get(asset);
                if (uri == null) continue;
                String filename = getDisplayName(uri);
                runOnUiThread(() -> {
                    TextView label = modelLabels.get(requestCodeForAsset(asset));
                    if (label != null) label.setText("Installing: " + filename + "…");
                    setStatus("Validating and installing " + asset.name() + ": " + filename);
                });
                try {
                    ModelAssetStore.InstallResult result = ModelAssetStore.install(
                            getApplicationContext(), uri, asset);
                    installed++;
                    String log = asset.name() + " installed from " + filename
                            + "; SHA-256: " + result.sha256;
                    appendLog(log);
                    runOnUiThread(() -> {
                        TextView label = modelLabels.get(requestCodeForAsset(asset));
                        if (label != null) label.setText("Installed: " + filename);
                    });
                } catch (Exception error) {
                    String detail = describeError(error);
                    failures.add(asset.name() + ": " + detail);
                    appendLog(asset.name() + " bulk install FAILED: " + detail);
                    runOnUiThread(() -> {
                        TextView label = modelLabels.get(requestCodeForAsset(asset));
                        if (label != null) label.setText("Failed: " + filename + " — " + detail);
                    });
                }
            }
            final int count = installed;
            final List<String> failed = new ArrayList<>(failures);
            runOnUiThread(() -> {
                String message = "Bulk model import finished: " + count + " model(s) installed.";
                if (!failed.isEmpty()) message += "\nFailed: " + failed;
                if (matched.size() < 3) message += "\nSelect the missing model(s) with the individual buttons.";
                setStatus(message);
                updateControls();
            });
        });
    }

    private int requestCodeForAsset(ModelAssetStore.Asset asset) {
        switch (asset) {
            case SCRFD: return REQUEST_SCRFD_MODEL;
            case ARCFACE: return REQUEST_ARCFACE_MODEL;
            case INSWAPPER: return REQUEST_INSWAPPER_MODEL;
            case TWODFAN4: return REQUEST_2DFAN4_MODEL;
            case FACE_MESH: return REQUEST_MEDIAPIPE_MODEL;
            case HAND_LANDMARKER: return REQUEST_HAND_LANDMARKER_MODEL;
            default: return -1;
        }
    }

    private void chooseModel(int requestCode) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION
                | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, requestCode);
    }

    private void installModel(Uri uri, int requestCode) {
        appendLog("Starting model import for request " + requestCode + ". URI=" + uri);
        final ModelAssetStore.Asset asset;
        if (requestCode == REQUEST_SCRFD_MODEL) {
            asset = ModelAssetStore.Asset.SCRFD;
        } else if (requestCode == REQUEST_ARCFACE_MODEL) {
            asset = ModelAssetStore.Asset.ARCFACE;
        } else if (requestCode == REQUEST_INSWAPPER_MODEL) {
            asset = ModelAssetStore.Asset.INSWAPPER;
        } else if (requestCode == REQUEST_2DFAN4_MODEL) {
            asset = ModelAssetStore.Asset.TWODFAN4;
        } else if (requestCode == REQUEST_HAND_LANDMARKER_MODEL) {
            asset = ModelAssetStore.Asset.HAND_LANDMARKER;
        } else {
            asset = ModelAssetStore.Asset.FACE_MESH;
        }
        final String selectedName = getDisplayName(uri);
        TextView modelLabel = modelLabels.get(requestCode);
        if (modelLabel != null) modelLabel.setText("Selected: " + selectedName + " — validating…");
        setStatus("Copying and validating " + selectedName + " for " + asset.name() + " locally...");
        modelExecutor.execute(() -> {
            try {
                ModelAssetStore.InstallResult result = ModelAssetStore.install(
                        getApplicationContext(), uri, asset);
                runOnUiThread(() -> {
                    TextView label = modelLabels.get(requestCode);
                    if (label != null) label.setText("Installed: " + selectedName);
                    setStatus(asset.name() + " model installed; tensor signature checked.\n"
                            + "File: " + selectedName
                            + "\nSHA-256: " + result.sha256
                            + "\nCompatibility check only; provenance and license are not verified.");
                    updateControls();
                });
            } catch (Exception error) {
                String detail = describeError(error);
                appendLog(asset.name() + " model import FAILED: " + detail);
                android.util.Log.e("FaceSwapStudio", asset.name() + " model import failed", error);
                runOnUiThread(() -> {
                    TextView label = modelLabels.get(requestCode);
                    if (label != null) label.setText("Failed: " + selectedName + " — " + detail);
                    setStatus(asset.name() + " model was not installed.\n"
                            + "File: " + selectedName + "\nReason: " + detail);
                    updateControls();
                });
            }
        });
    }

    private String getDisplayName(Uri uri) {
        String name = null;
        try (Cursor cursor = getContentResolver().query(
                uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                int index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (index >= 0) name = cursor.getString(index);
            }
        } catch (Exception ignored) {
            // Fall back to the document URI when the provider has no display name.
        }
        if (name == null || name.trim().isEmpty()) name = uri.getLastPathSegment();
        return name == null ? "selected model file" : name;
    }

    private static String describeError(Throwable error) {
        StringBuilder detail = new StringBuilder();
        Throwable current = error;
        int depth = 0;
        while (current != null && depth < 4) {
            if (depth > 0) detail.append(" → caused by ");
            detail.append(current.getClass().getSimpleName());
            String message = current.getMessage();
            if (message != null && !message.trim().isEmpty()) {
                detail.append(": ").append(message);
            }
            current = current.getCause();
            depth++;
        }
        if (detail.length() == 0) return "Unknown model validation error. Check app log.";
        return detail.toString();
    }

    private void setStatus(String message) {
        if (status != null) status.setText(message);
        appendLog(message);
    }

    private synchronized void appendLog(String message) {
        String entry = new java.text.SimpleDateFormat("HH:mm:ss", java.util.Locale.US)
                .format(new java.util.Date()) + "  " + message;
        android.util.Log.i("FaceSwapStudio", entry);
        if (diagnosticLog.length() > 12000) {
            diagnosticLog.delete(0, diagnosticLog.length() - 9000);
        }
        diagnosticLog.append(entry).append('\n');
        final String snapshot = diagnosticLog.toString();
        runOnUiThread(() -> {
            if (logView != null) logView.setText(snapshot);
        });
    }

    private void copyDiagnosticLogs() {
        String content = diagnosticLog.length() == 0
                ? "No diagnostic events recorded yet." : diagnosticLog.toString();
        ClipboardManager clipboard = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
        if (clipboard != null) {
            clipboard.setPrimaryClip(ClipData.newPlainText("FaceSwap Studio diagnostic logs", content));
            setStatus("Diagnostic logs copied to clipboard.");
        } else {
            setStatus("Could not access the clipboard. Select and copy the log text manually.");
        }
    }

    private Bitmap decodePreview(Uri uri) throws Exception {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            if (input == null) throw new IllegalStateException("Image provider returned no data.");
            BitmapFactory.decodeStream(input, null, bounds);
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw new IllegalArgumentException("Selected file is not a readable image.");
        }
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inSampleSize = 1;
        while (Math.max(bounds.outWidth / options.inSampleSize,
                bounds.outHeight / options.inSampleSize) > PREVIEW_MAX_EDGE) {
            options.inSampleSize *= 2;
        }
        options.inPreferredConfig = Bitmap.Config.ARGB_8888;
        try (InputStream input = getContentResolver().openInputStream(uri)) {
            if (input == null) throw new IllegalStateException("Image provider returned no data.");
            Bitmap bitmap = BitmapFactory.decodeStream(input, null, options);
            if (bitmap == null) throw new IllegalArgumentException("Android could not decode this image.");
            return bitmap;
        }
    }

    private void updateControls() {
        boolean allowed = consent != null && consent.isChecked();
        chooseSourceButton.setEnabled(allowed);
        chooseTargetButton.setEnabled(allowed);
        if (chooseTargetVideoButton != null) chooseTargetVideoButton.setEnabled(allowed);
        java.io.File videoDetector = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.SCRFD);
        if (analyzeVideoButton != null) {
            analyzeVideoButton.setEnabled(allowed && sourceUri != null
                    && targetVideoUri != null && videoDetector.isFile());
        }

        if (processVideoFrameButton != null) {
            java.io.File videoArc = ModelAssetStore.getInstalledFile(
                    getApplicationContext(), ModelAssetStore.Asset.ARCFACE);
            java.io.File videoSwapper = ModelAssetStore.getInstalledFile(
                    getApplicationContext(), ModelAssetStore.Asset.INSWAPPER);
            processVideoFrameButton.setEnabled(allowed && sourceBitmap != null
                    && targetBitmap != null && selectedSourceFace >= 0
                    && selectedTargetFace >= 0 && videoDetector.isFile()
                    && videoArc.isFile() && videoSwapper.isFile());
        }
        if (exportVideoButton != null) {
            java.io.File videoArcForExport = ModelAssetStore.getInstalledFile(
                    getApplicationContext(), ModelAssetStore.Asset.ARCFACE);
            java.io.File videoSwapperForExport = ModelAssetStore.getInstalledFile(
                    getApplicationContext(), ModelAssetStore.Asset.INSWAPPER);
            exportVideoButton.setEnabled(allowed && targetVideoUri != null
                    && sourceBitmap != null && targetBitmap != null
                    && selectedSourceFace >= 0 && selectedTargetFace >= 0
                    && videoDetector.isFile() && videoArcForExport.isFile()
                    && videoSwapperForExport.isFile());
        }
        java.io.File detector = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.SCRFD);
        boolean imagesReady = sourceUri != null && targetUri != null;
        detectButton.setEnabled(allowed && imagesReady && detector.isFile());
        if (chooseSourceFaceButton != null) {
            chooseSourceFaceButton.setEnabled(!sourceFaces.isEmpty());
            chooseTargetFaceButton.setEnabled(!targetFaces.isEmpty());
        }
        java.io.File arcFace = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.ARCFACE);
        java.io.File swapper = ModelAssetStore.getInstalledFile(
                getApplicationContext(), ModelAssetStore.Asset.INSWAPPER);
        boolean modelsReady = detector.isFile() && arcFace.isFile() && swapper.isFile();
        boolean facesSelected = selectedSourceFace >= 0 && selectedTargetFace >= 0;
        if (swapButton != null) {
            swapButton.setEnabled(allowed && modelsReady && facesSelected
                    && sourceBitmap != null && targetBitmap != null);
        }
        if (saveButton != null) saveButton.setEnabled(resultBitmap != null);
    }

    private LinearLayout verticalPanel() {
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setPadding(dp(10), dp(6), dp(10), dp(10));
        panel.setBackgroundColor(0xfff4f6f8);
        return panel;
    }

    private void addCollapsibleSection(LinearLayout root, String heading, String subtitle,
                                       LinearLayout content) {
        LinearLayout section = new LinearLayout(this);
        section.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams sectionParams = matchWrap();
        sectionParams.topMargin = dp(10);
        root.addView(section, sectionParams);
        Button toggle = new Button(this);
        toggle.setText("+  " + heading);
        toggle.setAllCaps(false);
        toggle.setTextSize(16);
        toggle.setGravity(Gravity.START | Gravity.CENTER_VERTICAL);
        section.addView(toggle, matchWrap());
        TextView hint = label(subtitle);
        hint.setPadding(dp(12), 0, dp(12), dp(6));
        section.addView(hint, matchWrap());
        section.addView(content, matchWrap());
        toggle.setOnClickListener(view -> {
            boolean show = content.getVisibility() != View.VISIBLE;
            content.setVisibility(show ? View.VISIBLE : View.GONE);
            toggle.setText((show ? "−  " : "+  ") + heading);
        });
    }

    private TextView sectionTitle(String text) {
        TextView view = label(text);
        view.setTextSize(18);
        view.setPadding(0, dp(22), 0, dp(8));
        return view;
    }

    private TextView label(String text) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(13);
        return view;
    }

    private ImageView previewView() {
        ImageView view = new ImageView(this);
        view.setScaleType(ImageView.ScaleType.FIT_CENTER);
        view.setBackgroundColor(0xffeeeeee);
        return view;
    }

    private LinearLayout.LayoutParams previewParams() {
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(190));
        params.topMargin = dp(4);
        return params;
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
