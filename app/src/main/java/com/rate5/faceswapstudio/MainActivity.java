package com.rate5.faceswapstudio;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.TextView;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import com.rate5.faceswapstudio.facefusion.FaceFusionModelContract;
import com.rate5.faceswapstudio.facefusion.OnnxLastFloatInitializerReader;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * FaceSwap Studio foundation. This screen imports and inspects a user-provided
 * ONNX model locally; it does not perform a face swap yet.
 */
public final class MainActivity extends Activity {
    private static final int REQUEST_MODEL = 4102;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private TextView status;
    private Button inspectButton;
    private volatile File selectedModel;
    private volatile boolean consentAcknowledged;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(Gravity.CENTER_HORIZONTAL);
        root.setPadding(28, 42, 28, 28);

        TextView title = new TextView(this);
        title.setText("FaceSwap Studio");
        title.setTextSize(28);
        title.setGravity(Gravity.CENTER);
        root.addView(title, matchWrap());

        TextView intro = new TextView(this);
        intro.setText("FaceFusion 3.9.2 Android foundation\nLocal ONNX model inspection");
        intro.setTextSize(16);
        intro.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams introParams = matchWrap();
        introParams.topMargin = 18;
        root.addView(intro, introParams);

        CheckBox consent = new CheckBox(this);
        consent.setText("I have permission from everyone whose face appears in the media.");
        consent.setTextSize(14);
        LinearLayout.LayoutParams consentParams = matchWrap();
        consentParams.topMargin = 24;
        root.addView(consent, consentParams);

        Button chooseButton = new Button(this);
        chooseButton.setText("Choose ONNX model");
        chooseButton.setOnClickListener(view -> chooseModel());
        LinearLayout.LayoutParams chooseParams = matchWrap();
        chooseParams.topMargin = 18;
        root.addView(chooseButton, chooseParams);

        inspectButton = new Button(this);
        inspectButton.setText("Inspect model + extract EMAP");
        inspectButton.setEnabled(false);
        inspectButton.setOnClickListener(view -> inspectSelectedModel());
        LinearLayout.LayoutParams inspectParams = matchWrap();
        inspectParams.topMargin = 8;
        root.addView(inspectButton, inspectParams);

        status = new TextView(this);
        status.setText("No model selected. Choose a model file you are authorized to use.");
        status.setTextSize(13);
        LinearLayout.LayoutParams statusParams = matchWrap();
        statusParams.topMargin = 22;
        root.addView(status, statusParams);

        TextView note = new TextView(this);
        note.setText("Model files stay on this device during inspection. The app manifest does not request internet access. Only use face media with permission; this app is not for non-consensual intimate imagery or explicit sexual face swaps. The checkbox is an acknowledgement, not proof of consent.");
        note.setTextSize(12);
        LinearLayout.LayoutParams noteParams = matchWrap();
        noteParams.topMargin = 24;
        root.addView(note, noteParams);

        consent.setOnCheckedChangeListener((button, checked) -> {
            consentAcknowledged = checked;
            chooseButton.setEnabled(checked);
            inspectButton.setEnabled(checked && selectedModel != null);
        });
        chooseButton.setEnabled(false);
        setContentView(root);
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
    }

    private void chooseModel() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        intent.putExtra(Intent.EXTRA_TITLE, "Select FaceFusion ONNX model");
        startActivityForResult(intent, REQUEST_MODEL);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQUEST_MODEL || resultCode != RESULT_OK || data == null) {
            return;
        }
        Uri uri = data.getData();
        if (uri == null) return;

        status.setText("Copying selected model into private app storage…");
        inspectButton.setEnabled(false);
        executor.execute(() -> {
            try {
                File modelFile = new File(getCacheDir(), "selected_facefusion_model.onnx");
                try (InputStream input = getContentResolver().openInputStream(uri);
                     FileOutputStream output = new FileOutputStream(modelFile)) {
                    if (input == null) throw new IllegalStateException("Could not open selected file.");
                    byte[] buffer = new byte[1024 * 1024];
                    int count;
                    while ((count = input.read(buffer)) != -1) {
                        output.write(buffer, 0, count);
                    }
                    output.getFD().sync();
                }
                selectedModel = modelFile;
                runOnUiThread(() -> {
                    status.setText("Model copied locally (" + modelFile.length()
                            + " bytes). Ready to inspect its ONNX graph.");
                    inspectButton.setEnabled(consentAcknowledged);
                });
            } catch (Exception error) {
                runOnUiThread(() -> status.setText("Model import failed: " + error.getMessage()));
            }
        });
    }

    private void inspectSelectedModel() {
        if (!consentAcknowledged || selectedModel == null || !selectedModel.isFile()) return;
        inspectButton.setEnabled(false);
        status.setText("Inspecting ONNX graph on-device…");
        executor.execute(() -> {
            try (OrtSession.SessionOptions options = new OrtSession.SessionOptions();
                 OrtSession session = OrtEnvironment.getEnvironment()
                         .createSession(selectedModel.getAbsolutePath(), options)) {
                StringBuilder report = new StringBuilder();
                Map<String, long[]> inputShapes = collectShapes(session.getInputInfo());
                Map<String, long[]> outputShapes = collectShapes(session.getOutputInfo());
                report.append("ONNX model loaded successfully.\n\nINPUTS\n");
                appendNodes(report, session.getInputInfo());
                report.append("\nOUTPUTS\n");
                appendNodes(report, session.getOutputInfo());
                report.append("\n\nMODEL SIGNATURE\n");
                report.append(FaceFusionModelContract.classify(inputShapes, outputShapes));
                report.append("\n\nSignature matching is a preliminary check only; it does not run a swap.");
                report.append("\n\nFACEFUSION EMAP INITIALIZER\\n");
                try {
                    float[] emap = OnnxLastFloatInitializerReader.extractInSwapperEmap(selectedModel);
                    report.append("Extracted final 512 x 512 FLOAT initializer locally (")
                            .append(emap.length).append(" values).");
                } catch (Exception emapError) {
                    report.append("EMAP extraction not verified: ")
                            .append(emapError.getMessage())
                            .append("\\nThe selected file may not be the expected INSwapper model, ") 
                            .append("or its initializer may use an unsupported ONNX storage format.");
                }
                runOnUiThread(() -> status.setText(report.toString()));
            } catch (Exception error) {
                runOnUiThread(() -> status.setText(
                        "ONNX inspection failed: " + error.getClass().getSimpleName()
                                + ": " + error.getMessage()
                                + "\nThe selected model may be unsupported or incomplete."));
            } finally {
                runOnUiThread(() -> inspectButton.setEnabled(true));
            }
        });
    }

    private static Map<String, long[]> collectShapes(Map<String, NodeInfo> nodes) {
        java.util.HashMap<String, long[]> shapes = new java.util.HashMap<>();
        for (Map.Entry<String, NodeInfo> entry : nodes.entrySet()) {
            Object info = entry.getValue().getInfo();
            if (info instanceof TensorInfo) {
                shapes.put(entry.getKey(), ((TensorInfo) info).getShape());
            }
        }
        return shapes;
    }

    private static void appendNodes(StringBuilder report, Map<String, NodeInfo> nodes) {
        for (Map.Entry<String, NodeInfo> entry : nodes.entrySet()) {
            report.append(entry.getKey()).append(": ");
            Object info = entry.getValue().getInfo();
            if (info instanceof TensorInfo) {
                TensorInfo tensor = (TensorInfo) info;
                OnnxJavaType type = tensor.type;
                report.append(type).append(" ").append(Arrays.toString(tensor.getShape()));
            } else {
                report.append(info.getClass().getSimpleName());
            }
            report.append('\n');
        }
    }

    @Override
    protected void onDestroy() {
        executor.shutdown();
        super.onDestroy();
    }
}
