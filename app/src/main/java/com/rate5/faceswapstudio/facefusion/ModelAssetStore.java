package com.rate5.faceswapstudio.facefusion;

import android.content.Context;
import android.net.Uri;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.security.MessageDigest;

/**
 * Installs user-selected ONNX assets into private app storage after checking
 * their expected FaceFusion tensor contracts. No model is downloaded.
 *
 * Tensor-shape checks are compatibility checks, not proof of model identity,
 * provenance, safety, or redistribution rights.
 */
public final class ModelAssetStore {
    public enum Asset {
        SCRFD("scrfd_detector.onnx"),
        ARCFACE("arcface_recognizer.onnx"),
        INSWAPPER("inswapper_128_fp16.onnx"),
        TWODFAN4("2dfan4.onnx"),
        MEDIAPIPE_FACE_LANDMARKER("face_landmarker.task");

        final String filename;
        Asset(String filename) { this.filename = filename; }
    }

    public static final class InstallResult {
        public final File file;
        public final String sha256;
        InstallResult(File file, String sha256) {
            this.file = file;
            this.sha256 = sha256;
        }
    }

    private ModelAssetStore() { }

    public static InstallResult install(Context context, Uri source, Asset asset)
            throws Exception {
        if (context == null || source == null || asset == null) {
            throw new IllegalArgumentException("Context, selected file, and model type are required.");
        }
        File directory = new File(context.getFilesDir(), "facefusion_models");
        if (!directory.exists() && !directory.mkdirs()) {
            throw new IllegalStateException("Could not create private model directory.");
        }
        File temporary = new File(directory, asset.filename + ".importing");
        File destination = new File(directory, asset.filename);

        try {
            try (InputStream input = context.getContentResolver().openInputStream(source);
                 FileOutputStream output = new FileOutputStream(temporary)) {
                if (input == null) throw new IllegalStateException("Android could not open the selected model.");
                byte[] buffer = new byte[64 * 1024];
                int count;
                while ((count = input.read(buffer)) != -1) output.write(buffer, 0, count);
                output.getFD().sync();
            }

            if (temporary.length() < 1024L) {
                throw new IllegalArgumentException("The selected file is too small to be an ONNX model.");
            }
            validate(context, temporary, asset);
            String digest = sha256(temporary);

            File backup = new File(directory, asset.filename + ".previous");
            if (destination.exists() && !destination.renameTo(backup)) {
                throw new IllegalStateException("Could not safely replace the previous model.");
            }
            if (!temporary.renameTo(destination)) {
                if (backup.exists()) backup.renameTo(destination);
                throw new IllegalStateException("Could not move the validated model into place.");
            }
            if (backup.exists()) backup.delete();
            return new InstallResult(destination, digest);
        } catch (Exception error) {
            if (temporary.exists()) temporary.delete();
            throw error;
        }
    }

    private static void validate(Context context, File model, Asset asset) throws Exception {
        switch (asset) {
            case SCRFD:
                // FaceFusion's standard SCRFD detector input size is 640x640.
                try (ScrfdOnnxRunner ignored = new ScrfdOnnxRunner(
                        model.getAbsolutePath(), 640, 640)) {
                    // Constructor validates FLOAT input and nine output tensor sizes/order.
                }
                break;
            case ARCFACE:
                try (ArcFaceOnnxRunner ignored = new ArcFaceOnnxRunner(model.getAbsolutePath())) {
                    // Constructor validates the expected ArcFace input and 512-D output.
                }
                break;
            case INSWAPPER:
                try (InSwapperOnnxRunner ignored = new InSwapperOnnxRunner(model.getAbsolutePath())) {
                    // Constructor validates the FaceFusion INSwapper input/output signatures.
                }
                float[] emap = OnnxLastFloatInitializerReader.extractInSwapperEmap(model);
                if (emap.length != 512 * 512) {
                    throw new IllegalArgumentException("INSwapper EMAP must contain 512 x 512 values.");
                }
                break;
            case TWODFAN4:
                try (TwoDfan4OnnxRunner ignored = new TwoDfan4OnnxRunner(model.getAbsolutePath())) {
                    // Validate FaceFusion 2DFAN4 input and 68-point outputs.
                }
                break;
            case MEDIAPIPE_FACE_LANDMARKER:
                try (MediaPipeFaceMeshLandmarker ignored = new MediaPipeFaceMeshLandmarker(context, model)) {
                    // Create the task to validate the selected .task model bundle.
                }
                break;
            default:
                throw new IllegalArgumentException("Unsupported model type.");
        }
    }

    private static String sha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream input = new FileInputStream(file)) {
            byte[] buffer = new byte[64 * 1024];
            int count;
            while ((count = input.read(buffer)) != -1) digest.update(buffer, 0, count);
        }
        StringBuilder result = new StringBuilder();
        for (byte value : digest.digest()) result.append(String.format("%02x", value & 0xff));
        return result.toString();
    }

    public static File getInstalledFile(Context context, Asset asset) {
        return new File(new File(context.getFilesDir(), "facefusion_models"), asset.filename);
    }
}
