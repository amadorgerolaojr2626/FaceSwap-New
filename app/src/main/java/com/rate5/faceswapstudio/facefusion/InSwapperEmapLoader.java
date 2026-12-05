package com.rate5.faceswapstudio.facefusion;

import android.content.res.AssetManager;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Loads the exact little-endian float32 EMAP extracted from the matching ONNX model. */
public final class InSwapperEmapLoader {
    public static final String ASSET_NAME = "inswapper_emap.f32";
    private static final int EXPECTED_BYTES =
            InSwapperEmbedding.EMBEDDING_SIZE
                    * InSwapperEmbedding.EMBEDDING_SIZE * Float.BYTES;

    private InSwapperEmapLoader() { }

    public static float[] load(AssetManager assets) throws IOException {
        byte[] bytes;
        try (InputStream input = assets.open(ASSET_NAME);
             ByteArrayOutputStream output = new ByteArrayOutputStream(EXPECTED_BYTES)) {
            byte[] chunk = new byte[8192];
            int count;
            while ((count = input.read(chunk)) != -1) {
                output.write(chunk, 0, count);
                if (output.size() > EXPECTED_BYTES) {
                    throw new IOException("INSwapper EMAP asset is larger than expected.");
                }
            }
            bytes = output.toByteArray();
        }
        if (bytes.length != EXPECTED_BYTES) {
            throw new IOException("INSwapper EMAP asset has " + bytes.length
                    + " bytes; expected " + EXPECTED_BYTES
                    + ". Extract it from the exact inswapper_128_fp16.onnx model.");
        }

        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        float[] values = new float[EXPECTED_BYTES / Float.BYTES];
        for (int i = 0; i < values.length; i++) {
            values[i] = buffer.getFloat();
            if (!Float.isFinite(values[i])) {
                throw new IOException("INSwapper EMAP contains a non-finite value.");
            }
        }
        return values;
    }
}
