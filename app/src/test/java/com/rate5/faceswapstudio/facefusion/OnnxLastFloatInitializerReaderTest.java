package com.rate5.faceswapstudio.facefusion;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.fail;

public class OnnxLastFloatInitializerReaderTest {
    @Rule
    public TemporaryFolder temporaryFolder = new TemporaryFolder();

    @Test
    public void extractsFloat32RawEmap() throws Exception {
        byte[] raw = new byte[512 * 512 * 4];
        ByteBuffer values = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 512 * 512; i++) {
            values.putFloat(i == 0 ? 1.25f : (i == 1 ? -2.5f : 0.0f));
        }

        float[] emap = extract(writeModel(tensor(1, raw)));
        assertEquals(262144, emap.length);
        assertEquals(1.25f, emap[0], 0.0f);
        assertEquals(-2.5f, emap[1], 0.0f);
    }

    @Test
    public void extractsFloat16RawEmap() throws Exception {
        byte[] raw = new byte[512 * 512 * 2];
        ByteBuffer values = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 512 * 512; i++) {
            values.putShort(i == 0 ? (short) 0x3c00 : (i == 1 ? (short) 0xc000 : (short) 0));
        }

        float[] emap = extract(writeModel(tensor(10, raw)));
        assertEquals(1.0f, emap[0], 0.0f);
        assertEquals(-2.0f, emap[1], 0.0f);
    }

    @Test
    public void extractsPackedFloat32Data() throws Exception {
        ByteArrayOutputStream packed = new ByteArrayOutputStream();
        ByteBuffer values = ByteBuffer.allocate(512 * 512 * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 512 * 512; i++) {
            values.putFloat(i == 0 ? 3.5f : (i == 1 ? -0.75f : 0.0f));
        }
        packed.write(values.array());

        ByteArrayOutputStream tensor = new ByteArrayOutputStream();
        writeLengthDelimited(tensor, 1, packedVarints(512, 512));
        writeVarintField(tensor, 2, 1);
        writeLengthDelimited(tensor, 4, packed.toByteArray());

        float[] emap = extract(writeModel(tensor.toByteArray()));
        assertEquals(3.5f, emap[0], 0.0f);
        assertEquals(-0.75f, emap[1], 0.0f);
    }

    @Test
    public void rejectsWrongInitializerShape() throws Exception {
        ByteArrayOutputStream body = new ByteArrayOutputStream();
        writeLengthDelimited(body, 1, packedVarints(512, 256));
        writeVarintField(body, 2, 1);
        writeLengthDelimited(body, 9, new byte[512 * 256 * 4]);
        try {
            extract(writeModel(body.toByteArray()));
            fail("Expected invalid shape to be rejected");
        } catch (java.io.IOException expected) {
            assertEquals(true, expected.getMessage().contains("512 x 512"));
        }
    }

    private float[] extract(File file) throws Exception {
        return OnnxLastFloatInitializerReader.extractInSwapperEmap(file);
    }

    private File writeModel(byte[] tensor) throws Exception {
        ByteArrayOutputStream graph = new ByteArrayOutputStream();
        writeLengthDelimited(graph, 5, tensor);
        ByteArrayOutputStream model = new ByteArrayOutputStream();
        writeLengthDelimited(model, 7, graph.toByteArray());
        File file = temporaryFolder.newFile("test-model.onnx");
        try (FileOutputStream output = new FileOutputStream(file)) {
            output.write(model.toByteArray());
        }
        return file;
    }

    private byte[] tensor(int dataType, byte[] raw) throws Exception {
        ByteArrayOutputStream tensor = new ByteArrayOutputStream();
        writeLengthDelimited(tensor, 1, packedVarints(512, 512));
        writeVarintField(tensor, 2, dataType);
        writeLengthDelimited(tensor, 9, raw);
        return tensor.toByteArray();
    }

    private byte[] packedVarints(long... values) throws Exception {
        ByteArrayOutputStream packed = new ByteArrayOutputStream();
        for (long value : values) writeVarint(packed, value);
        return packed.toByteArray();
    }

    private void writeVarintField(ByteArrayOutputStream out, int field, long value)
            throws Exception {
        writeVarint(out, ((long) field << 3));
        writeVarint(out, value);
    }

    private void writeLengthDelimited(ByteArrayOutputStream out, int field, byte[] bytes)
            throws Exception {
        writeVarint(out, ((long) field << 3) | 2L);
        writeVarint(out, bytes.length);
        out.write(bytes);
    }

    private void writeVarint(ByteArrayOutputStream out, long value) throws Exception {
        while ((value & ~0x7fL) != 0L) {
            out.write((int) ((value & 0x7fL) | 0x80L));
            value >>>= 7;
        }
        out.write((int) value);
    }
}
