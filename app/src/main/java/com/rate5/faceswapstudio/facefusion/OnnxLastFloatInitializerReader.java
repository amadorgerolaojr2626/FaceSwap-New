package com.rate5.faceswapstudio.facefusion;

import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads the final GraphProto.initializer TensorProto from an ONNX file and
 * returns its float values. This mirrors FaceFusion's use of
 * model.graph.initializer[-1] for the INSwapper EMAP matrix.
 *
 * The parser uses file offsets so it does not load the complete ONNX model
 * into memory. It supports TensorProto.float_data and TensorProto.raw_data.
 * External tensor data and non-float initializers are rejected explicitly.
 *
 * This class intentionally does not assume that every ONNX model's final
 * initializer is EMAP. Callers must validate the returned dimensions and
 * model provenance before using it.
 */
public final class OnnxLastFloatInitializerReader {
    private static final int MODEL_PROTO_GRAPH_FIELD = 7;
    private static final int GRAPH_PROTO_INITIALIZER_FIELD = 5;
    private static final int TENSOR_PROTO_DIMS_FIELD = 1;
    private static final int TENSOR_PROTO_DATA_TYPE_FIELD = 2;
    private static final int TENSOR_PROTO_FLOAT_DATA_FIELD = 4;
    private static final int TENSOR_PROTO_RAW_DATA_FIELD = 9;
    private static final int ONNX_FLOAT = 1;
    private static final int ONNX_FLOAT16 = 10;

    private OnnxLastFloatInitializerReader() {
    }

    /** Extracts the last graph initializer, requiring a 512 x 512 FLOAT or FLOAT16 tensor. */
    public static float[] extractInSwapperEmap(File onnxFile) throws IOException {
        if (onnxFile == null || !onnxFile.isFile()) {
            throw new IOException("Select a valid ONNX model file.");
        }

        try (RandomAccessFile file = new RandomAccessFile(onnxFile, "r")) {
            long fileEnd = file.length();
            Field graphField = findLastLengthDelimitedField(
                    file, 0L, fileEnd, MODEL_PROTO_GRAPH_FIELD);
            if (graphField == null) {
                throw new IOException("ONNX ModelProto does not contain a graph.");
            }

            Field lastInitializer = findLastLengthDelimitedField(
                    file, graphField.payloadStart, graphField.payloadEnd,
                    GRAPH_PROTO_INITIALIZER_FIELD);
            if (lastInitializer == null) {
                throw new IOException("ONNX graph has no initializers.");
            }

            TensorData tensor = readTensor(file, lastInitializer.payloadStart,
                    lastInitializer.payloadEnd);
            if (tensor.dataType != ONNX_FLOAT && tensor.dataType != ONNX_FLOAT16) {
                throw new IOException("The final ONNX initializer is neither FLOAT nor FLOAT16.");
            }
            if (tensor.dims.length != 2 || tensor.dims[0] != 512 || tensor.dims[1] != 512) {
                throw new IOException("The final initializer is not a 512 x 512 EMAP tensor.");
            }

            float[] values = tensor.values;
            if (values == null || values.length != 512 * 512) {
                throw new IOException("The final initializer does not contain 262144 float values.");
            }
            for (int i = 0; i < values.length; i++) {
                if (Float.isNaN(values[i]) || Float.isInfinite(values[i])) {
                    throw new IOException("EMAP contains a non-finite value at index " + i + ".");
                }
            }
            return values;
        }
    }

    private static Field findLastLengthDelimitedField(
            RandomAccessFile file, long start, long end, int wantedField) throws IOException {
        long position = start;
        Field last = null;
        while (position < end) {
            file.seek(position);
            long tag = readVarint(file, end);
            if (tag == 0) {
                throw new IOException("Invalid protobuf tag in ONNX model.");
            }
            int fieldNumber = (int) (tag >>> 3);
            int wireType = (int) (tag & 7);
            long payloadStart;
            long payloadEnd;
            if (wireType == 2) {
                long length = readVarint(file, end);
                payloadStart = file.getFilePointer();
                payloadEnd = checkedEnd(payloadStart, length, end);
                if (fieldNumber == wantedField) {
                    last = new Field(payloadStart, payloadEnd);
                }
            } else {
                skipField(file, wireType, end);
                payloadEnd = file.getFilePointer();
            }
            position = payloadEnd;
        }
        return last;
    }

    private static TensorData readTensor(RandomAccessFile file, long start, long end)
            throws IOException {
        long[] dims = new long[0];
        int dataType = 0;
        List<Float> floatData = new ArrayList<>();
        long rawDataStart = -1L;
        long rawDataLength = -1L;

        long position = start;
        while (position < end) {
            file.seek(position);
            long tag = readVarint(file, end);
            if (tag == 0) {
                throw new IOException("Invalid TensorProto tag.");
            }
            int field = (int) (tag >>> 3);
            int wire = (int) (tag & 7);

            if (field == TENSOR_PROTO_DIMS_FIELD) {
                if (wire == 0) {
                    dims = append(dims, readVarint(file, end));
                } else if (wire == 2) {
                    long length = readVarint(file, end);
                    long packedEnd = checkedEnd(file.getFilePointer(), length, end);
                    while (file.getFilePointer() < packedEnd) {
                        dims = append(dims, readVarint(file, packedEnd));
                    }
                } else {
                    throw new IOException("Unsupported TensorProto dims encoding.");
                }
            } else if (field == TENSOR_PROTO_DATA_TYPE_FIELD && wire == 0) {
                dataType = (int) readVarint(file, end);
            } else if (field == TENSOR_PROTO_FLOAT_DATA_FIELD) {
                if (wire == 5) {
                    floatData.add(readFloat(file, end));
                } else if (wire == 2) {
                    long length = readVarint(file, end);
                    long packedEnd = checkedEnd(file.getFilePointer(), length, end);
                    if ((length & 3L) != 0L) {
                        throw new IOException("Invalid packed float_data length.");
                    }
                    while (file.getFilePointer() < packedEnd) {
                        floatData.add(readFloat(file, packedEnd));
                    }
                } else {
                    throw new IOException("Unsupported TensorProto float_data encoding.");
                }
            } else if (field == TENSOR_PROTO_RAW_DATA_FIELD && wire == 2) {
                long length = readVarint(file, end);
                rawDataStart = file.getFilePointer();
                rawDataLength = length;
                file.seek(checkedEnd(rawDataStart, length, end));
            } else {
                skipField(file, wire, end);
            }
            position = file.getFilePointer();
        }

        if (rawDataStart < 0L && !floatData.isEmpty() && dataType != ONNX_FLOAT) {
            throw new IOException("TensorProto.float_data is only supported for FLOAT32 tensors.");
        }

        long elementCount = 1L;
        for (long dimension : dims) {
            if (dimension <= 0L || elementCount > Integer.MAX_VALUE / dimension) {
                throw new IOException("ONNX initializer dimensions are invalid or too large.");
            }
            elementCount *= dimension;
        }
        float[] values;
        if (rawDataStart >= 0L) {
            long bytesPerValue = dataType == ONNX_FLOAT16 ? 2L : 4L;
            if (elementCount > Long.MAX_VALUE / bytesPerValue
                    || rawDataLength != elementCount * bytesPerValue) {
                throw new IOException("ONNX initializer raw_data length does not match its dimensions.");
            }
            values = new float[(int) elementCount];
            file.seek(rawDataStart);
            byte[] chunk = new byte[(int) rawDataLength];
            file.readFully(chunk);
            ByteBuffer buffer = ByteBuffer.wrap(chunk).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < values.length; i++) {
                values[i] = dataType == ONNX_FLOAT16
                        ? halfToFloat(buffer.getShort()) : buffer.getFloat();
            }
        } else {
            if (floatData.size() != elementCount) {
                throw new IOException("ONNX initializer float_data length does not match its dimensions.");
            }
            values = new float[floatData.size()];
            for (int i = 0; i < values.length; i++) {
                values[i] = floatData.get(i);
            }
        }
        return new TensorData(dims, dataType, values);
    }

    private static float halfToFloat(short half) {
        int bits = half & 0xffff;
        int sign = (bits & 0x8000) << 16;
        int exponent = (bits >>> 10) & 0x1f;
        int fraction = bits & 0x03ff;
        int floatBits;
        if (exponent == 0) {
            if (fraction == 0) {
                floatBits = sign;
            } else {
                int e = -14;
                while ((fraction & 0x0400) == 0) {
                    fraction <<= 1;
                    e--;
                }
                fraction &= 0x03ff;
                floatBits = sign | ((e + 127) << 23) | (fraction << 13);
            }
        } else if (exponent == 0x1f) {
            floatBits = sign | 0x7f800000 | (fraction << 13);
        } else {
            floatBits = sign | ((exponent - 15 + 127) << 23) | (fraction << 13);
        }
        return Float.intBitsToFloat(floatBits);
    }

    private static void skipField(RandomAccessFile file, int wireType, long end)
            throws IOException {
        switch (wireType) {
            case 0:
                readVarint(file, end);
                break;
            case 1:
                seekForward(file, 8L, end);
                break;
            case 2:
                long length = readVarint(file, end);
                seekForward(file, length, end);
                break;
            case 5:
                seekForward(file, 4L, end);
                break;
            default:
                throw new IOException("Unsupported protobuf wire type: " + wireType);
        }
    }

    private static long readVarint(RandomAccessFile file, long end) throws IOException {
        long result = 0L;
        for (int shift = 0; shift < 64; shift += 7) {
            if (file.getFilePointer() >= end) {
                throw new EOFException("Unexpected end of ONNX protobuf.");
            }
            int b = file.readUnsignedByte();
            if (shift == 63 && (b & 0xfe) != 0) {
                throw new IOException("Invalid protobuf varint.");
            }
            result |= (long) (b & 0x7f) << shift;
            if ((b & 0x80) == 0) {
                return result;
            }
        }
        throw new IOException("Invalid protobuf varint.");
    }

    private static float readFloat(RandomAccessFile file, long end) throws IOException {
        if (file.getFilePointer() + 4L > end) {
            throw new EOFException("Unexpected end of float_data.");
        }
        return Float.intBitsToFloat(Integer.reverseBytes(file.readInt()));
    }

    private static void seekForward(RandomAccessFile file, long count, long end)
            throws IOException {
        if (count < 0L) {
            throw new IOException("Negative protobuf field length.");
        }
        long target = checkedEnd(file.getFilePointer(), count, end);
        file.seek(target);
    }

    private static long checkedEnd(long start, long length, long end) throws IOException {
        if (length < 0L || start < 0L || length > end - start) {
            throw new IOException("ONNX protobuf field exceeds its parent message.");
        }
        return start + length;
    }

    private static long[] append(long[] source, long value) {
        long[] result = new long[source.length + 1];
        System.arraycopy(source, 0, result, 0, source.length);
        result[source.length] = value;
        return result;
    }

    private static final class Field {
        final long payloadStart;
        final long payloadEnd;

        Field(long payloadStart, long payloadEnd) {
            this.payloadStart = payloadStart;
            this.payloadEnd = payloadEnd;
        }
    }

    private static final class TensorData {
        final long[] dims;
        final int dataType;
        final float[] values;

        TensorData(long[] dims, int dataType, float[] values) {
            this.dims = dims;
            this.dataType = dataType;
            this.values = values;
        }
    }
}
