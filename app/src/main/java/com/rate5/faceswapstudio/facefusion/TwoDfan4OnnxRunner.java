package com.rate5.faceswapstudio.facefusion;

import ai.onnxruntime.*;
import java.lang.reflect.Array;
import java.nio.FloatBuffer;
import java.util.*;

public final class TwoDfan4OnnxRunner implements AutoCloseable {
    public static final int SIZE=256;
    private final OrtEnvironment env;
    private final OrtSession session;
    private final String inputName;
    private final String[] outputs;
    public static final class Output {
        public final float[] prediction, heatmap;
        Output(float[] p,float[] h){prediction=p;heatmap=h;}
    }
    public TwoDfan4OnnxRunner(String path) throws Exception {
        if(path==null||path.trim().isEmpty()) throw new IllegalArgumentException("2DFAN4 model path is required.");
        env=OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options=new OrtSession.SessionOptions();
        try { session=env.createSession(path,options); } finally { options.close(); }
        try {
            Map<String,NodeInfo> ins=session.getInputInfo();
            if(ins.size()!=1) throw new IllegalArgumentException("2DFAN4 must have one input.");
            Map.Entry<String,NodeInfo> in=ins.entrySet().iterator().next();
            if(!(in.getValue().getInfo() instanceof TensorInfo)) throw new IllegalArgumentException("2DFAN4 input must be a tensor.");
            TensorInfo ti=(TensorInfo)in.getValue().getInfo(); long[] sh=ti.getShape();
            if(ti.type!=OnnxJavaType.FLOAT||sh.length!=4||!dim(sh[0],1)||!dim(sh[1],3)||!dim(sh[2],256)||!dim(sh[3],256))
                throw new IllegalArgumentException("Expected FLOAT [1,3,256,256] input; got "+Arrays.toString(sh));
            inputName=in.getKey();
            if(session.getOutputInfo().size()!=2) throw new IllegalArgumentException("2DFAN4 must return two outputs.");
            outputs=session.getOutputInfo().keySet().toArray(new String[0]);
            validateOutput(outputs[0],204); validateOutput(outputs[1],278528);
        } catch(Exception e){session.close();throw e;}
    }
    private static boolean dim(long a,long b){return a==-1||a==b;}
    private void validateOutput(String name,int expected) throws OrtException {
        NodeInfo n=session.getOutputInfo().get(name);
        if(n==null||!(n.getInfo() instanceof TensorInfo)) throw new IllegalArgumentException("Invalid 2DFAN4 output "+name);
        TensorInfo t=(TensorInfo)n.getInfo(); if(t.type!=OnnxJavaType.FLOAT) throw new IllegalArgumentException("2DFAN4 outputs must be FLOAT.");
        long count=1; for(long d:t.getShape()){if(d<=0)throw new IllegalArgumentException("Dynamic 2DFAN4 output shape is unsupported.");count*=d;}
        if(count!=expected) throw new IllegalArgumentException("Unexpected 2DFAN4 output size for "+name+": "+count);
    }
    public synchronized Output run(float[] chw)throws Exception{
        if(chw==null||chw.length!=3*256*256)throw new IllegalArgumentException("2DFAN4 input must be 3x256x256.");
        for(float v:chw)if(!Float.isFinite(v)||v<0||v>1)throw new IllegalArgumentException("2DFAN4 input must be finite RGB [0,1].");
        try(OnnxTensor input=OnnxTensor.createTensor(env,FloatBuffer.wrap(chw),new long[]{1,3,256,256});
            OrtSession.Result result=session.run(Collections.singletonMap(inputName,input),new HashSet<>(Arrays.asList(outputs)))){
            float[] p=flatten(result.get(outputs[0]).get().getValue()),h=flatten(result.get(outputs[1]).get().getValue());
            if(p.length!=204||h.length!=278528)throw new IllegalStateException("2DFAN4 returned unexpected tensor sizes.");
            return new Output(p,h);
        }
    }
    private static float[] flatten(Object value){List<Float> v=new ArrayList<>();append(value,v);float[] a=new float[v.size()];for(int i=0;i<a.length;i++)a[i]=v.get(i);return a;}
    private static void append(Object a,List<Float> out){if(a==null||!a.getClass().isArray())throw new IllegalArgumentException("Invalid 2DFAN4 output.");for(int i=0;i<Array.getLength(a);i++){Object x=Array.get(a,i);if(x instanceof Float)out.add((Float)x);else if(x!=null&&x.getClass().isArray())append(x,out);else throw new IllegalArgumentException("2DFAN4 output is not FLOAT.");}}
    @Override public void close()throws Exception{session.close();}
}