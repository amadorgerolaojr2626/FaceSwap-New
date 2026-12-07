package com.rate5.faceswapstudio.facefusion;
import android.graphics.Bitmap;
/** FaceFusion-compatible 2DFAN4 68-point landmark inference. */
public final class TwoDfan4Landmarker {
 public static final class Result { public final float[] pointsXY; public final float confidence; Result(float[] p,float c){pointsXY=p;confidence=c;} }
 private TwoDfan4Landmarker(){}
 public static Result detect(Bitmap image,ScrfdOutputDecoder.Detection face,TwoDfan4OnnxRunner runner)throws Exception{
  if(image==null||image.isRecycled()||face==null||runner==null)throw new IllegalArgumentException("Image, selected face, and 2DFAN4 runner are required.");
  float bw=Math.max(1f,face.box[2]-face.box[0]),bh=Math.max(1f,face.box[3]-face.box[1]);
  // Rotate the face upright before inference. Size the crop from the rotated
  // bounding-box extents, not the unrotated detector box: at 35-45 degrees a
  // square face box grows by up to sqrt(2), and the old scale clipped cheeks,
  // forehead or chin at the 256px crop boundary, producing warped landmarks.
  double roll=Math.atan2(face.landmarks[3]-face.landmarks[1],face.landmarks[2]-face.landmarks[0]);
  double ang=-roll,co=Math.cos(ang),si=Math.sin(ang);
  double rotatedWidth=Math.abs(co)*bw+Math.abs(si)*bh;
  double rotatedHeight=Math.abs(si)*bw+Math.abs(co)*bh;
  float scale=(float)(195.0/Math.max(rotatedWidth,rotatedHeight));
  double tx=(256-(face.box[0]+face.box[2])*scale)*.5,ty=(256-(face.box[1]+face.box[3])*scale)*.5;
  double a=co*scale,b=-si*scale,c=si*scale,d=co*scale;
  double mx=co*tx-si*ty+128-co*128+si*128,my=si*tx+co*ty+128-si*128-co*128,det=a*d-b*c;
  if(!Double.isFinite(det)||Math.abs(det)<1e-12)throw new IllegalArgumentException("2DFAN4 crop transform is invalid.");
  int w=image.getWidth(),h=image.getHeight();int[] pix=new int[w*h];image.getPixels(pix,0,w,0,0,w,h);
  float[] chw=new float[3*65536];int plane=65536;
  for(int y=0;y<256;y++)for(int x=0;x<256;x++){double px=x-mx,py=y-my,sx=(d*px-b*py)/det,sy=(-c*px+a*py)/det;int color=sample(pix,w,h,sx,sy),i=y*256+x;chw[i]=((color>>>16)&255)/255f;chw[plane+i]=((color>>>8)&255)/255f;chw[2*plane+i]=(color&255)/255f;}
  TwoDfan4OnnxRunner.Output out=runner.run(chw);float[] pts=new float[136];
  for(int i=0;i<68;i++){double px=out.prediction[i*3]/64.0*256-mx,py=out.prediction[i*3+1]/64.0*256-my;double ix=(d*px-b*py)/det,iy=(-c*px+a*py)/det;if(!Double.isFinite(ix)||!Double.isFinite(iy))throw new IllegalStateException("2DFAN4 returned non-finite landmarks.");pts[i*2]=(float)ix;pts[i*2+1]=(float)iy;}
  double conf=0;for(int i=0;i<68;i++){float max=0;for(int j=0;j<4096;j++){float v=out.heatmap[i*4096+j];if(Float.isFinite(v)&&v>max)max=v;}conf+=max;}
  return new Result(pts,(float)Math.max(0,Math.min(1,(conf/68)/.9)));
 }
 public static float[] toFivePoints(float[] p){if(p==null||p.length!=136)throw new IllegalArgumentException("Exactly 68 (x,y) landmarks are required.");float[] f=new float[10];avg(p,36,42,f,0);avg(p,42,48,f,2);f[4]=p[60];f[5]=p[61];f[6]=p[96];f[7]=p[97];f[8]=p[108];f[9]=p[109];return f;}
 private static void avg(float[]p,int s,int e,float[]o,int k){double x=0,y=0;for(int i=s;i<e;i++){x+=p[i*2];y+=p[i*2+1];}o[k]=(float)(x/(e-s));o[k+1]=(float)(y/(e-s));}
 private static int sample(int[]p,int w,int h,double x,double y){x=Math.max(0,Math.min(w-1,x));y=Math.max(0,Math.min(h-1,y));int x0=(int)Math.floor(x),y0=(int)Math.floor(y),x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1);double fx=x-x0,fy=y-y0;int p00=p[y0*w+x0],p10=p[y0*w+x1],p01=p[y1*w+x0],p11=p[y1*w+x1];int r=mix(p00>>16&255,p10>>16&255,p01>>16&255,p11>>16&255,fx,fy),g=mix(p00>>8&255,p10>>8&255,p01>>8&255,p11>>8&255,fx,fy),b=mix(p00&255,p10&255,p01&255,p11&255,fx,fy);return 0xff000000|r<<16|g<<8|b;}
 private static int mix(int a,int b,int c,int d,double x,double y){double t=a+(b-a)*x,u=c+(d-c)*x;return Math.max(0,Math.min(255,(int)Math.round(t+(u-t)*y)));}
}