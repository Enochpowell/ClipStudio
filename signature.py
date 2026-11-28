"""Shared title artwork for thumbnails, previews and opening overlays."""
from PIL import Image, ImageDraw, ImageFont
import cv2, numpy as np, subprocess

def artwork(size,title,position='Top',font='arial.ttf',color='#FFFFFF',spacing=2):
 w,h=size; im=Image.new('RGBA',size); d=ImageDraw.Draw(im)
 parts=title.split(' - '); lines=[' - '.join(parts[:-1]),parts[-1]] if len(parts)>1 else [title]
 y=int(h*{'Top':.17,'Chest':.55,'Bottom':.82,'Behind subject':.48}.get(position,.17))
 for i,line in enumerate(lines):
  n=max(12,int(w*(.045 if i==0 and len(lines)>1 else .075)))
  while True:
   try: f=ImageFont.truetype(font,n)
   except OSError:
    try: f=ImageFont.truetype('DejaVuSans.ttf',n)
    except OSError: f=ImageFont.load_default()
   widths=[d.textlength(c,font=f) for c in line]; gap=spacing*w/720; length=sum(widths)+gap*max(0,len(line)-1)
   if length<=w*.88 or n<=10: break
   n-=1
  x=(w-length)/2
  for c,cw in zip(line,widths):
   d.text((x,y),c,font=f,fill=color,stroke_width=max(1,w//360),stroke_fill='#171717',anchor='lt'); x+=cw+gap
  y+=int(n*1.45)
 return im

def blend(frame,layer,behind=False):
 a=np.asarray(layer).astype(np.float32)/255; alpha=a[:,:,3:4]
 if behind:
  from vision import session,mask
  alpha=alpha*(1-mask(session(),frame))
 return np.uint8(np.clip(frame*(1-alpha)+a[:,:,:3][:,:,::-1]*255*alpha,0,255))

def best_frame(path):
 c=cv2.VideoCapture(str(path)); count=int(c.get(cv2.CAP_PROP_FRAME_COUNT)); best=None; score=-1
 try:
  for frac in (.08,.2,.35,.5,.7,.85):
   c.set(cv2.CAP_PROP_POS_FRAMES,max(0,int((count-1)*frac))); ok,f=c.read()
   if not ok: continue
   gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY); s=cv2.Laplacian(gray,cv2.CV_64F).var()/(1+abs(gray.mean()-125)/80)
   if s>score: best,score=f,s
 finally: c.release()
 if best is None: raise ValueError('No thumbnail frame decoded')
 return best

def export(ff,path,folder,opts):
 thumb,opening,position,font,color,spacing,duration,animation=opts
 if not (thumb or opening): return
 frame=best_frame(path); h,w=frame.shape[:2]; layer=artwork((w,h),path.stem,position,font,color,spacing)
 if thumb:
  result=blend(frame,layer,position=='Behind subject'); Image.fromarray(cv2.cvtColor(result,cv2.COLOR_BGR2RGB)).save(folder/(path.stem+'.png'))
 if opening:
  overlay=path.with_suffix('.title.png'); target=path.with_suffix('.title.mp4'); layer.save(overlay)
  try:
   if position=='Behind subject':
    from vision import session,mask
    sess=session(); cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS) or 30
    proc=subprocess.Popen([ff,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-i',str(path),'-map','0:v','-map','1:a?','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-c:a','copy',str(target)],stdin=subprocess.PIPE)
    try:
     i=0; a=np.asarray(layer).astype(np.float32)/255
     while True:
      ok,f=cap.read()
      if not ok: break
      if i/fps<duration:
       fade=min(1,i/fps/.25,(duration-i/fps)/.25) if animation=='Fade' else 1; alpha=a[:,:,3:4]*(1-mask(sess,f))*max(0,fade); f=np.uint8(np.clip(f*(1-alpha)+a[:,:,:3][:,:,::-1]*255*alpha,0,255))
      proc.stdin.write(f.tobytes()); i+=1
    finally: cap.release(); proc.stdin.close(); code=proc.wait()
    if code: raise RuntimeError('Opening title encoding failed')
   else:
    effect=f',fade=t=in:st=0:d=0.25:alpha=1,fade=t=out:st={max(0,duration-.25)}:d=0.25:alpha=1' if animation=='Fade' else ''
    subprocess.run([ff,'-y','-loglevel','error','-i',str(path),'-loop','1','-framerate','30','-i',str(overlay),'-filter_complex',f"[1:v]format=rgba{effect}[title];[0:v][title]overlay=enable='lt(t,{duration})':shortest=1[v]",'-map','[v]','-map','0:a?','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-c:a','copy',str(target)],check=True)
   target.replace(path)
  finally:
   overlay.unlink(missing_ok=True); target.unlink(missing_ok=True)
