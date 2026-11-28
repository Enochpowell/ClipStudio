"""Composition-preserving 2D camera simulation and studio compositing."""
import cv2
import numpy as np

ANGLES=('Original','Left drift','Right drift','Elevated simulation','Overhead simulation','Auto director')

def camera(frame, angle, t=0):
    if angle=='Auto director': angle=ANGLES[int(t//5)%5]
    if angle=='Original': return frame.copy()
    h,w=frame.shape[:2]; x=w*.045; y=h*.045
    src=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    if angle=='Left drift': dst=src+np.float32([[-x,-y],[-x,y],[-x,-y],[-x,y]])
    elif angle=='Right drift': dst=src+np.float32([[x,y],[x,-y],[x,y],[x,-y]])
    else:
        k=1 if angle=='Elevated simulation' else 1.7
        dst=src+np.float32([[x*k,y*k],[-x*k,y*k],[x*k,-y],[-x*k,-y]])
    return cv2.warpPerspective(frame,cv2.getPerspectiveTransform(src,dst),(w,h),borderMode=cv2.BORDER_REFLECT_101)

def backdrop(w,h,kind,custom=''):
    if kind=='Custom image':
        im=cv2.imread(custom)
        if im is None: raise ValueError('Choose a readable background image')
        return cv2.resize(im,(w,h))
    yy,xx=np.mgrid[:h,:w]; glow=np.exp(-((xx-w*.75)/(w*.5))**2-((yy-h*.35)/(h*.5))**2)
    base=np.array([22,19,17] if kind=='Podcast studio' else [36,32,29]); tint=np.array([75,38,20] if kind=='Podcast studio' else [25,48,65]); im=np.uint8(np.clip(base+glow[:,:,None]*tint,0,255))
    for x in range(0,w,max(1,w//12)): cv2.line(im,(x,0),(x,int(h*.78)),(38,36,35),max(1,w//300))
    cv2.rectangle(im,(0,int(h*.8)),(w,h),(24,23,22),-1)
    return cv2.GaussianBlur(im,(0,0),max(1,w/150))

def composite(frame, alpha, background):
    return np.uint8(np.clip(frame*alpha+background*(1-alpha),0,255))
