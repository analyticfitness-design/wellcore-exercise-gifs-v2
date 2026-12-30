import numpy as np,cv2
def cable(p,a):
    L=np.zeros((752*3,560*3,4),np.uint8);p3=(int(p[0]*3),int(p[1]*3));a3=(int(a[0]*3),int(a[1]*3))
    cv2.line(L,p3,a3,(22,22,24,255),8,cv2.LINE_AA);cv2.line(L,(p3[0],p3[1]-2),(a3[0],a3[1]-2),(78,80,84,255),2,cv2.LINE_AA)
    l=cv2.resize(L,(560,752),interpolation=cv2.INTER_AREA).astype(np.float32);return l
