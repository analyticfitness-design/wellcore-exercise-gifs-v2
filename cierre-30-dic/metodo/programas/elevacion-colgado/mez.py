import numpy as np,cv2
def mezcla(A,B,w,g=0.):
    """donde solo una de las dos imágenes tiene figura manda la más cercana; se borran los pedacitos sueltos"""
    d=np.abs(A[...,3]-B[...,3]);d=np.maximum(np.clip(d*1.6,0,1),g)[...,None];e=float(np.clip((w-.5)*12+.5,0,1));q=w*(1-d)+e*d;o=A*(1-q)+B*q
    s=(o[...,3]>.35).astype(np.uint8);s=cv2.morphologyEx(s,cv2.MORPH_OPEN,np.ones((3,3)));n,l,st,_=cv2.connectedComponentsWithStats(s)
    m=cv2.dilate(np.isin(l,[i for i in range(1,n) if st[i,4]>1500]).astype(np.uint8),np.ones((5,5)));m=cv2.GaussianBlur(m.astype(np.float32),(0,0),.6);return (o*m[...,None]).astype(np.float32)
