"""182 m: sin el blanco encerrado en la base del agarre."""
import sys,runpy,numpy as np,cv2
import b2_182m as km
_asa=km.asa
def asa():
    a=_asa().copy();al=np.maximum(a[...,3:],1);c=a[...,:3]/al*255
    m=(c.min(2)>150)&((c.max(2)-c.min(2))<50)&(a[...,3]>10)
    m=cv2.dilate(m.astype(np.uint8),np.ones((2,2),np.uint8))>0
    print('blanco borrado',int(m.sum()));a[m]=0;return a
km.asa=asa
sys.argv=['b2_182.py','m']+sys.argv[1:]
runpy.run_path('b2_182.py',run_name='__main__')
