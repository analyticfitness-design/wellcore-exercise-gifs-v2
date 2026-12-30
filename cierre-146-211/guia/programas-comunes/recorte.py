"""Quita el fondo blanco sin dejar borde claro: alfa por mezcla con el color interior más cercano."""
import sys,cv2,numpy as np
from scipy import ndimage as nd
def recortar(p,islas=1,pelo=None):
    im=cv2.imread(p)[...,::-1].astype(np.float32); mn=im.min(2)
    cl=mn>232; lab,n=nd.label(cl); bordes=set(np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]]))-{0}
    fondo=np.isin(lab,list(bordes)); fig=~fondo
    l,n=nd.label(fig); t=nd.sum(fig,l,range(1,n+1)); fig=np.isin(l,1+np.argsort(t)[::-1][:islas])
    ndent=nd.binary_erosion(fig,iterations=3)
    d,(iy,ix)=nd.distance_transform_edt(~ndent,return_indices=True)
    F=im[iy,ix]; F=cv2.GaussianBlur(F,(0,0),1.); F[ndent]=im[ndent]
    v=255-F; a=((255-im)*v).sum(2)/np.maximum((v*v).sum(2),1); a=np.clip(a,0,1)
    a[ndent]=1; a[nd.binary_erosion(fig,iterations=2)]=np.maximum(a,.0)[nd.binary_erosion(fig,iterations=2)].clip(.9,1)
    a[~nd.binary_dilation(fig,iterations=2)]=0; a[a<.04]=0
    # mechones claros contra el blanco: se despejan con el color del pelo de más adentro
    if pelo:
        x0,y0,x1,y1=pelo; dd=nd.distance_transform_edt(fig); prof=nd.binary_erosion(fig,iterations=14)
        _,(jy,jx)=nd.distance_transform_edt(~prof,return_indices=True); G=cv2.GaussianBlur(im,(0,0),4)[jy,jx]
        z=np.zeros(fig.shape,bool); z[y0:y1,x0:x1]=1; z&=(dd<16)&(im.min(2)>105)&((im.max(2)-im.min(2))<62)
        w=255-G; b=np.clip(((255-im)*w).sum(2)/(w*w).sum(2),0,1); z&=b<.8
        a[z]=np.minimum(a[z],np.clip(b[z]*1.05-.04,0,1)); F[z]=G[z]
    # suaviza el escalón sin ensanchar
    a=np.minimum(a,cv2.GaussianBlur(a.astype(np.float32),(0,0),.7)*1.08).clip(0,1)
    return np.dstack([F,a*255]).round().clip(0,255).astype(np.uint8)
if __name__=='__main__':
    o=recortar(sys.argv[1],pelo=tuple(map(int,sys.argv[4].split(','))) if len(sys.argv)>4 else None); cv2.imwrite(sys.argv[2],cv2.cvtColor(o,cv2.COLOR_RGBA2BGRA)); a=o[...,3:]/255.
    y,x=np.where(o[...,3]>128);print('caja',x.min(),y.min(),x.max(),y.max())
    v=[(o[...,:3]*a+np.array(b)*(1-a)) for b in((17,17,20),(246,241,232))]
    cv2.imwrite(sys.argv[3],np.hstack(v)[...,::-1].clip(0,255).astype(np.uint8))
