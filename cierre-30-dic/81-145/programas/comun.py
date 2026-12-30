import json,sys,numpy as np,cv2
from PIL import Image
sys.path.insert(0,'/root/w/t3')
D='/root/w/t3/codex_in/r1'
L=json.load(open('/mnt/project-files/ejercicios-animados/codex-posturas/lienzo.json'))
def llave(ruta):
    a=np.array(Image.open(ruta).convert('RGB')).astype(np.float32)
    bg=np.median(a[:40].reshape(-1,3),0)
    g=a[...,1]-np.maximum(a[...,0],a[...,2])
    gb=bg[1]-max(bg[0],bg[2])
    al=1-np.clip((g-18)/(gb-18-28),0,1)
    al[al<.04]=0; al[al>.97]=1
    # color sin la mezcla del fondo, y sin filo verde
    c=(a-(1-al[...,None])*bg)/np.maximum(al[...,None],.12); c=np.clip(c,0,255)
    m=np.maximum(c[...,0],c[...,2]); c[...,1]=np.minimum(c[...,1],m+4)
    # filo: cerca del fondo, el verde de la piel se baja a lo que le corresponde
    orilla=cv2.dilate((al<.9).astype(np.uint8),np.ones((9,9)))>0
    r,b=c[...,0],c[...,2]; piel=orilla&(r>b+12)
    c[...,1]=np.where(piel,np.minimum(c[...,1],r*.66+b*.34),np.where(orilla,np.minimum(c[...,1],(r+b)/2+3),c[...,1]))
    # el color de la orilla se toma del punto de adentro más cercano (sin halo)
    from scipy import ndimage as nd
    den=cv2.erode((al>.95).astype(np.uint8),np.ones((5,5)))>0
    d,(iy,ix)=nd.distance_transform_edt(~den,return_indices=True)
    q=(al>0)&(~den)&(d<=6); c[q]=c[iy[q],ix[q]]
    al=np.where(d>6,al,np.minimum(al,cv2.GaussianBlur(cv2.erode(al.astype(np.float32),np.ones((3,3))),(0,0),.8)))
    return np.dstack([c*al[...,None],al*255]).astype(np.float32)
def pose(e,i,W=560,H=752):
    z=L[f'{e}/pose{i}']; p=llave(f'{D}/{e}/pose{i}.png'); s=z['escala']; sw,sh=z['tamano_origen']
    k=W/(sw*s)
    fuera=(p[:max(0,int(z['y'])-2),:,3]>128).sum()+(p[int(z['y']+sh*s)+2:,:,3]>128).sum()
    M=np.float32([[k,0,-z['x']*k],[0,k,-z['y']*k]])
    g=cv2.GaussianBlur(p,(0,0),max(.01,.32*(1/k-1)))
    return cv2.warpAffine(g,M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255),int(fuera)
def pre(f):
    f=f.astype(np.float32); return np.dstack([f[...,:3]*(f[...,3:]/255),f[...,3]])
def des(p):
    a=p[...,3:]; return np.dstack([(p[...,:3]*255/np.maximum(a,1)).clip(0,255),a.clip(0,255)]).round().astype(np.uint8)
def sobre(f,fondo=(236,232,224)):
    a=f[...,3:]/255.; return (f[...,:3]*a+np.array(fondo)*(1-a)).astype(np.uint8)

def dif_tol(a,b,r=1,s=1.0):
    """diferencia tolerante a un corrimiento de r puntos (para no contar el temblor de los bordes)"""
    def va(x,y):
        m=None
        for dy in range(-r,r+1):
            for dx in range(-r,r+1):
                d=np.abs(x-np.roll(y,(dy,dx),(0,1))).max(-1); m=d if m is None else np.minimum(m,d)
        return m
    return cv2.GaussianBlur(np.maximum(va(a,b),va(b,a)),(0,0),s)
