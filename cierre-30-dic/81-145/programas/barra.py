from comun import *
H,W=752,560
def mbarra():
    m=np.zeros((H,W),np.uint8)
    for pol in ([(22,289),(54,291),(54,307),(22,304)],[(100,290),(150,293),(420,303),(420,315),(150,307),(100,308)],[(154,262),(173,262),(173,327),(154,327)],[(416,299),(442,301),(442,317),(416,315)],[(474,299),(556,310),(556,330),(474,322)]):
        cv2.fillPoly(m,[np.array(pol,np.int32)],255,cv2.LINE_AA)
    d=np.zeros_like(m); cv2.ellipse(d,(95,296),(45,61),0,0,360,255,-1,cv2.LINE_AA); d[:,118:]=0; m=np.maximum(m,d)
    cv2.ellipse(m,(472,312),(36,63),0,0,360,255,-1,cv2.LINE_AA)
    return m.astype(np.float32)/255
MANOS=[(170,282,209,318),(350,286,397,322)]
# corrimiento de la barra en cada postura respecto de la 3 (medido en los dos discos)
DYL=[78,44,0,-31,-69]; DYR=[87,49,0,-34,-77]; DXL=[0,0,0,1,1]; DXR=[-5,-2,0,1,2]
def mapa(u):
    """u en 0..4: devuelve dx(x), dy(x)"""
    g=lambda L:float(np.interp(u,[0,1,2,3,4],L))
    xs=np.arange(W,dtype=np.float32); k=(xs-85)/(472-85)
    return g(DXL)+(g(DXR)-g(DXL))*k, g(DYL)+(g(DYR)-g(DYL))*k
def mueve(img,u,orden=cv2.INTER_LINEAR):
    dx,dy=mapa(u); gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    return cv2.remap(img,gx-dx[None,:],gy-dy[None,:],orden,borderValue=0)
