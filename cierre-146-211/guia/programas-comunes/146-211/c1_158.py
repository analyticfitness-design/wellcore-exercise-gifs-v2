"""158 mujer: arreglos sobre los momentos ya armados (b1_158n): base completa, guia delantera continua, hombro lejano y
borde del top.  python3 c1_158.py foto i... | todo"""
import sys,numpy as np,cv2
from PIL import Image
from a1_base import sobre,pre,des,guardar
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
def poli(P,b=.6):
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),b) if b else m
RAW=np.load('/tmp/c1_158_raw.npy').astype(np.float32)
# viga delantera de la base, que salia cortada en x=248
VIGA=RAW*(poli([(243,662),(300,682),(310,690),(312,712),(303,722),(282,718),(243,706)],.6))[...,None]
# guia delantera: por delante del banco, hasta su tope
VAR=RAW*(poli([(222,500),(236,500),(238,512),(238,533),(235,540),(235,618),(221.5,618),(221.5,500)],.5))[...,None]
def arregla(a):
    p=pre(a).astype(np.float32)
    # trocito suelto del banco del hombre junto al soporte
    q=poli([(243,596),(256,596),(256,622),(245.5,622)],.4);p=p*(1-q*(np.clip((X-244.5),0,1)))[...,None]
    p=sobre(p,VIGA)
    # tramo grueso de la guia: se repite el perfil que se ve arriba, y debajo la varilla con su tope
    tramo=np.zeros_like(p);y0=486
    perfil=p[462:470,219:238].mean(0,keepdims=True)
    tramo[y0:508,219:238]=perfil
    xm=poli([(222.6,y0),(234.6,y0),(234.6,508),(222.6,508)],.45)
    p=sobre(VAR,p);p=sobre(tramo*xm[...,None],p)
    tope=np.zeros((H,W),np.float32);cv2.ellipse(tope,(int(228.6*16),int(508*16)),(int(7.4*16),int(3.2*16)),0,0,360,1.,-1,cv2.LINE_AA,4)
    p=sobre(np.dstack([np.array((38,38,41.),np.float32)*tope[...,None],tope*255]).astype(np.float32),p)
    z=des(np.round(p)).astype(np.float32)
    # punta de piel en el hombro lejano
    m=poli([(355.5,402),(372,402),(372,424),(361.6,424),(360.6,417),(359.2,411)],.6)
    z[...,3]*=1-m
    al=np.clip(z[...,3],0,255).astype(np.uint8)
    ab=cv2.morphologyEx((al>110).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    ab=np.clip(cv2.GaussianBlur(cv2.dilate(ab,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7),0,1)
    zona=poli([(346,388),(372,388),(372,428),(346,428)],0)
    z[...,3]=z[...,3]*(1-zona*(1-ab))
    def der(y):
        k=np.where(z[y,340:372,3]>128)[0];return 340+int(k[-1]) if len(k) else None
    for y in range(390,414):                                        # escalon hacia dentro = punta
        a_,b_=der(y),der(y+2)
        if a_ is not None and b_ is not None and a_-b_>=2 and der(y-8) is not None:
            x0,x1=der(y-8),b_
            for k in range(y-7,y+2):
                lim=x0+(x1-x0)*(k-(y-8))/10.+.5
                z[k,:,3][340:372]*=np.clip(lim+.5-np.arange(340,372),0,1)
    # borde roto del top junto a la axila: astillas negras bajo el brazo fuera, y el costado del top con un borde liso
    rgb=np.clip(z[...,:3],0,255).astype(np.uint8);lum=rgb.astype(np.float32)@np.array((.3,.59,.11),np.float32)
    ast=((poli([(246.5,428),(256,436),(265,450),(262,464),(252,458),(247,446),(243.5,437)],0)>.5)&(lum<70)&(z[...,3]>100)).astype(np.uint8)
    if ast.sum():
        mm=cv2.dilate(ast,np.ones((3,3),np.uint8));rgb=cv2.inpaint(rgb,mm,4,cv2.INPAINT_TELEA)
    z[...,:3]=rgb
    borde=[(233.5,442),(240.5,442),(243.3,449),(245.6,456),(247.2,463),(249,468),(252,471.6),(256.5,475.2),(249,476.5),(240,473),(233.5,470)]
    fuera=((poli([(238,441),(256,441),(258,476),(238,476)],0)>.5)&(poli(borde,0)<.5)&(z[...,:3].astype(np.float32)@np.array((.3,.59,.11),np.float32)<58)&(z[...,3]>100)).astype(np.uint8)
    if fuera.sum():
        mm=cv2.dilate(fuera,np.ones((3,3),np.uint8));r2=np.clip(z[...,:3],0,255).astype(np.uint8)
        hueco=cv2.bitwise_or(mm,(cv2.dilate(mm,np.ones((7,7),np.uint8))&(poli(borde,0)>.5).astype(np.uint8)))
        r3=cv2.inpaint(r2,hueco,5,cv2.INPAINT_TELEA);z[...,:3]=np.where((mm&(poli(borde,0)<.5).astype(np.uint8))[...,None]>0,r3,r2)
    lado=poli(borde,.65)[...,None]
    z[...,:3]=z[...,:3]*(1-lado)+np.array((21,20,20),np.float32)*lado
    return np.round(z).clip(0,255).astype(np.uint8)
def carga_(j):return np.load(f'v/b1_158n_{j:03d}.npy')
if sys.argv[1]=='foto':
    J=[int(v) for v in sys.argv[2:]];G=[]
    for j in J:
        q=Image.new('RGBA',(W,H),(150,200,150,255));q.alpha_composite(Image.fromarray(arregla(carga_(j))));G.append(q.convert('RGB'))
    S=Image.new('RGB',(564*len(G),752),(255,0,255))
    for i,g in enumerate(G):S.paste(g,(564*i,0))
    S.save('v/c1_158_foto.jpg',quality=93)
    np.save('/tmp/c1_158_f.npy',np.stack([arregla(carga_(j)) for j in J]))
else:
    from multiprocessing import Pool
    with Pool(4) as p:G=p.map(arregla,[carga_(j) for j in range(108)])
    guardar(np.stack(G),[42,42,41]*36,'rK/jm-press-en-banca-en-smith-mujer.webp',90);print('listo')
