import numpy as np,cv2,json
from PIL import Image,ImageDraw
im=Image.open('m/elevacion-lateral-en-polea.webp')
F=[]
for i in range(im.n_frames):
    im.seek(i);im.load();F.append(np.array(im.convert('RGBA')))
def g(a):
    r=a[...,:3].astype(np.float32);al=a[...,3:].astype(np.float32)/255
    return cv2.cvtColor((r*al+np.array([255,0,255],np.float32)*(1-al)).astype(np.uint8),cv2.COLOR_RGB2GRAY)
G=[g(a) for a in F]
def sigue(ini,p0,orden,h=16,S=34):
    pts={ini:p0};prev=ini;p=np.array(p0,float)
    for i in orden:
        x,y=int(round(p[0])),int(round(p[1]))
        T=G[prev][y-h:y+h,x-h:x+h];R=G[i][y-h-S:y+h+S,x-h-S:x+h+S]
        r=cv2.matchTemplate(R,T,cv2.TM_CCOEFF_NORMED);_,v,_,loc=cv2.minMaxLoc(r)
        p=np.array([x-S+loc[0],y-S+loc[1]],float);pts[i]=p.tolist();prev=i
    return pts
P=sigue(0,[418,431],range(1,25))
Q=sigue(24,P[24],range(25,49))
P.update({k:v for k,v in Q.items()})
json.dump([P[i] for i in range(49)],open('p124.json','w'))
o=Image.new('RGB',(120*13,120*4))
for k,i in enumerate(range(49)):
    a=Image.fromarray(F[i]);bg=Image.new('RGBA',a.size,(255,0,255,255));bg.alpha_composite(a)
    x,y=P[i];d=ImageDraw.Draw(bg);d.line([x-6,y,x+6,y],fill=(0,255,0));d.line([x,y-6,x,y+6],fill=(0,255,0))
    o.paste(bg.crop((int(x)-30,int(y)-30,int(x)+30,int(y)+30)).resize((120,120),Image.NEAREST),((k%13)*120,(k//13)*120))
o.save('o158.jpg')
