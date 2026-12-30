import numpy as np,cv2,json
from PIL import Image
exec(open('b5_208.py').read().split("if __name__")[0])
S=[]
for q in 'mh':
    c=CFG[q];fr=carga(c['r'],0);palo_base(c)
    fr2=sin_madera(c,fr,palo_base(c));M=json.load(open(f"v/b5_208_{c['s']}.json"));pu=punos(c,fr2,M)
    for k in range(len(c['puno'])):
        x,y=c['C'][k]
        for im in (pre(fr).astype(np.float32),pu[k]):
            a=des(im)[int(y)-45:int(y)+45,int(x)-45:int(x)+45]
            bg=Image.new('RGBA',(90,90),(120,190,120,255));bg.alpha_composite(Image.fromarray(a));S.append(bg.resize((450,450),0))
G=Image.new('RGB',(450*len(S),450))
for i,s in enumerate(S):G.paste(s,(450*i,0))
G.save('v/c4_fist.jpg',quality=90)
