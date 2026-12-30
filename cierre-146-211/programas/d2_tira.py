import sys,numpy as np;from PIL import Image,ImageDraw
# tira salida cols slug paso
s=sys.argv[3];C=int(sys.argv[2]);paso=int(sys.argv[4]);im=Image.open(s if '/' in s else f'g/{s}.webp');S=[]
for i in range(0,im.n_frames,paso):
    im.seek(i);x=im.convert('RGBA');k=250/x.width;x=x.resize((250,int(x.height*k)));q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x)
    a=np.asarray(x)[...,3];rows=np.where((a>80).sum(1)>6)[0]
    ImageDraw.Draw(q).text((3,3),f'{i} top{int(rows[0]/k*560/im.width) if len(rows) else 0}',fill=(0,0,0));S.append(q.convert('RGB'))
h=S[0].height;R=-(-len(S)//C);G=Image.new('RGB',(250*C,h*R))
for i,q in enumerate(S):G.paste(q,(i%C*250,i//C*h))
G.save(sys.argv[1],quality=85)
