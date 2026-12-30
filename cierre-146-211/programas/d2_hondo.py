import sys,numpy as np;from PIL import Image,ImageDraw
# para cada animacion muestra el cuadro donde la cabeza esta mas baja
C=int(sys.argv[2]);S=[]
for s in sys.argv[3:]:
    im=Image.open(f'g/{s}.webp');n=im.n_frames;best=(-1,0)
    for i in range(0,n):
        im.seek(i);a=np.asarray(im.convert('RGBA'))[...,3];rows=np.where((a>80).sum(1)>8)[0]
        if len(rows) and rows[0]>best[0]:best=(rows[0],i)
    im.seek(best[1]);x=im.convert('RGBA');k=360/x.width;x=x.resize((360,int(x.height*k)));q=Image.new('RGBA',(360,484),(150,200,150,255));q.alpha_composite(x)
    d=ImageDraw.Draw(q);d.text((3,3),f'{s} f{best[1]}/{n} {im.size}',fill=(0,0,0));S.append(q.convert('RGB'))
R=-(-len(S)//C);G=Image.new('RGB',(360*C,484*R))
for i,q in enumerate(S):G.paste(q,(i%C*360,i//C*484))
G.save(sys.argv[1],quality=85)
