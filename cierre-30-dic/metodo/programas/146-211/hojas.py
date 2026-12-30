# hojas.py salida cols slug... : 6 momentos de cada animación, en fila
import sys;from PIL import Image,ImageDraw
L=sys.argv[3:];C=int(sys.argv[2]);R=[]
for s in L:
    im=Image.open(f'g/{s}.webp') if '/' not in s else Image.open(s);n=im.n_frames;S=Image.new('RGB',(6*160,226),(205,205,205))
    for j in range(6):
        im.seek(round(j*n/6));x=im.convert('RGBA');k=min(160/x.width,212/x.height);x=x.resize((int(x.width*k),int(x.height*k)));S.paste(x,(j*160,14),x)
    ImageDraw.Draw(S).text((3,1),f'{s} {im.size} n{n} {im.info.get("duration")}ms',fill=(180,0,0));R.append(S)
r=-(-len(R)//C);G=Image.new('RGB',(960*C,226*r))
for i,q in enumerate(R):G.paste(q,(i%C*960,i//C*226))
G.save(sys.argv[1],quality=88)
