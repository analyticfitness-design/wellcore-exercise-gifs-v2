# hoja.py salida ruta cols [cuadros...] : cuadros con rejilla de 560
import sys;from PIL import Image,ImageDraw
im=Image.open(sys.argv[2]);n=im.n_frames;C=int(sys.argv[3]);L=[int(x) for x in sys.argv[4:]] or [round(i*n/8) for i in range(8)]
S=[]
for f in L:
    im.seek(f);x=im.convert('RGBA');k=x.width/560;q=Image.new('RGBA',x.size,(205,205,205,255));q.alpha_composite(x);q=q.resize((490,int(490*x.height/x.width)),1).convert('RGB');d=ImageDraw.Draw(q)
    for v in range(0,560,40):
        X=v*490/560;d.line([(X,0),(X,q.height)],fill=(150,170,230));d.text((X+1,0),str(v),fill=(0,0,200))
    for v in range(0,int(x.height/k),40):
        Y=v*490/560;d.line([(0,Y),(490,Y)],fill=(150,170,230));d.text((0,Y),str(v),fill=(0,0,200))
    d.text((200,12),f'f{f}/{n} {im.info.get("duration")}ms {x.size}',fill=(200,0,0));S.append(q)
h=S[0].height;R=-(-len(S)//C);G=Image.new('RGB',(490*C,h*R))
for i,q in enumerate(S):G.paste(q,(i%C*490,i//C*h))
G.save(sys.argv[1],quality=88)
