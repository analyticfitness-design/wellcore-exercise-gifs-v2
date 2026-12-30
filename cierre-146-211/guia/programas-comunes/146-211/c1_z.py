# c1_z.py salida k x0:y0:x1:y1 ruta:cuadro ... : ampliación sin mezclas, fondo verde claro
import sys;from PIL import Image,ImageDraw
k=float(sys.argv[2]);x0,y0,x1,y1=map(int,sys.argv[3].split(':'));S=[]
for a in sys.argv[4:]:
    r,f=a.rsplit(':',1);bg=(150,200,150)
    if '@' in f:f,c=f.split('@');bg=(24,24,26) if c=='d' else (235,235,235) if c=='w' else bg
    im=Image.open(r);im.seek(int(f));x=im.convert('RGBA').crop((x0,y0,x1,y1)).resize((int((x1-x0)*k),int((y1-y0)*k)),Image.BICUBIC);q=Image.new('RGBA',x.size,bg+(255,));q.alpha_composite(x);q=q.convert('RGB');d=ImageDraw.Draw(q)
    for v in range(-(-x0//20)*20,x1,20):d.line([((v-x0)*k,0),((v-x0)*k,7)],fill=(0,0,200));d.text(((v-x0)*k+1,6),str(v),fill=(0,0,200))
    for v in range(-(-y0//20)*20,y1,20):d.line([(0,(v-y0)*k),(7,(v-y0)*k)],fill=(0,0,200));d.text((9,(v-y0)*k-5),str(v),fill=(0,0,200))
    d.text((q.width-60,q.height-12),'c'+f,fill=(200,0,0));S.append(q)
n=len(S);C=min(n,max(1,1900//S[0].width));R=-(-n//C);G=Image.new('RGB',(S[0].width*C+4*C,S[0].height*R+4*R),(255,0,255))
for i,q in enumerate(S):G.paste(q,(i%C*(q.width+4),i//C*(q.height+4)))
G.save(sys.argv[1],quality=92)
