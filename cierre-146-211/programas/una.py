# una.py salida cols slug:cuadro ... : cuadros grandes con rejilla cada 40 en coordenadas de 560, mitad magenta
import sys;from PIL import Image,ImageDraw
C=int(sys.argv[2]);S=[]
for a in sys.argv[3:]:
    s,f=a.rsplit(':',1);im=Image.open(s if '/' in s else f'g/{s}.webp');im.seek(int(f)%im.n_frames);x=im.convert('RGBA');k=700/x.width;x=x.resize((700,int(x.height*k)),Image.LANCZOS);q=Image.new('RGBA',x.size,(120,190,120,255));q.alpha_composite(x);bb=x.getchannel('A').getbbox();d=ImageDraw.Draw(q)
    for v in range(0,560,40):X=v*1.25;d.line([(X,0),(X,q.height)],fill=(90,150,90));d.text((X+1,max(0,bb[1]-22)),str(v),fill=(0,0,160))
    for v in range(0,int(q.height/1.25),40):Y=v*1.25;d.line([(0,Y),(700,Y)],fill=(90,150,90));d.text((0,Y),str(v),fill=(0,0,160))
    q.alpha_composite(x);q=q.convert('RGB').crop((0,max(0,bb[1]-25),700,min(q.height,bb[3]+15)));ImageDraw.Draw(q).text((250,2),a,fill=(200,0,0));S.append(q)
h=max(q.height for q in S);R=-(-len(S)//C);G=Image.new('RGB',(700*C,h*R))
for i,q in enumerate(S):G.paste(q,(i%C*700,i//C*h))
G.save(sys.argv[1],quality=90)
