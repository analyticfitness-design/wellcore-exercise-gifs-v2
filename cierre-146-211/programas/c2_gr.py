import sys;from PIL import Image,ImageDraw
# c2_gr.py salida ruta cuadros x0 y0 w h escala cols
sal,r,fr=sys.argv[1:4];x0,y0,w,h,k,C=[int(v) for v in sys.argv[4:10]];S=[]
for f in fr.split(','):
    im=Image.open(r);im.seek(int(f));x=im.convert('RGBA').crop((x0,y0,x0+w,y0+h)).resize((w*k,h*k),3);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);d=ImageDraw.Draw(q,'RGBA')
    for v in range((x0//10+1)*10,x0+w,10):
        d.line([((v-x0)*k,0),((v-x0)*k,h*k)],fill=(0,0,255,40))
        if v%20==0:d.text(((v-x0)*k-8,2),str(v),fill=(0,0,0))
    for v in range((y0//10+1)*10,y0+h,10):
        d.line([(0,(v-y0)*k),(w*k,(v-y0)*k)],fill=(0,0,255,40))
        if v%20==0:d.text((2,(v-y0)*k-5),str(v),fill=(0,0,0))
    d.text((w*k//2,h*k-14),f,fill=(255,0,0));S.append(q.convert('RGB'))
W,H=S[0].size;G=Image.new('RGB',(C*(W+4),((len(S)+C-1)//C)*(H+4)),(255,0,255))
for n,x in enumerate(S):G.paste(x,(n%C*(W+4),n//C*(H+4)))
G.save(sal,quality=93);print(G.size)
