import sys;from PIL import Image,ImageDraw
# c2_sz.py salida patron i:x0:y0 ...  (80x100 ampliado x6, sobre verde con rejilla)
sal,pat=sys.argv[1:3];S=[]
for a in sys.argv[3:]:
    i,x0,y0=map(int,a.split(':'))
    if '{' in pat:im=Image.open(pat.format(i))
    else:im=Image.open(pat);im.seek(i)
    x=im.convert('RGBA').crop((x0,y0,x0+80,y0+100)).resize((480,600),3);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);d=ImageDraw.Draw(q,'RGBA')
    for v in range((x0//10+1)*10,x0+80,10):
        d.line([((v-x0)*6,0),((v-x0)*6,600)],fill=(0,0,255,60));d.text(((v-x0)*6-8,2),str(v),fill=(0,0,0))
    for v in range((y0//10+1)*10,y0+100,10):
        d.line([(0,(v-y0)*6),(480,(v-y0)*6)],fill=(0,0,255,60));d.text((2,(v-y0)*6-5),str(v),fill=(0,0,0))
    d.text((240,585),str(i),fill=(255,0,0));S.append(q.convert('RGB'))
C=min(len(S),5);G=Image.new('RGB',(C*484,((len(S)+C-1)//C)*604),(255,0,255))
for n,x in enumerate(S):G.paste(x,(n%C*484,n//C*604))
G.save(sal,quality=92)
