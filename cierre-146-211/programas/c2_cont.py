import sys;from PIL import Image,ImageDraw
r=sys.argv[1];sal=sys.argv[2];ids=[int(v) for v in sys.argv[3].split(',')];C=int(sys.argv[4]);caja=[int(v) for v in sys.argv[5].split(',')];k=float(sys.argv[6])
im=Image.open(r);S=[]
for i in ids:
    im.seek(i);x=im.convert('RGBA').crop(caja);x=x.resize((int(x.width*k),int(x.height*k)),3);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);ImageDraw.Draw(q).text((3,3),f'{i} {im.info.get("duration")}',fill=(0,0,0));S.append(q.convert('RGB'))
w,h=S[0].size;G=Image.new('RGB',(C*(w+3),((len(S)+C-1)//C)*(h+3)),(255,0,255))
for n,x in enumerate(S):G.paste(x,(n%C*(w+3),n//C*(h+3)))
G.save(sal,quality=90);print(G.size,len(ids))
