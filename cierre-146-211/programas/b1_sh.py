import sys;from PIL import Image,ImageDraw
# salida archivo cuadros cols
out,r,fr,C=sys.argv[1],sys.argv[2],eval(sys.argv[3]),int(sys.argv[4])
im=Image.open(r);S=[]
for f in fr:
    im.seek(f%im.n_frames);x=im.convert('RGBA');q=Image.new('RGBA',x.size,(120,190,120,255));q.alpha_composite(x);ImageDraw.Draw(q).text((4,4),str(f),fill=(0,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(560*C,752*-(-len(S)//C)))
for i,q in enumerate(S):G.paste(q,(i%C*560,i//C*752))
G.save(out,quality=92)
