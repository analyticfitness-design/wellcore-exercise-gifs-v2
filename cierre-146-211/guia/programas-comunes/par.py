import sys;from PIL import Image
o=[]
for a in sys.argv[2:]:
    s,f,x0,y0,x1,y1,b=a.split(':');im=Image.open(f'r/{s}.webp');im.seek(int(f));x=im.convert('RGBA');k=x.width/560;q=Image.new('RGBA',x.size,(int(b),)*3+(255,));q.alpha_composite(x);c=q.crop([int(int(v)*k) for v in(x0,y0,x1,y1)]);o.append(c.resize((int(c.width*900/c.height),900),1))
S=Image.new('RGB',(sum(i.width+6 for i in o),900));x=0
for i in o:S.paste(i,(x,0));x+=i.width+6
S.thumbnail((2000,2000));S.save(sys.argv[1])
