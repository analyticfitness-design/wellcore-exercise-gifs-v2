import sys;from PIL import Image
out=sys.argv[1];box=sys.argv[2]
L=[Image.open(p).convert('RGBA') for p in sys.argv[3:]]
if box!='-':L=[x.crop(tuple(map(int,box.split(',')))) for x in L]
G=Image.new('RGBA',(sum(x.width for x in L),L[0].height),(150,200,150,255));X=0
for x in L:G.alpha_composite(x,(X,0));X+=x.width
G.convert('RGB').save(out,quality=92)
