import sys,numpy as np
from PIL import Image
q=sys.argv[1];d=float(sys.argv[2]);px,py=int(sys.argv[3]),int(sys.argv[4]);sys.argv=['x',q,'foto','0']
src=open('c4_nino.py').read().split("def cuadro(d):")[0]
exec(src)
body=open('c4_nino.py').read().split("def cuadro(d):")[1].split("def fin(o):")[0]
body=body.replace("    out=bl\n","    for nm,im in (('tor',tor),('bajo',bajo),('cab',cab),('pierna',PIERNA),('brazo',brazo)):\n        print(nm,im[py-3:py+4,px-3:px+4,3].max(),(im[py,px,:3]).round())\n    out=bl\n")
exec("def cuadro(d):"+body)
cuadro(d)
