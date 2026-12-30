from comun import *
from reja import reja
for i in (1,3,5): reja('101-mujer',i,(240,330,400,450),5,f'prep/cab{i}.png')
S=Image.new('RGB',(2416,600),(200,0,200))
for k,i in enumerate((1,3,5)): S.paste(Image.open(f'prep/cab{i}.png'),(k*808,0))
S.save('prep/cab.png')
