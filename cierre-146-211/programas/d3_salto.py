import sys,numpy as np;from PIL import Image
im=Image.open(sys.argv[1]);p=None;d=[];F=[]
for i in range(im.n_frames):
    im.seek(i);a=np.asarray(im.convert('RGBA').resize((280,376))).astype(int);a=a[...,:3]*a[...,3:]//255;F.append(a)
for i in range(len(F)):d.append(abs(F[i]-F[i-1]).mean())
d=np.array(d);print('mediana',np.median(d).round(3),'max',d.max().round(2),'en',int(d.argmax()))
print(' '.join(f'{v:.1f}' for v in d))
j=np.abs(np.diff(d));print('saltos de velocidad',sorted([(float(round(v,2)),i) for i,v in enumerate(j)],reverse=True)[:6])
