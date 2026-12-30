from comun import *
def fila(e,box,esc,W=560,H=752,out=None):
    x0,y0,x1,y1=box; ims=[]
    for i in range(1,6):
        p=np.load(f'prep/{e}-{i}.npy') if W==560 else pose(e,i,W,H)[0]
        c=Image.fromarray(sobre(des(p))[y0:y1,x0:x1]); ims.append(c.resize((int(c.width*esc),int(c.height*esc)),Image.LANCZOS))
    S=Image.new('RGB',(sum(i.width for i in ims)+16,ims[0].height),(200,0,200)); x=0
    for im in ims: S.paste(im,(x,0)); x+=im.width+4
    S.save(out)
fila('101-mujer',(150,330,380,520),2,out='prep/z101.png')
fila('143-mujer',(0,150,250,500),1.6,out='prep/z143.png')
