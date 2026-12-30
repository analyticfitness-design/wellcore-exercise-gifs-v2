import sys,time;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from reparar import *
W0='./'  # carpeta con g/<slug>.webp (bajados del catálogo); deja el resultado en r/
def tira(b,F,G,n=8):
    I=[int(k*(len(F)-1)/n) for k in range(n)];S=np.full((2*376,n*280,3),(228,228,230),np.uint8)
    for r,X in enumerate((F,G)):
        for c,i in enumerate(I):
            f=cv2.resize(X[i].astype(np.float32),(280,376),interpolation=cv2.INTER_AREA);a=f[...,3:]/255
            S[r*376:r*376+376,c*280:c*280+280]=f[...,:3]*a+228*(1-a)
    Image.fromarray(S).save(W0+f'r/{b}.jpg',quality=88)
sube=lambda n,b=.45:(lambda i:b+(1-b)*(.5-.5*np.cos(2*np.pi*i/n)))
R1=[(320,180),(330,185),(333,205),(328,218),(321,210)];d=lambda P,x,y:[(a+x,b+y) for a,b in P]
B5=[(203,148),(219,158),(224,180),(220,204),(205,205),(197,185),(196,162)]
T0=[(286,126),(296,104),(312,104),(324,126),(334,142),(322,157),(303,154),(292,140)]
EL=[(212,152),(232,156),(240,172),(232,190),(214,200),(199,192),(196,172)];ER=[(322,148),(338,152),(349,168),(350,186),(338,182),(328,166)]
Q={
'curl-biceps-en-polea-mujer':dict(rojo=[(28,48,50,64),(48,54,62,68)],pr={0:[[(203,152),(222,160),(229,185),(228,208),(218,214),(206,200),(200,175)],R1],5:[B5,R1],12:[[(197,158),(212,165),(224,178),(222,196),(208,212),(196,205),(190,182)],[(322,168),(330,172),(332,190),(326,204),(321,195)]],25:[d(B5,-2,4),d(R1,-3,2)]},niv=sube(32)),
'elevacion-lateral-con-mancuerna':dict(rojo=[(0,58,100,92)]),
'elevaciones-frontales-agarre-supino-mujer':dict(rojo=[(0,45,100,80)],pr={8:[EL,ER],14:[[(200,158),(222,152),(242,160),(246,175),(232,186),(210,192),(194,184),(192,168)]],25:[EL,ER]},niv=sube(32)),
'press-militar-con-barra-de-pie-mujer':dict(rojo=[(0,60,100,92)],pr={5:[[(218,196),(236,188),(252,192),(256,206),(244,220),(226,222),(216,210)],[(328,192),(346,192),(364,200),(368,214),(352,224),(336,214)]],14:[[(232,196),(246,198),(262,208),(270,222),(262,236),(248,236),(236,218)],[(328,224),(344,206),(358,196),(368,202),(366,222),(356,240),(344,236)]],26:[[(216,230),(234,222),(250,224),(255,238),(242,250),(224,252)],[(332,222),(350,220),(368,228),(372,242),(354,248),(340,240)]]},niv=sube(32,.6)),
'encogimiento-con-mancuernas':dict(rojo=[(0,58,100,92)],pr={0:[T0],8:[d(T0,0,1)],24:[[(284,118),(296,102),(312,102),(330,118),(334,124),(328,145),(319,158),(306,148),(293,132)]],42:[d(T0,-3,0)]},niv=sube(49)),
'remo-con-mancuernas':dict(rojo=[[(38,50),(56,38),(80,42),(80,92),(30,92)]]),
'press-de-pecho-inclinado-en-maquina-mujer':dict(fijo=[[(0,40),(55,40),(68,22),(100,22),(100,100),(0,100)]],rojo=[(5,30,62,62)],ida=(0,15)),
'extension-de-piernas-en-maquina':dict(fijo=[[(0,0),(51,0),(51,30),(46,52),(40,60),(40,100),(0,100)]]),

'press-de-hombro-en-maquina-sentado':dict(fijo=[[(0,0),(42,0),(42,45),(28,60),(20,80),(0,80)]]),
'prensa-de-piernas-a-una-pierna':dict(fijo=[(26,0,53,42)],p=dict(sop=.05,amin=40)),
'remo-invertido-bajo-la-mesa':dict(fijo=[(0,18,100,25),(0,20,28,72),(74,20,100,72)]),
'pullover-en-polea-con-cuerda':dict(fijo=[(22,47,82,90)]),
'jalon-al-pecho-en-maquina-supino':dict(fijo=[(0,5,56,100)]),
'balanceo-de-pierna-lateral-mujer':dict(fijo=[(80,0,100,100)]),
'remo-en-maquina-agarre-supino':dict(fijo=[(0,45,45,78)]),
'remo-sentado-en-maquina':dict(fijo=[(0,40,42,78)]),
}
def go(b):
    q=Q[b];F,D=leer(W0+f'g/{b}.webp');G=F
    if 'ida' in q:a,z=q['ida'];I=list(range(a,z+1))+list(range(z-1,a,-1));F0=F;F=F[I];D=[D[i] for i in I];G=F
    if 'rojo' in q:G=sin_rojo(G,q['rojo'],desde=q.get('desde'))
    if 'pr' in q:G=prender(G,q['pr'],q.get('niv',lambda i:1.))
    u=None
    if 'gem' in q:G,u=gemelo(G,q['gem'],q.get('gq',()))
    if 'fijo' in q:G=detras(G,placa(F0 if 'ida' in q else F,q['fijo'],q.get('quita',()),**q.get('p',{})))
    tira(b,F,G);np.savez(W0+f'r/{b}.npz',G=G,D=D) if 0 else guardar(G,D,W0+f'r/{b}.webp');return b,F.shape,u
if __name__=='__main__':
    import os;from concurrent.futures import ProcessPoolExecutor
    cv2.setNumThreads(1);L=sys.argv[1:] or list(Q)
    with ProcessPoolExecutor(4) as p:
        for r in p.map(go,L):print(r)
