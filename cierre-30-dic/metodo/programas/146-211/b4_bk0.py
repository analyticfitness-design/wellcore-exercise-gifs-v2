exec(open('a3_piernas.py').read().split("if __name__")[0])
for q,T,A in (('h',(.88,62,170),dict(d=(42,24),e=(-26,57))),('m',(.84,80,160),dict(d=(56,42),e=(-9,80)))):
    c=PF[q];k=T[0]
    M=lambda L:np.array([(x*T[0]+T[1],y*T[0]+T[2]) for x,y in L])
    K=dict(cad=M([c['cad']])[0],kn=M([c['kn']])[0],M=lambda L:[(x*T[0]+T[1],y*T[0]+T[2]) for x,y in L],c=c,k=k)
    for i in (0,15,30,45,60,75,90,105):
        w=2*np.pi*i/120;x=.5+.5*np.sin(np.pi/2*np.cos(w));y=1-x;v=np.sin(w)
        for nm,z,sg in (('cerca',x,-1),('lejos',y,1)):
            gt,gs=[a+(b-a)*z for a,b in zip(A['e'],A['d'])];gt+=sg*(4*v if sg<0 else -4*v)*0;
            if nm=='cerca': gt,gs=gt+4*v,gs-9*v
            else: gt,gs=gt-4*v,gs+9*v
            d=np.zeros(2);dk=gira([K['kn']],K['cad'],gt,*d)[0]-K['kn']
            a=gira(K['M']([c['bm']]),K['cad'],gt,*d)[0];b=gira(K['M']([c['bp']]),K['kn'],gs,*dk)[0]
            L=np.linalg.norm(b-a);print(q,i,nm,round(gt),round(gs),'rel',round(gs-gt),'L-Lc',round(L/k-c['Lc'],1),'f',round(float(np.clip((L/k-c['Lc'])/14,0,1)),2))
