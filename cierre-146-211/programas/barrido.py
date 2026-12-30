import geo,numpy as np,itertools
o=[]
for ax,ay,t0,at,fx in itertools.product((-.6,-.7,-.8,-.9),(2.0,2.1,2.2),(42,46,50),(16,24,30),(100,110)):
    geo.A=np.array([ax,ay]);geo.T0=np.radians(t0);geo.ATRAS=np.radians(at);geo.FLEXF=np.radians(fx)
    geo.S0,geo.E0,geo.H0,geo.A0=geo.inicio();geo.L=np.linalg.norm(geo.H0-geo.A)
    try: t,g,S,E,H=geo.pose(1.)
    except Exception: continue
    d=lambda a,b:np.degrees(np.arctan2(*(b-a)[::-1]))%360
    rel=H-S; dn=-(rel@np.array([np.sin(t),np.cos(t)])); fr=-(rel@np.array([np.cos(t),-np.sin(t)])); ti=np.degrees(t)
    ancho=1.65*np.sin(geo.T0)+.1-ax
    o.append((ti,ancho,ax,ay,t0,at,fx,d(E,H)-d(H,geo.A),fr,dn))
for r in sorted([r for r in o if r[0]>12 and r[-1]>.2],key=lambda r:r[1])[:22]: print(' '.join(f'{v:.2f}' for v in r))
