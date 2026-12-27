"""Cranium, mandible and teeth. Local units are centimetres: x to the creature's left, y to the back, z up, origin between the ear holes."""
from field import *
SC=.0115
def dental(t,w=3.05,y0=-9.55,d=4.6):
    """dental arch, t -1..1 -> point (x,y) and outward normal"""
    a=t*1.42; f=lambda a:np.array([w*np.sin(a)*(1+.06*np.cos(2*a)),y0+d*(1-np.cos(a))]); p=f(a); q=f(a+.01)-f(a-.01); n=nrm([q[1],-q[0]]); return p,n
# widths of incisor, incisor, canine, premolars, molars and crown height / thickness
TOP=[(.86,1.06,.62),(.66,.95,.58),(.78,1.18,.80),(.68,.85,.92),(.68,.80,.94),(1.02,.76,1.12),(.98,.72,1.10)]
BOT=[(.56,.95,.58),(.60,.95,.60),(.70,1.12,.76),(.70,.86,.80),(.72,.80,.86),(1.10,.74,1.04),(1.04,.70,1.02)]
def arch(tab,w,y0,d):
    """-> [(index,side,x,y,normal,width,height,thick)] walking the arch from the middle"""
    ts=np.linspace(0,1.12,600); P=np.array([dental(t,w,y0,d)[0] for t in ts]); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; o=[]; s=.02
    for i,(a,h,k) in enumerate(tab):
        h*=1.12; t=np.interp(s+a/2,L,ts); s+=a+.035
        for m in(1,-1): p,n=dental(m*t,w,y0,d); o.append((i,m,p[0],p[1],n,a,h,k))
    return o
def teeth(S,tab,w,y0,d,zg,up,missing=(),chipped=()):
    """up=-1 upper row hanging down from the gum line zg, +1 lower row"""
    for i,m,x,y,n,a,h,k in arch(tab,w,y0,d):
        if (i,m) in missing: continue
        R=np.array([[-n[1],n[0],0],[n[0],n[1],0],[0,0,1]]).T; hh=h*(.55 if (i,m) in chipped else 1.); j=((i*7+(m>0)*3)%5-2)*.022; R=R@rot(rx=up*(5 if i<3 else 0)+j*70,ry=j*120)
        c=np.array([x,y,zg]); q=lambda u,v,z:c+R@np.array([u,v,z*up])
        S.group(.02)
        if i<2: S.box(q(0,0,hh*.52),(a*.49,k*.30,hh*.52),.12,R); S.rc(q(0,.04,.02),q(0,.02,-.5),a*.36,a*.22,.30); S.box(q(0,k*.42,hh*.86),(a*.6,k*.26,hh*.5),.22,R@rot(rx=up*24),SUB)
        elif i==2: S.rc(q(0,0,0),q(0,.0,hh*.80),a*.46,a*.20,.1); S.ell(q(0,0,hh*.32),(a*.49,k*.44,hh*.46),.15,R); S.rc(q(0,.04,0),q(0,.05,-.8),a*.38,a*.22,.25)
        else:
            S.box(q(0,0,hh*.45),(a*.485,k*.47,hh*.47),.18,R); S.rc(q(0,0,.0),q(0,0,-.4),a*.40,a*.3,.3); c4=[(-.24,-.26),(.24,-.26),(-.24,.26),(.24,.26)] if i>4 else [(0,-.28),(0,.28)]
            for u,v in c4: S.ell(q(a*u,k*v,hh*.90),(a*.24,k*.21,.13),.12,R)
def cranium(S):
    M=(1,-1); E,s=S.ell,S.group
    # vault
    s(.8); E((0,.6,4.45),(6.65,8.6,6.0),.1); E((0,.9,6.0),(4.9,7.1,4.95),1.4); E((0,-3.6,4.55),(5.15,5.9,5.25),2.2); E((0,4.3,3.0),(5.5,4.7,4.9),2.); E((0,0,-.2),(5.6,5.6,2.6),2.)
    for m in M: E((m*3.45,2.2,5.0),(3.15,4.0,3.5),2.); E((m*2.1,-6.9,5.3),(2.3,2.3,2.3),1.6); E((m*5.2,.4,.3),(1.7,2.6,2.2),1.2)
    # temples sink behind the orbits, underside flattens
    s(1.3,SUB)
    for m in M: E((m*7.5,-5.3,1.7),(2.65,3.0,3.5),.5,rot(rz=m*14))
    s(.9,SUB); S.box((0,1.,-5.7),(9,11,2.9),.1,rot(rx=-7))
    # brow, nasal root and orbital rims
    s(.75)
    for m in M:
        S.poly(curve([(m*.5,-9.2,2.95),(m*1.7,-9.45,3.45),(m*3.4,-9.2,4.0),(m*4.75,-8.2,3.65),(m*5.2,-7.3,2.6)],12),[.60,.70,.55,.50,.50],.8)
        S.poly(curve([(m*5.2,-7.3,2.7),(m*5.25,-6.95,1.6),(m*5.05,-7.1,.5),(m*4.75,-7.6,-.4)],8),[.52,.50,.56,.70],.5); S.web(curve([(m*5.0,-6.9,2.9),(m*5.0,-6.6,1.6),(m*4.8,-6.8,.2)],7),curve([(m*4.2,-3.2,3.2),(m*3.9,-3.4,1.6),(m*3.6,-3.8,.0)],7),.42,.6)
        S.poly(curve([(m*5.1,-7.3,3.0),(m*5.45,-5.2,4.8),(m*5.72,-2.3,6.4),(m*5.95,1.2,6.7),(m*6.1,3.8,5.0)],40),[.34,.20,.13,.09,.05],1.4)      # temporal line
    s(.5); S.rc((0,-9.0,3.4),(0,-9.2,2.3),.85,.62,.5)
    # maxilla
    s(.7); E((0,-6.6,-1.5),(3.7,3.0,2.9),.6); S.poly([(*dental(t,2.75,-9.1,4.2)[0],-3.05) for t in np.linspace(-1.05,1.05,17)],[.70,.82,.86,.82,.70],.6); S.poly([(*dental(t,2.55,-8.6,3.8)[0],-2.2) for t in np.linspace(-1.,1.,15)],[.8,.9,.9,.9,.8],.8)
    for m in M: S.poly(curve([(m*.72,-9.25,2.2),(m*1.25,-9.2,.9),(m*1.65,-8.9,-.6),(m*1.7,-8.85,-1.9)],9),[.42,.48,.56,.7],.5); E((m*3.0,-7.7,-1.0),(1.5,1.4,1.3),.8)
    # cheekbones and arch
    s(.55)
    for m in M:
        S.poly(curve([(m*2.6,-8.75,-.55),(m*3.7,-8.6,-.75),(m*4.8,-7.75,-.75),(m*5.6,-6.55,-.65)],10),[.55,.66,.80,.66],.5); E((m*4.65,-7.65,-1.1),(1.05,.85,.95),.6,rot(rz=m*36))
        S.poly(curve([(m*5.5,-6.7,-.6),(m*6.35,-5.0,-.45),(m*6.75,-3.1,-.15),(m*6.6,-1.5,.15),(m*6.15,-.2,.45)],14),[.66,.52,.44,.46,.55],.3,n=(m,0,.12),f=1.65)
    # nasal bones
    s(.25)
    for m in M: S.poly(curve([(m*.28,-9.1,2.7),(m*.34,-9.40,1.9),(m*.44,-9.78,1.2),(m*.56,-10.0,.75)],8),[.46,.42,.36,.26],.42)
    # base: mastoids, condyles, pterygoids, zygomatic root, occipital bump
    s(.7)
    for m in M: S.rc((m*5.45,1.3,-.4),(m*5.0,.9,-2.5),1.15,.55,.6); S.rc((m*1.5,.6,-2.7),(m*1.3,1.8,-2.8),.55,.5,.4); S.poly([(m*1.9,-4.7,-1.6),(m*1.7,-4.2,-3.2)],[.5,.3],.4,n=(1,0,0),f=1.7)
    S.rc((0,8.3,1.7),(0,8.45,1.3),.34,.3,1.6); S.poly([(m*3.8,7.1,1.3) if 0 else (3.8*q,8.7-abs(q)*1.9,1.35) for q in np.linspace(-1,1,9)],[.2,.34,.2],.8)
    # openings
    s(.30,SUB)
    for m in M:
        R=rot(rz=m*20,ry=m*-13); c=V(m*3.05,-9.1,1.60); E(c,(2.12,2.3,1.78),.1,R); S.box(c+V(m*-.05,-.3,-.03),(1.72,2.2,1.42),1.3,R); S.rc(c+V(m*-.25,1.3,.05),(m*1.45,-4.7,1.35),1.45,.40,1.2)      # orbit narrowing to the optic canal
        E((m*6.45,.15,-.05),(.9,.36,.42),.1); E((m*2.95,-9.25,-1.05),(.20,.6,.17),.1); E((m*2.9,-10.35,3.62),(.16,.5,.14),.1)
        E((m*3.75,-8.95,-2.35),(1.05,.55,.85),.7)                                                                                    # canine fossa under the cheek
    S.group(.16,SUB)
    for m in M: S.poly([(m*.16,-11.2,.52),(m*.14,-6.6,.4)],.34,.3); S.poly([(m*.42,-11.2,-.55),(m*.42,-6.6,-.6)],.55,.45); S.poly([(m*.60,-11.2,-1.45),(m*.55,-6.6,-1.35)],.62,.45)
    S.poly([(0,-11.2,.72),(0,-9.5,.7)],.2,.3)
    s(.08); S.poly([(.03,-8.7,1.2),(.10,-8.75,-.2),(.02,-9.1,-1.9)],[.10,.08,.16],.1,n=(1,0,0),f=1.); S.web([(.02,-8.6,1.0),(.08,-8.5,.2),(.1,-8.7,-.6),(.05,-8.8,-1.4),(.02,-8.9,-2.)],[(0,-6.4,1.0),(.1,-6.4,.2),(.1,-6.4,-.6),(.05,-6.4,-1.4),(0,-6.4,-2.)],.07,.6)
    for m in M: S.poly(curve([(m*1.25,-8.2,-.55),(m*.85,-7.9,-.75),(m*.75,-7.4,-1.0)],5),.13,.1); S.poly(curve([(m*1.3,-8.0,-1.35),(m*.8,-7.7,-1.5)],4),.14,.1)      # conchae
    s(.3); S.rc((0,-9.7,-2.15),(0,-10.25,-2.1),.32,.12,.2)
    # palate vault, foramen magnum
    s(.4,SUB); E((0,-6.3,-4.3),(2.15,2.9,1.55),.2); E((0,2.9,-2.7),(1.5,1.8,1.2),.3)
    # hollow braincase and the wound that opens it
    s(.05,SUB); E((0,.6,4.4),(5.9,7.9,5.1),.1); E((0,-3.6,4.5),(4.6,5.25,4.6),1.6)
    return S
def wound(S):
    """broken plate above the creature's left eye: jagged outline from overlapping wedges"""
    c=V(3.35,-6.0,7.9); n=nrm(c-V(0,-1.,3.6)); u=nrm(np.cross(n,[0,.2,1.])); v=np.cross(n,u); S.group(.04,SUB)
    for a,q,w,h in((10,.0,1.15,.95),(55,.75,.85,.50),(118,.85,.70,.42),(172,1.0,.95,.34),(228,.7,.80,.52),(287,1.05,1.05,.30),(335,.85,.75,.55),(262,.5,.6,.6)):
        A=np.radians(a); d=u*np.cos(A)+v*np.sin(A); e=np.cross(n,d); S.box(c+d*q,(w,h,2.6),.05,np.stack([d,e,n],1)@rot(rz=45+(a*1.7%30-15)))
    return S
def alveoli(S,tab,w,y0,d,zg,up):
    """juga: the bulges of the tooth roots in the jaw bone"""
    S.group(.25)
    for i,m,x,y,n,a,h,k in arch(tab,w,y0,d):
        L=[1.5,1.4,2.1,1.4,1.3,1.1,1.][i]; c=np.array([x-n[0]*.18,y-n[1]*.18,zg]); S.rc(c+V(0,0,-up*.05),c+V(-n[0]*.35,-n[1]*.35,-up*L),a*.42,a*.22,.2)
TOPARGS=(TOP,2.95,-9.75,4.6,-3.80,-1); BOTARGS=(BOT,2.72,-9.35,4.5,-6.00,1)
def skull_field(o=(0,0,0)):
    S=Sculpt(.0001).at(o,None,SC); cranium(S); alveoli(S,*TOPARGS); wound(S); return S
def upper_teeth(o=(0,0,0)): S=Sculpt(.0001).at(o,None,SC); teeth(S,*TOPARGS,missing=((1,-1),(4,1),(6,1)),chipped=((0,1),(3,-1))); return S
def lower_teeth(o=(0,0,0)): S=Sculpt(.0001).at(o,None,SC); teeth(S,*BOTARGS,missing=((3,1),(5,-1)),chipped=((1,1),)); return S
def mandible(o=(0,0,0)):
    S=Sculpt(.4*SC).at(o,None,SC); M=(1,-1)
    for m in M:
        body=curve([(m*.35,-9.15,-7.75),(m*1.9,-8.75,-7.72),(m*3.3,-6.9,-7.45),(m*4.25,-4.9,-7.05),(m*4.85,-2.9,-6.25)],14); S.poly(body,[1.0,.95,.90,.92,.86],.4,n=(m*.75,-.55,0),f=1.5)
        S.poly([p+V(-p[0]*.05,.2,.85) for p in curve([(m*.3,-9.0,-7.5),(m*1.75,-8.5,-7.5),(m*2.65,-7.0,-7.3),(m*3.1,-5.4,-7.0),(m*3.7,-3.9,-6.5)],12)],[.62,.64,.68,.70,.6],.5)
        B=curve([(m*4.95,-1.9,-6.0),(m*5.05,-1.5,-4.6),(m*5.3,-1.15,-3.0),(m*5.5,-.9,-1.7)],15); F=curve([(m*4.5,-4.6,-5.8),(m*4.6,-4.5,-4.5),(m*4.95,-4.15,-3.0),(m*5.1,-3.5,-2.4)],15); S.web(B,F,[.40,.27,.40],.7,-.12,(m,0,0))
        S.poly(B,[.56,.42,.38,.42],.5); S.poly(F,[.46,.36,.30,.28],.5); S.poly(curve([(m*4.95,-4.05,-3.2),(m*5.15,-3.95,-1.8),(m*5.2,-3.55,-.9)],7),[.42,.34,.20],.5,n=(1,0,0),f=1.7)
        S.rc((m*5.5,-.95,-1.8),(m*5.6,-.8,-.75),.36,.38,.4); S.ell((m*5.6,-.75,-.45),(.95,.45,.42),.3,rot(rz=m*-14)); S.ell((m*4.95,-2.2,-6.1),(.45,1.0,.75),.6)
    S.ell((0,-9.45,-8.15),(1.35,.72,.75),.6)
    for m in M: S.ell((m*.95,-9.45,-8.45),(.65,.5,.42),.5)
    alveoli(S,*BOTARGS); S.group(.2,SUB)
    for m in M: S.ell((m*3.05,-7.9,-7.35),(.24,.5,.2),.1); S.rc((m*3.0,-4.4,-8.7),(m*2.2,-7.2,-8.8),.35,.4,.4)
    return S
