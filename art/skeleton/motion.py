"""Hand-keyed animation for the hero skeleton. Sparse keys -> IK (art/lib/anim.py) -> fingers, rattle, cloth, floor contact.
Hands are placed relative to the shoulder centre in arm lengths, feet relative to the stance in leg lengths, vectors are (right, forward, up), angles in degrees."""
import numpy as np,sys,os
from layout import *
import anim; from anim import BASE,track,Solver,Rx,Ry,Rz,axang,between,limit
import rig as librig, clips as libclips
FPS=30; NB=len(NAMES); SV=Solver(RIG); GB=librig.BONES; REL=np.array([HEAD[i]-(HEAD[p] if p>=0 else 0) for i,p in enumerate(PARENT)])
SHARED=[(n,librig.IX[n]) for n in NAMES if n in librig.IX and n[:3]!='wpn']
HF={l:hframe(l) for l in 'lr'}; d_,n_,t_=HF['r'][1].T; SR=np.stack([np.cross(-d_,t_),-d_,t_],1)
XB={**BASE,'gr':1.,'cl':.25,'cw':0.,'ry':0.,'rt':(0,0,0),'gz':0.}        # sword grip, left curl, left claw, spin about the vertical, root shift (metres), floor contact on/off
FIST,OPEN,CLAW=np.array([62,74,42.]),np.array([2,8,5.]),np.array([-16,44,34.])
def nz(v): return v/(np.linalg.norm(v)+1e-12)
def fingers(D,P,l,g,cw,ph=0.):
    F=HF[l][1]; h=IX['hand_'+l]
    for k,f in enumerate(FN):
        for i in range(3):
            b=IX[f'{f}{i+1}_{l}']; p=PARENT[b]; P[b]=P[p]+D[p]@REL[b]
            if f=='thumb':
                a=nz(TAIL[b]-HEAD[b]); tg=F@np.array([.45,-.62,-.64]); ax=nz(np.cross(a,tg)); D[b]=D[p]@axang(ax,np.radians([44,34,30][i]*g+[4,14,16][i]*cw))
            else:
                e=np.clip(g*1.0+(k-2.5)*.05*(1-g)+.03*np.sin(ph+k*1.3)*(1-g),-.1,1.05); a=OPEN*(1-e)+FIST*e; a=a*(1-cw)+(CLAW+np.array([0,3*k,2*k]))*cw; sp=(2.5-k)*5*cw if i==0 else 0
                D[b]=D[p]@(axang(F[:,1],np.radians(sp))@F@bend(a[i])@F.T)
def solve(p,t=0.):
    loc,tr,sc,Wd,Pw=SV.solve(p,'sword_shield'); D=np.tile(np.eye(3),(NB,1,1)); P=np.zeros((NB,3))
    for n,j in SHARED: D[IX[n]]=Wd[j]; P[IX[n]]=Pw[j]
    for n in('neck','head','jaw','clav_l','clav_r'): i=IX[n]; q=PARENT[i]; P[i]=P[q]+D[q]@REL[i]
    i=IX['wpn_r']; j=librig.IX['wpn_r']; D[i]=Wd[j]@SR.T; P[i]=Pw[j]; i=IX['wpn_l']; h=IX['hand_l']; D[i]=D[h]; P[i]=P[h]+D[h]@REL[i]
    fingers(D,P,'r',p['gr'][0],0.); fingers(D,P,'l',p['cl'][0],p['cw'][0],t*2.2); R=Rz(np.radians(p['ry'][0])); s=np.array([-p['rt'][0],-p['rt'][1],p['rt'][2]]); return R@D,P@R.T+s
# ---------------------------------------------------------------- secondary motion
def spring(x,k,c,dt,loop):
    """second-order follower of a signal, returns the lag"""
    n=len(x); y=x[0].copy(); v=np.zeros_like(y); o=np.zeros_like(x); sub=6; h=dt/sub
    for rep in range(4 if loop else 1):
        for i in range(n-(1 if loop else 0)):
            a=x[i]; b=x[(i+1)%(n-1)] if loop else x[min(i+1,n-1)]; o[i]=y
            for q in range(sub): g=a+(b-a)*(q/sub); v=v+(k*(g-y)-c*v)*h; y=y+v*h
    if loop: o[-1]=o[0]
    else: o[-1]=y
    return o-x
def spinrot(D,i,ax,ang,P):
    """turn bone i (and everything under it) about its head"""
    R=axang(ax,ang); piv=P[i]
    for b in range(i,NB):
        q=b
        while q>i: q=PARENT[q]
        if q==i: D[b]=R@D[b]; P[b]=piv+R@(P[b]-piv)
def rattle(D,P,loop,amt):
    """head and jaw lag behind the body; loose jaw claps"""
    n=len(D); c=IX['neck']; h,j=IX['head'],IX['jaw']; L=spring(P[:,c].copy(),420,20,1/FPS,loop); a=np.clip(L*amt*7.5,-.30,.30)
    J=spring(P[:,h].copy(),700,14,1/FPS,loop)[:,2]; jaw=np.clip(-J*amt*16,0,.32)
    for i in range(n):
        lag=a[i]; ax=np.cross([0,0,1.],lag); m=np.linalg.norm(ax)
        if m>1e-5: spinrot(D[i],h,ax/m,m,P[i])
        spinrot(D[i],j,D[i][h]@np.array([1.,0,0]),jaw[i],P[i])
# ---------------------------------------------------------------- cloth chains
def sim_cloth(D,P,loop,wind,floor=True,settle=True):
    ks=list(CH); n=len(D); X0=np.array([CH[k] for k in ks]); par=np.array([IX['pelvis'] if k[0]=='r' else IX['chest'] for k in ks]); L=np.linalg.norm(np.diff(X0,axis=1),axis=2); ref=HEAD[par][:,None]; pair=[(0,1),(2,3),(4,5)]; wid=[np.linalg.norm(X0[a]-X0[b],axis=1) for a,b in pair]
    tgt=np.array([[P[i,p]+(X0[k]-HEAD[p])@D[i,p].T for k,p in enumerate(par)] for i in range(n)]); caps=[]
    for a,b,r in(('thigh_l','calf_l',.056),('thigh_r','calf_r',.056),('calf_l','foot_l',.058),('calf_r','foot_r',.058)): caps.append((P[:,IX[a]],P[:,IX[b]],r))
    up=np.array([0,0,1.]); ch=IX['chest']; pv=IX['pelvis']; caps.append((np.array([P[i,ch]+D[i,ch]@np.array([0,.045,.12]) for i in range(n)]),np.array([P[i,pv]+D[i,pv]@np.array([0,.02,.02]) for i in range(n)]),.098)); x=tgt[0].copy(); v=np.zeros_like(x); sub=10; dt=1/FPS/sub; out=np.zeros((n,)+x.shape); W=np.array([0,wind,0.])
    def step(i,j,u,first):
        nonlocal x,v
        T=tgt[i]+(tgt[j]-tgt[i])*u; r=x-v*0; acc=np.array([0,0,-9.8])+2.6*(W-v)+34*(T-x)*np.array([1,.55,.30,.16])[None,:,None]; v=v+acc*dt; v*=.996; q=x+v*dt; q[:,0]=T[:,0]
        for _ in range(4):
            for s in range(3):
                e=q[:,s+1]-q[:,s]; l=np.linalg.norm(e,axis=1,keepdims=True)+1e-9; c=e*(1-L[:,s:s+1]/l); 
                if s==0: q[:,1]-=c
                else: q[:,s]+=c*.5; q[:,s+1]-=c*.5
            for (a,b),w in zip(pair,wid):
                e=q[b,1:]-q[a,1:]; l=np.linalg.norm(e,axis=1,keepdims=True)+1e-9; f=np.clip(l,w[1:,None]*.82,w[1:,None]*1.12); c=e*(1-f/l)*.5; q[a,1:]+=c; q[b,1:]-=c
            for A,B_,rad in caps:
                a=A[i]+(A[j]-A[i])*u; b=B_[i]+(B_[j]-B_[i])*u; ab=b-a; h=np.clip(((q[:,1:]-a)@ab)/(ab@ab),0,1)[...,None]; e=q[:,1:]-(a+h*ab); l=np.linalg.norm(e,axis=2,keepdims=True)+1e-9; m=(l<rad); q[:,1:]=np.where(m,q[:,1:]+e/l*(rad-l),q[:,1:])
            for k,name in enumerate(ks):      # the loincloth hangs outside the pelvis, never through it
                if name[0]!='r': continue
                sg=-1. if name[3]=='f' else 1.; Y=D[i,pv][:,1]+(D[j,pv][:,1]-D[i,pv][:,1])*u; o=P[i,pv]+(P[j,pv]-P[i,pv])*u
                for m,lim in((1,.128),(2,.075)): g=sg*((q[k,m]-o)@Y+HEAD[pv][1]); q[k,m]+=sg*Y*max(0.,lim-g)
            if floor: q[...,2]=np.maximum(q[...,2],.012)
            q[:,0]=T[:,0]
        v=(q-x)/dt; v=np.clip(v,-9,9); 
        if floor: v[q[...,2]<.014]*=.8
        x=q
    for _ in range(45 if settle else 0):
        for s in range(sub): step(0,0,0,1)
    for rep in range(5 if loop else 1):
        for i in range(n):
            out[i]=x; j=(i+1)%(n-1) if loop else min(i+1,n-1)
            if loop and i==n-1: break
            for s in range(sub): step(i%(n-1) if loop else i,j,s/sub,0)
    if loop: # close the seam
        e=x-out[0]; 
        for i in range(n-1): out[i]=out[i]+e*0
        out[-1]=out[0]; k=min(6,n//4)
        for i in range(k): w=(i+1)/(k+1); out[n-1-k+i]=out[n-1-k+i]*(1-w)+(out[0])*w
    for i in range(n):
        for k,name in enumerate(ks):
            p=par[k]; Dp=D[i,p]
            for s in range(3):
                b=IX[f'{name}{s+1}']; r0=nz(X0[k,s+1]-X0[k,s]); Dp=between(Dp@r0,nz(out[i,k,s+1]-out[i,k,s]))@Dp; D[i,b]=Dp; P[i,b]=out[i,k,s]
    if floor and out[...,2].min()<.10: lay_flat(D,P,ks)
_K=None
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def lay_flat(D,P,ks):
    """cloth that reaches the floor turns flat on it, and no corner dips under"""
    global _K
    if _K is None: z=np.load(os.environ['SK_WORK']+'/cloth.npz'); _K=(z['v'],z['wi'],z['ww'])
    v,wi,ww=_K; B=[IX[f'{k}{s+1}'] for k in ks for s in range(3)]; n=len(D); top=np.array([P[:,b,2] for b in B]).T
    for q,b in enumerate(B):
        ax=(TAIL[b]-HEAD[b])/np.linalg.norm(TAIL[b]-HEAD[b])
        for i in range(n):
            w=ss(.16,.03,max(P[i,b,2],P[i,b,2]+(D[i,b]@(TAIL[b]-HEAD[b]))[2]))
            if w<=0: continue
            d=D[i,b]@ax; x=D[i,b]@np.array([1.,0,0]); y=np.cross(d,x); t=np.arctan2(-x[2],y[2]+1e-9); t=(t+np.pi/2)%np.pi-np.pi/2; t*=w; K=np.array([[0,-d[2],d[1]],[d[2],0,-d[0]],[-d[1],d[0],0]]); D[i,b]=(np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K)@D[i,b]
    M=np.array([(ww*(wi==b)).sum(1) for b in B])
    for _ in range(4):
        z=np.stack([np.einsum('vk,vkj,vkj->v',ww,D[i][wi][:,:,2],v[:,None]-HEAD[wi])+(ww*P[i][wi][...,2]).sum(1) for i in range(n)]); dp=np.clip(.004-z,0,None)
        if dp.max()<.002: break
        for q,b in enumerate(B):
            m=M[q]>.2; l=dp[:,m].max(1); l=np.maximum(l,np.convolve(np.r_[l[0],l,l[-1]],[.25,.5,.25],'valid')); P[:,b,2]+=l
# ---------------------------------------------------------------- elbows
def elbows(D,P):
    """The solver may throw an elbow to the other side of the arm when shoulder, hand and hint line up. Follow its swing about the
    shoulder-wrist line through the clip and carry it round smoothly instead; hands and weapon do not move."""
    n=len(D); ch=IX['chest']; ws=np.arctan2
    for sd,m in(('l',1.),('r',-1.)):
        u,l,h=IX['uparm_'+sd],IX['loarm_'+sd],IX['hand_'+sd]; ax=np.array([D[i,ch].T@((P[i,h]-P[i,u])/np.linalg.norm(P[i,h]-P[i,u])) for i in range(n)]); el=np.array([D[i,ch].T@(P[i,l]-P[i,u]) for i in range(n)])
        r=np.cross(ax[0],[0,0,1.]); r/=np.linalg.norm(r); th=np.zeros(n); ref=np.zeros((n,3)); amp=np.zeros(n)
        for i in range(n):
            if i: r=between(ax[i-1],ax[i])@r; r=r-ax[i]*(r@ax[i]); r/=np.linalg.norm(r)
            ref[i]=r; e=el[i]-ax[i]*(el[i]@ax[i]); amp[i]=np.linalg.norm(e); th[i]=ws(e@np.cross(ax[i],r),e@r)
        sh=lambda i,t:P[i,u]@D[i,ch]-P[i,ch]@D[i,ch]+ax[i]*(el[i]@ax[i])+amp[i]*(ref[i]*np.cos(t)+np.cross(ax[i],ref[i])*np.sin(t))      # elbow in chest space
        d=(np.diff(th)+np.pi)%(2*np.pi)-np.pi; F=sorted(np.flatnonzero(np.abs(d)>1.5),key=lambda i:-abs(d[i]))[:7]; best=None
        for bits in range(1<<len(F)):      # each flip can be carried round either way: least winding overall, and not through the ribs
            e=d.copy()
            for q,i in enumerate(F):
                if bits>>q&1: e[i]-=np.sign(d[i])*2*np.pi
            t=th[0]+np.r_[0,np.cumsum(e)]; c=np.ptp(t)+.4*np.abs(e).sum()+sum(4*max(0.,.24-min(np.hypot(*sh(i+1,t[i]+e[i]*k)[:2]) for k in(.35,.5,.65))) for i in F)
            if best is None or c<best[0]: best=(c,t)
        th=best[1]
        dv=np.abs(np.diff(th)); q=np.r_[dv[0],np.maximum(dv[1:],dv[:-1]),dv[-1]]; q=np.maximum(q,np.maximum(np.r_[0,q[:-1]],np.r_[q[1:],0])); w=np.exp(-(q/.22)**2)+.004; w[[0,-1]]=1e4
        D1=np.diff(np.eye(n),axis=0); D2=np.diff(np.eye(n),2,axis=0); t2=np.linalg.solve(np.diag(w)+.25*D1.T@D1+1.2*D2.T@D2,w*th)
        for i in range(n):
            R=axang(D[i,ch]@ax[i],t2[i]-th[i]); D[i,u]=R@D[i,u]; D[i,l]=R@D[i,l]; P[i,l]=P[i,u]+R@(P[i,l]-P[i,u])
# ---------------------------------------------------------------- floor contact for falls
_S=None
def lowest(D,P,sword=False):
    global _S
    if _S is None:
        W=os.environ['SK_WORK']; z=np.load(W+'/body.npz'); i=np.random.default_rng(0).permutation(len(z['v']))[:9000]; _S=(z['v'][i],z['wi'][i],z['ww'][i])
    v,wi,ww=_S; q=np.einsum('vk,vkij,vkj->vi',ww,D[wi],v[:,None]-HEAD[wi])+np.einsum('vk,vkj->vj',ww,P[wi]); return q[:,2].min()
def bake(keys,stance,dur,loop=False,speed=0.,amt=1.,cloth=True,wind=None):
    n=max(int(round(dur*FPS)),2)+1; tr=track([(t,d) for t,d in keys],{**XB,**stance},n,dur,loop); R=[solve({k:v[i] for k,v in tr.items()},i/FPS) for i in range(n)]; D=np.array([r[0] for r in R]); P=np.array([r[1] for r in R])
    if not loop: elbows(D,P)
    rattle(D,P,loop,amt)
    gz=tr['gz'][:,0]
    if gz.max()>0:
        z=np.array([lowest(D[i],P[i]) for i in range(n)]); off=np.where(z<0,-z,-z*np.clip(gz,0,1)); off=np.convolve(np.r_[off[0],off,off[-1]],[.2,.6,.2],'valid'); off=np.maximum(off,np.where(gz>0,-z,off)); P[...,2]+=off[:,None]
    if cloth: sim_cloth(D,P,loop,speed*.55 if wind is None else wind)
    return dict(D=D,P=P,dur=dur,loop=loop,speed=speed)
# ---------------------------------------------------------------- stances
add=lambda a,b:tuple(np.asarray(a,float)+np.asarray(b,float))
RELAX=dict(fl=(-.01,.05,0,10,0),fr=(.03,-.08,0,-20,0),pv=(0,0,-.018),pr=(-6,3,1.5),sp=(4,13,-3),hd=(-4,10,-5),hr=(.43,.10,-.965),wr=(.26,.60,-.76),er=(.35,-1,-.2),hl=(-.41,.10,-.965),ul=(.25,.95,.0),el=(-.35,-1,-.2),cl=.30,cw=.10,jaw=.10)
READY=dict(fl=(-.05,.21,0,8,0),fr=(.08,-.20,0,-36,0),pv=(0,.01,-.085),pr=(-20,7,0),sp=(6,15,0),hd=(0,6,0),hr=(.58,.24,-.46),wr=(.02,.70,.72),er=(.8,-.5,-.5),hl=(-.40,.58,-.26),ul=(.55,.25,.60),el=(-.95,-.1,-.35),cl=.12,cw=.75,jaw=.12)
C={}
def clip(n,keys,stance,dur,**k): C[n]=(keys,stance,dur,k)
def sway(b,dur,a=1.,jit=0.,look=4.):
    K=[]
    for t in np.linspace(0,dur,13)[:-1]:
        q=2*np.pi*t/dur; s,c=np.sin(q),np.cos(q); K.append((t,dict(pv=add(b['pv'],(.010*s*a,.004*c*a,-.005*(1-np.cos(2*q))*a)),pr=add(b['pr'],(1.5*s*a,.8*c*a,1.2*s*a)),sp=add(b['sp'],(-2.5*s*a,2.2*np.sin(2*q+.6)*a,-2*s*a)),hd=add(b['hd'],(look*np.sin(q+.9)*a,2.5*np.sin(2*q)*a,3*np.cos(q+.4)*a)),hr=add(b['hr'],(.008*s*a,.018*c*a,.010*np.sin(2*q+.3)*a)),hl=add(b['hl'],(.010*s*a,-.022*np.cos(q+.5)*a,.012*np.sin(2*q-.4)*a)),wr=add(b['wr'],(.03*s*a,0,.05*np.sin(2*q)*a)),jaw=b['jaw']+.05*(1+np.sin(2*q))*a,cl=b['cl']+.05*np.sin(q+1)*a)))
    return K
clip('idle',sway(RELAX,4.2),RELAX,4.2,loop=True)
clip('idle_combat',sway(READY,1.8,1.15,look=2.),READY,1.8,loop=True)
clip('idle_twitch',[(0,{}),(.55,dict(hd=(-6,12,-8),jaw=.1)),(.66,dict(hd=(38,4,16),sp=(12,11,2),jaw=.55)),(.74,dict(hd=(33,7,13),jaw=.05)),(1.25,dict(hd=(35,6,15),sp=(12,12,2))),(1.36,dict(hd=(-30,2,-24),sp=(-6,12,-4),shr=.9,jaw=.6)),(1.44,dict(hd=(-26,5,-20),jaw=.0,shr=.7)),(1.56,dict(jaw=.45)),(1.64,dict(jaw=0.)),(1.76,dict(jaw=.5)),(1.84,dict(jaw=.05)),(1.95,dict(hd=(-27,4,-21),hl=(-.46,.34,-.66),cl=.0,cw=1.,shr=.2)),(2.35,dict(hl=(-.46,.36,-.64),cl=.85,cw=.2)),(2.75,dict(hd=(-8,10,-6),cl=.4,cw=.1)),(3.3,{**RELAX})],RELAX,3.3)
# ---- locomotion on the repo's gait generator
L_=SV.L
def gait(n,base,dv,stride,T,duty,lift,run=False,mod=None,**k):
    K=libclips.loco(base,dv,stride,T,duty,lift,run,**k); v=stride*L_/(duty*T)
    if mod: K=[(t,mod(t/T*2*np.pi,dict(d))) for t,d in K]
    clip(n,K,base,T,loop=True,speed=v*(dv[1] if abs(dv[1])>.3 else .3)); C[n][3]['v']=v; C[n][3]['dir']=dv
WALK={**RELAX,'hr':(.46,.12,-.92),'hl':(-.43,.12,-.93),'sp':(3,17,-2),'hd':(-2,12,-4),'cw':.45,'cl':.15}
def limp(q,d): d['hd']=(3*np.sin(q),12+3*np.sin(2*q),-5+5*np.sin(q+.5)); d['sp']=add(d['sp'],(0,2*np.sin(2*q),3.5*np.sin(q+.2))); d['jaw']=.12+.10*max(0,np.sin(2*q)); d['pv']=add(d['pv'],(0,0,-.012*max(0,np.sin(q)))); return d
gait('walk',WALK,(0,1),.56,1.16,.61,.075,mod=limp,arms=1.15,lean=3)
RUN={**READY,'pr':(-8,8,0),'sp':(0,20,0),'hd':(0,2,0),'hr':(.62,-.12,-.52),'wr':(.10,.55,.72),'hl':(-.44,.42,-.38),'cw':.9}
def lope(q,d): d['hd']=(4*np.sin(q),2+4*np.sin(2*q),4*np.sin(q+.6)); d['jaw']=.45+.2*np.sin(2*q); return d
gait('run',RUN,(0,1),.84,.62,.36,.21,True,mod=lope,lean=7,arms=1.2)
gait('walk_back',READY,(0,-1),.42,.95,.60,.07); gait('strafe_left',READY,(-1,0),.38,.80,.58,.07); gait('strafe_right',READY,(1,0),.38,.80,.58,.07)
AIR=dict(fl=(-.03,.28,.20,4,-14),fr=(.05,-.14,.16,-14,-48),hr=(.74,.20,.12),wr=(.25,.35,.9),hl=(-.68,.36,.16),cw=1.)
clip('jump',[(0,{}),(.18,dict(pv=(0,-.02,-.24),pr=(-12,18,0),sp=(0,20,0),hr=(.58,-.28,-.60),hl=(-.54,-.12,-.62),wr=(.1,.9,.2),jaw=.0)),(.30,dict(pv=(0,.05,.02),pr=(-6,2,0),sp=(0,-2,0),hr=(.62,.36,-.05),hl=(-.52,.52,.0),fl=(-.03,.10,-.01,4,-50),fr=(.05,-.16,-.01,-20,-60),rt=(0,0,.02),jaw=.6)),(.52,dict(**AIR,pv=(0,.05,-.02),sp=(0,8,0),rt=(0,0,.52))),(.60,dict(rt=(0,0,.55))),(.86,dict(fl=(-.04,.24,.03,6,10),fr=(.07,-.18,.02,-24,-16),pv=(0,.03,-.03),rt=(0,0,.05),hr=(.70,.26,.05),hl=(-.62,.44,.10))),(.91,dict(rt=(0,0,0),pv=(0,.02,-.14),fl=(-.04,.22,0,6,0),fr=(.07,-.20,0,-28,-8))),(1.02,dict(pv=(0,.03,-.30),pr=(-12,24,0),sp=(0,22,0),hr=(.62,.18,-.60),wr=(0,.95,.1),hl=(-.46,.50,-.60),jaw=.7)),(1.45,{**READY})],READY,1.45)
# ---- attacks: marks h0,h1 are the window in which the blade cuts
ST=dict(fl=(-.06,.42,0,6,0))
def atk(n,keys,dur,h0,h1,st=READY): clip(n,keys,st,dur,hit=(h0,h1))
atk('attack_slash_right',[(0,{}),(.26,dict(hr=(.80,-.20,.14),wr=(.50,-.66,.56),sp=(-42,2,6),pr=(-34,2,0),pv=(.02,-.06,-.08),hl=(-.16,.64,-.16),hd=(-4,4,0),jaw=.2)),(.42,dict(hr=(.80,-.28,.16),wr=(.48,-.78,.42),sp=(-48,1,7),pr=(-38,1,0),pv=(.02,-.08,-.10))),(.50,dict(hr=(.74,.40,.06),wr=(.93,.28,.22),sp=(-10,8,0),pr=(-14,6,0),pv=(0,.05,-.09),fl=(-.06,.36,.04,6,10),jaw=.9)),(.55,dict(hr=(.20,.90,-.04),wr=(.10,1,-.02),sp=(18,11,-4),pr=(6,8,0),pv=(0,.13,-.12),**ST)),(.62,dict(hr=(-.42,.58,-.20),wr=(-.93,.32,-.12),sp=(40,13,-7),pr=(18,8,0),pv=(0,.15,-.13),hl=(-.62,.05,-.40),hd=(10,6,0),**ST)),(.76,dict(hr=(-.48,.34,-.30),wr=(-.80,-.25,.20),sp=(42,14,-6),pr=(18,8,0),pv=(0,.14,-.13),hl=(-.66,-.05,-.36),jaw=.5,**ST)),(.92,dict(hr=(-.20,.44,-.36),wr=(-.55,.45,.55),sp=(24,14,-3),pr=(0,7,0),pv=(0,.08,-.10))),(1.18,{**READY})],1.18,.48,.62)
atk('attack_slash_left',[(0,{}),(.24,dict(hr=(-.36,.34,.20),wr=(-.60,-.55,.55),sp=(40,4,-6),pr=(10,3,0),pv=(0,-.04,-.08),hl=(-.60,.10,-.40),hd=(6,4,0))),(.38,dict(hr=(-.42,.28,.22),wr=(-.58,-.70,.42),sp=(45,4,-6),pr=(14,3,0),pv=(0,-.06,-.09))),(.46,dict(hr=(-.24,.70,.06),wr=(-.92,.40,.20),sp=(18,8,0),pr=(0,6,0),pv=(0,.05,-.09),jaw=.9)),(.51,dict(hr=(.32,.92,-.02),wr=(-.05,1,.0),sp=(-8,10,3),pr=(-10,7,0),pv=(0,.12,-.12),**ST)),(.58,dict(hr=(.80,.40,-.06),wr=(.93,.36,.05),sp=(-34,9,6),pr=(-24,6,0),pv=(0,.13,-.12),hl=(-.30,.62,-.24),**ST)),(.72,dict(hr=(.84,.04,-.10),wr=(.72,-.40,.45),sp=(-38,8,6),pr=(-26,6,0),pv=(0,.12,-.12),jaw=.4,**ST)),(1.10,{**READY})],1.10,.44,.58)
atk('attack_overhead',[(0,{}),(.30,dict(hr=(.36,.02,.62),wr=(.12,-.62,.76),sp=(-12,-12,4),pr=(-22,-6,0),pv=(0,-.07,-.03),shr=.8,hl=(-.40,.56,.40),ul=(.5,.0,.8),hd=(0,-10,0),fl=(-.05,.22,.06,6,14),jaw=.5)),(.50,dict(hr=(.32,-.10,.66),wr=(.08,-.92,.30),sp=(-14,-18,5),pr=(-24,-9,0),pv=(0,-.10,-.02),shr=1.,hl=(-.40,.50,.50),hd=(0,-14,0),fl=(-.05,.26,.12,6,18),jaw=1.)),(.58,dict(hr=(.32,.50,.52),wr=(.02,.40,.90),sp=(-4,6,0),pr=(-12,5,0),pv=(0,.08,-.07),shr=.4,hl=(-.52,.30,.0),fl=(-.06,.42,.05,6,8))),(.63,dict(hr=(.20,.90,.0),wr=(-.04,1,-.06),sp=(8,24,-2),pr=(-2,14,0),pv=(0,.15,-.15),fl=(-.06,.46,0,6,0),hl=(-.66,-.04,-.24))),(.70,dict(hr=(.06,.66,-.50),wr=(-.16,.80,-.58),sp=(14,34,-3),pr=(4,18,0),pv=(0,.16,-.20),shr=0.,hl=(-.70,-.20,-.16),hd=(0,14,0),fl=(-.06,.46,0,6,0),fr=(.08,-.22,0,-36,-24))),(.84,dict(hr=(.04,.60,-.54),wr=(-.18,.84,-.50),sp=(13,33,-3),pr=(3,17,0),pv=(0,.15,-.19),fl=(-.06,.46,0,6,0),fr=(.08,-.22,0,-36,-24),jaw=.6)),(1.05,dict(hr=(.20,.54,-.50),wr=(-.15,.92,.10),sp=(8,24,0),pr=(-8,12,0),pv=(0,.08,-.14))),(1.38,{**READY})],1.38,.57,.71)
atk('attack_thrust',[(0,{}),(.24,dict(hr=(.58,-.24,-.20),wr=(-.14,1,.06),sp=(-34,6,3),pr=(-36,4,0),pv=(0,-.10,-.10),hl=(-.22,.72,-.10),ul=(.4,.1,.8),hd=(0,4,0))),(.38,dict(hr=(.58,-.34,-.18),wr=(-.14,1,.04),sp=(-40,6,3),pr=(-40,4,0),pv=(0,-.13,-.12),jaw=.2)),(.48,dict(hr=(.22,1.0,-.02),wr=(-.05,1,.0),sp=(20,16,0),pr=(8,12,0),pv=(0,.20,-.18),fl=(-.06,.56,0,6,0),fr=(.08,-.24,0,-40,-30),hl=(-.60,-.20,-.30),jaw=1.,hd=(0,2,0))),(.60,dict(hr=(.20,1.02,-.03),wr=(-.05,1,-.02),sp=(22,16,0),pr=(9,12,0),pv=(0,.21,-.18),fl=(-.06,.56,0,6,0),fr=(.08,-.24,0,-40,-30))),(.76,dict(hr=(.36,.42,-.22),wr=(-.12,1,.10),sp=(-6,14,0),pr=(-10,9,0),pv=(0,.10,-.13),fl=(-.06,.42,0,6,0),jaw=.3)),(1.08,{**READY})],1.08,.44,.60)
c1=[(t*.92,d) for t,d in C['attack_slash_right'][0] if t<.78]; c2=[(.70+(t-.38)*.95,d) for t,d in C['attack_slash_left'][0] if .37<t<.74]; c3=[(1.06+(t-.30)*.98,d) for t,d in C['attack_overhead'][0] if t>.29]
atk('attack_combo',c1[:-1]+[(.62,c1[-1][1])]+c2+[(k[0]+.14,k[1]) for k in c3],2.28,.44,1.60)
turn=lambda a:dict(ry=a)
atk('attack_spin',[(0,{}),(.28,dict(hr=(.82,-.24,.0),wr=(.60,-.75,.25),sp=(-46,8,6),pr=(-30,6,0),pv=(0,-.04,-.16),hl=(-.20,.62,-.20),ry=-18.,jaw=.3)),(.44,dict(hr=(.82,-.28,-.02),wr=(.62,-.76,.18),sp=(-50,10,6),pr=(-32,8,0),pv=(0,-.04,-.20),ry=-26.)),(.56,dict(hr=(.96,.20,-.04),wr=(.98,.12,.02),sp=(-16,10,6),pr=(-6,8,0),pv=(0,.0,-.12),ry=60.,hl=(-.86,.10,-.06),fl=(-.04,.18,.06,10,-20),fr=(.06,-.22,.04,-20,-30),jaw=1.)),(.68,dict(hr=(.98,.16,-.05),wr=(.99,.05,.0),sp=(-10,8,6),pv=(0,.0,-.08),ry=190.,fl=(-.04,.12,.02,10,-30),fr=(.10,-.20,.10,-20,-30),hl=(-.90,.05,-.02))),(.80,dict(hr=(.90,.40,-.08),wr=(.90,.42,-.05),sp=(6,12,0),pv=(0,.02,-.12),ry=310.,fl=(-.06,.26,.04,6,0),fr=(.08,-.22,.0,-30,-20))),(.90,dict(hr=(.18,.90,-.14),wr=(-.10,1,-.08),sp=(26,16,-4),pr=(6,8,0),pv=(0,.10,-.17),ry=360.,**ST)),(1.00,dict(hr=(-.40,.54,-.26),wr=(-.90,.30,-.10),sp=(42,16,-6),pr=(14,8,0),pv=(0,.12,-.18),ry=366.,hl=(-.70,-.10,-.30),**ST)),(1.14,dict(hr=(-.44,.38,-.32),wr=(-.82,-.10,.10),sp=(42,17,-6),pv=(0,.12,-.17),ry=364.,jaw=.5,**ST)),(1.55,{**READY,'ry':360.})],1.55,.50,1.00)
atk('attack_claw',[(0,{}),(.20,dict(hl=(-.78,-.12,.20),ul=(.2,.9,.4),sp=(34,2,-6),pr=(6,2,0),pv=(0,-.05,-.08),cw=1.,cl=0.,hr=(.40,.44,-.40),shl=.6)),(.32,dict(hl=(-.80,-.20,.24),sp=(40,2,-7),pr=(10,2,0),pv=(0,-.06,-.09),jaw=.3)),(.42,dict(hl=(-.40,.84,.10),ul=(.75,.2,.6),sp=(-8,14,0),pr=(-14,8,0),pv=(0,.10,-.11),jaw=1.,hr=(.70,.0,-.40),fr=(.06,.10,.05,-14,8))),(.50,dict(hl=(.26,.74,-.18),ul=(.9,-.3,.2),sp=(-34,20,5),pr=(-24,10,0),pv=(0,.16,-.14),fr=(.05,.26,0,-10,0),fl=(-.06,.10,0,16,-14),shl=0.,hr=(.80,-.16,-.30))),(.62,dict(hl=(.34,.50,-.34),sp=(-38,20,5),pr=(-26,10,0),pv=(0,.16,-.14),cl=.7,cw=.5,fr=(.05,.26,0,-10,0),fl=(-.06,.10,0,16,-14))),(1.0,{**READY})],1.0,.38,.54)
# ---- defence and reactions
BL=dict(hr=(.30,.62,.06),wr=(-.84,.12,.52),hl=(-.34,.66,.30),ul=(.6,-.1,.7),cw=0.,cl=.3,sp=(-4,10,0),pr=(-14,6,0),pv=(0,-.02,-.12),hd=(0,12,0),er=(.7,-.2,-.7),shr=.4,shl=.4)
clip('block',[(0,{}),(.14,BL),(.24,{**BL,'pv':(0,-.03,-.13)}),(.50,BL)],READY,.50,hold=.14)
clip('block_hit',[(0,BL),(.06,{**BL,'hr':(.30,.44,.02),'hl':(-.34,.48,.24),'pv':(0,-.12,-.16),'sp':(-6,-2,0),'pr':(-14,-2,0),'hd':(0,-4,0),'jaw':.7}),(.18,{**BL,'hr':(.30,.50,.03),'hl':(-.34,.54,.26),'pv':(0,-.10,-.15),'sp':(-6,4,0),'jaw':.3}),(.45,BL)],{**READY,**BL},.45,amt=1.6)
FL=dict(hr=(.74,.02,-.16),hl=(-.70,.24,-.08),wr=(.2,.8,.5),cw=.6,jaw=1.)
clip('hit_front',[(0,{}),(.07,dict(sp=(10,-26,4),pr=(-12,-8,0),pv=(0,-.10,-.08),hd=(8,-30,6),**FL)),(.17,dict(sp=(6,-14,2),pr=(-14,-3,0),pv=(0,-.12,-.10),hd=(4,-8,2),jaw=.5)),(.30,dict(sp=(4,20,0),pv=(0,-.06,-.10),hd=(0,14,-4),jaw=.15)),(.55,{**READY})],READY,.55,amt=1.8)
clip('hit_left',[(0,{}),(.07,dict(sp=(-34,4,20),pr=(-30,2,8),pv=(.06,-.03,-.09),hd=(-44,0,24),**FL)),(.18,dict(sp=(-24,8,12),pr=(-26,4,5),pv=(.07,-.03,-.10),hd=(-26,8,12),jaw=.4)),(.55,{**READY})],READY,.55,amt=1.8)
clip('hit_right',[(0,{}),(.07,dict(sp=(40,4,-20),pr=(4,2,-8),pv=(-.06,-.03,-.09),hd=(44,0,-24),**FL)),(.18,dict(sp=(28,8,-12),pr=(-4,4,-5),pv=(-.07,-.03,-.10),hd=(26,8,-12),jaw=.4)),(.55,{**READY})],READY,.55,amt=1.8)
clip('hit_back',[(0,{}),(.07,dict(sp=(-6,-18,0),pr=(-16,14,0),pv=(0,.12,-.08),hd=(0,-26,-4),hr=(.78,-.24,-.20),hl=(-.74,-.20,-.16),wr=(.3,.7,.6),jaw=1.)),(.18,dict(sp=(0,30,0),pr=(-16,16,0),pv=(0,.16,-.13),hd=(0,30,4),hr=(.60,.30,-.56),hl=(-.52,.46,-.50),fl=(-.05,.34,0,6,0),jaw=.4)),(.58,{**READY})],READY,.58,amt=1.8)
clip('stagger',[(0,{}),(.09,dict(sp=(14,-28,8),pr=(-6,-12,3),pv=(0,-.12,-.09),hd=(16,-32,8),hr=(.86,.05,.06),hl=(-.82,.24,.10),wr=(.5,.4,.8),cw=1.,jaw=1.)),(.28,dict(sp=(4,-14,5),pr=(-12,-7,2),pv=(.02,-.28,-.12),fl=(-.06,-.08,.07,12,0),fr=(.09,-.34,0,-34,-20),hr=(.80,.18,-.12),hl=(-.78,.34,-.04),hd=(6,-12,6))),(.46,dict(sp=(-10,16,-8),pr=(-18,8,-4),pv=(-.03,-.38,-.17),fl=(-.08,-.24,0,14,0),fr=(.10,-.44,.05,-34,-10),hd=(-10,24,-12),hr=(.70,.26,-.42),hl=(-.54,.50,-.46),jaw=.4)),(.64,dict(pv=(.03,-.42,-.15),fr=(.10,-.64,0,-34,0),fl=(-.08,-.24,0,14,0),sp=(8,22,6),hd=(8,22,10),hr=(.62,.24,-.50))),(.98,dict(pv=(0,-.24,-.10),fl=(-.05,.0,0,8,0),fr=(.09,-.50,.0,-34,-14),sp=(4,18,0),hd=(0,12,0),jaw=.2)),(1.15,dict(pv=(0,-.10,-.09),fr=(.08,-.34,.05,-36,-10),fl=(-.05,.10,.02,8,0))),(1.35,{**READY})],READY,1.35,amt=1.6)
BACK=dict(pv=(0,-.52,-.93),pr=(0,-87,0),sp=(0,-2,0),hd=(16,-82,0),fl=(-.10,.40,-.075,24,74),fr=(.10,.36,-.075,-30,72),hr=(.94,-.10,-.10),wr=(.80,-.60,.0),hl=(-.92,-.20,-.10),ul=(-.3,1,.1),er=(.4,0,-1),el=(-.4,0,-1),cw=.35,cl=.25,gz=1.)
FRONT=dict(pv=(0,.42,-.93),pr=(0,85,0),sp=(6,2,0),hd=(52,72,0),fl=(-.08,-.42,.02,12,-80),fr=(.08,-.46,.02,-16,-80),hr=(.74,.66,-.10),wr=(.50,.86,.0),hl=(-.66,.72,-.10),ul=(.5,.85,0),er=(1,0,.2),el=(-1,0,.2),cw=.4,cl=.2,gz=1.)
clip('knockdown',[(0,{}),(.10,dict(sp=(8,-28,4),pr=(0,-20,0),pv=(0,-.15,-.10),hd=(0,-26,0),hr=(.86,.15,.10),hl=(-.80,.35,.12),fl=(-.05,.24,.12,8,30),cw=1.,jaw=1.,gz=0.)),(.32,{**BACK,'pv':(0,-.40,-.62),'pr':(0,-60,0),'fl':(-.10,.42,.22,20,50),'fr':(.10,.32,.14,-24,40),'hr':(.85,.10,.20),'hl':(-.80,.15,.20),'hd':(0,-42,0),'gz':0.}),(.45,BACK),(.54,{**BACK,'pv':(0,-.53,-.88),'hr':(.92,-.05,.05),'hl':(-.88,-.10,.05),'fl':(-.10,.40,.0,24,60)}),(.64,BACK),(1.0,{**BACK,'jaw':.3})],READY,1.0,amt=1.4)
clip('get_up',[(0,{}),(.30,{**BACK,'hd':(4,-50,0),'jaw':.4,'sp':(0,14,0)}),(.62,dict(pv=(.06,-.42,-.74),pr=(-20,-40,10),sp=(-8,28,6),hd=(0,-6,0),fl=(-.08,.10,0,14,0),fr=(.12,.02,.0,-40,-30),hr=(.62,-.45,-.60),wr=(.55,.8,.05),hl=(-.50,.45,-.30),ul=(.4,.5,.6),er=(.8,-.6,0),el=(-.8,0,-.6),cw=1.,gz=.4)),(1.00,dict(pv=(.03,-.16,-.44),pr=(-20,18,4),sp=(0,28,0),hd=(0,10,0),fl=(-.04,.16,0,8,0),fr=(.08,-.22,0,-34,-36),hr=(.55,.05,-.66),wr=(.1,.95,.15),hl=(-.36,.55,-.42),jaw=.6,gz=0.)),(1.18,dict(pv=(0,-.06,-.28),hd=(12,8,8))),(1.55,{**READY})],{**READY,**BACK,'jaw':.3},1.55,amt=1.3)
clip('death_backward',[(0,{}),(.10,dict(sp=(12,-30,8),pr=(-6,-14,0),pv=(0,-.12,-.09),hd=(14,-34,0),hr=(.84,.20,.05),hl=(-.78,.30,.08),cw=1.,jaw=1.,gr=.9)),(.30,dict(pv=(0,-.26,-.16),pr=(-4,-20,3),sp=(6,-22,6),fl=(-.06,.0,.10,10,10),fr=(.09,-.26,0,-34,-10),hr=(.88,.15,.20),hl=(-.80,.25,.28),hd=(4,-34,6))),(.55,{**BACK,'pv':(0,-.40,-.56),'pr':(0,-52,4),'fl':(-.08,.16,.0,14,6),'fr':(.10,-.02,.0,-30,0),'hr':(.86,.05,.25),'hl':(-.82,.10,.30),'hd':(0,-44,0),'gz':0.}),(.74,BACK),(.83,{**BACK,'pv':(0,-.53,-.88),'hr':(.92,-.12,.04),'hl':(-.90,-.20,.06),'hd':(8,-70,0),'fl':(-.10,.40,.01,24,62)}),(.94,{**BACK,'gr':.6}),(1.06,{**BACK,'hd':(30,-80,6),'gr':.45,'jaw':.9}),(1.25,{**BACK,'hd':(42,-82,8),'gr':.45,'jaw':.6}),(1.5,{**BACK,'hd':(44,-82,8),'gr':.45,'jaw':.65,'cw':.6})],READY,1.5,amt=1.5)
clip('death_forward',[(0,{}),(.12,dict(sp=(-6,32,0),pr=(-10,16,0),pv=(0,.02,-.12),hd=(0,36,0),hr=(.46,.40,-.62),hl=(-.10,.40,-.30),ul=(.8,.1,.5),cl=.6,cw=.3,jaw=1.)),(.44,dict(pv=(0,.05,-.50),pr=(-6,14,0),sp=(-4,32,0),hd=(4,40,0),fl=(-.05,-.20,.02,4,-62),fr=(.07,-.34,.02,-10,-66),hr=(.52,.30,-.66),wr=(.45,.88,.0),hl=(-.12,.42,-.32))),(.52,dict(pv=(0,.05,-.475))),(.80,dict(pv=(0,.09,-.52),pr=(0,24,3),sp=(0,30,4),hd=(10,46,8),hl=(-.40,.40,-.60),cl=.2,gz=0.,fl=(-.05,-.24,.02,4,-66),fr=(.07,-.36,.02,-10,-68))),(1.06,{**FRONT,'pv':(0,.36,-.86),'pr':(0,74,0),'gz':.5}),(1.12,FRONT),(1.19,{**FRONT,'pv':(0,.42,-.90),'hd':(46,64,0)}),(1.28,{**FRONT,'gr':.5}),(1.6,{**FRONT,'gr':.45,'jaw':.6,'cl':.45})],READY,1.6,amt=1.4)
clip('roar',[(0,{}),(.35,dict(pv=(0,.0,-.16),pr=(-12,16,0),sp=(0,34,0),hd=(0,34,0),hr=(.52,.20,-.56),wr=(.3,.9,.2),hl=(-.46,.36,-.54),cl=.7,cw=.2,jaw=0.)),(.62,dict(pv=(0,.02,-.05),pr=(-10,-6,0),sp=(0,-20,0),hd=(0,-24,0),hr=(.84,.04,.02),wr=(.72,.25,.72),hl=(-.82,.10,.0),ul=(.0,.4,.9),cl=0.,cw=1.,jaw=1.3,shr=.6,shl=.6,fl=(-.07,.26,0,10,0)))]+[(.72+i*.10,dict(hd=((-1)**i*5,-23+i,(-1)**i*4),sp=((-1)**i*2,-19,0),jaw=1.3-.12*(i%2),hr=(.84,.04,.02+.012*(-1)**i),hl=(-.82,.10,-.012*(-1)**i))) for i in range(9)]+[(1.85,dict(hd=(0,-8,0),jaw=.5,sp=(0,4,0))),(2.2,{**READY})],{**READY},2.2)
def all_clips(names=None):
    o={}
    for n,(k,s,d,kw) in C.items():
        if names and n not in names: continue
        c=bake(k,s,d,kw.get('loop',False),kw.get('speed',0.),kw.get('amt',1.)); c.update({q:kw[q] for q in('hit','hold','v','dir') if q in kw}); o[n]=c
    return o
