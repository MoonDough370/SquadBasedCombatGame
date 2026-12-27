"""Hand keyed animation: sparse keys of readable parameters -> IK per race -> bone tracks.
Vectors are (right, forward, up). Hands: position relative to the shoulder centre in arm lengths.
Feet and pelvis: relative to the neutral stance in leg lengths. Angles in degrees; yaw + turns left, pitch + leans forward, roll + leans right."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from rig import *
FPS=20
Bv=lambda v:np.array([-v[0],-v[1],v[2]],float)          # (r,f,u) -> blender axes (left +x, front -y)
def nz(v): v=np.asarray(v,float); return v/(np.linalg.norm(v)+1e-9)
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def eul(y,p,r): y,p,r=np.radians([y,p,r]); return Rz(y)@Rx(p)@Ry(r)     # facing -y: +rx pitches forward
def between(a,b):
    a,b=nz(a),nz(b); v=np.cross(a,b); c=a@b
    if c<-.9999: p=nz(np.cross(a,[.3,.5,.81])); return 2*np.outer(p,p)-np.eye(3)
    K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K/(1+c)
def axang(v,a): v=nz(v); K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def limit(R,mx):
    a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1))
    if a<=mx: return R,0.
    v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]); return axang(v,mx),a-mx
def quat(R):
    t=np.trace(R)
    if t>0: s=np.sqrt(t+1)*2; q=[(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s,s/4]
    else:
        i=int(np.argmax(np.diag(R))); j,k=(i+1)%3,(i+2)%3; s=np.sqrt(max(R[i,i]-R[j,j]-R[k,k]+1,1e-12))*2; q=[0]*4; q[i]=s/4; q[3]=(R[k,j]-R[j,k])/s; q[j]=(R[j,i]+R[i,j])/s; q[k]=(R[k,i]+R[i,k])/s
    q=np.array(q); return q/np.linalg.norm(q)
# ---------------------------------------------------------------- parameters
BASE=dict(pv=(0,0,-.035),pr=(0,0,0),sp=(0,4,0),hd=(0,0,0),  # pelvis offset, pelvis rot, spine bend, head (absolute yaw/pitch/roll)
 fl=(-.02,.10,0,8,0),fr=(.04,-.12,0,-28,0),                 # feet: r,f,u,yaw,pitch(toes up +)
 hr=(.30,.42,-.30),wr=(.1,.45,.9),hl=(-.22,.55,-.22),wl=(0,1,0),ul=(0,0,1),   # right hand + weapon axis; left hand + (shield normal / weapon axis) + up
 er=(.8,-.3,-.75),el=(-.8,-.3,-.75),lg=0.,                 # elbow hints; lg: left hand on the shaft at this offset (metres*weapon) when two handed
 jaw=0.,shr=0.,shl=0.,eg=(0,0,0),                          # jaw open, shoulder shrugs, eg: explicit edge direction (0 = automatic)
 nk=0.,ar=0.,dr=1.,lh=1.,tw=0.)                                       # bow: string drawn 0..1, arrow visible; lh: left hand attached; tw twist of the shield
VEC={k:len(v) for k,v in BASE.items() if isinstance(v,tuple)}
def P(*a,**k):
    d={}
    for q in a: d.update(q)
    d.update(k); return d
def track(keys,stance,n,dur,loop):
    """keys: [(t,{..})] -> array dict sampled at n frames"""
    T=np.linspace(0,dur,n); out={}
    for k,b in {**BASE,**stance}.items():
        ks=[(t,d[k]) for t,d in keys if k in d]; b=np.atleast_1d(np.asarray(b,float))
        if not ks: out[k]=np.tile(b,(n,1)); continue
        if ks[0][0]>1e-6: ks=[(0.,ks[-1][1] if loop else b)]+ks
        if ks[-1][0]<dur-1e-6: ks=ks+[(dur,ks[0][1] if loop else ks[-1][1])]
        t=np.array([a for a,_ in ks]); v=np.array([np.atleast_1d(np.asarray(x,float)) for _,x in ks])
        if len(t)==2 and np.allclose(v[0],v[1]): out[k]=np.tile(v[0],(n,1)); continue
        if loop: t3=np.concatenate([t[:-1]-dur,t[:-1],t+dur]); v3=np.concatenate([v[:-1],v[:-1],v]); out[k]=PchipInterpolator(t3,v3)(T)
        else: out[k]=PchipInterpolator(t,v)(T)
    return out
class Solver:
    def __init__(s,rig,weapon=1.,bowk=1.):
        s.r=rig; J=s.J=rig.J; s.A=rig.ua+rig.fa; s.L=np.linalg.norm(J['calf_l']-J['thigh_l'])+np.linalg.norm(J['foot_l']-J['calf_l']); s.sc=(J['uparm_l']+J['uparm_r'])/2; s.wk=weapon; s.pos=np.array([J[b] for b in BONES]); s.off=np.array([s.pos[i]-(s.pos[PAR[i]] if PAR[i]>=0 else 0) for i in range(32)]); s.Hr={k:(w,F) for k,(w,F) in rig.Hf.items()}; s.bowk=bowk
        s.last={}
    def ik(s,S,T,a,b,hint):
        d=T-S; D=np.linalg.norm(d); mx=(a+b)*.998; 
        if D>mx: T=S+d/D*mx; D=mx; d=T-S
        mn=abs(a-b)+.02
        if D<mn: d=nz(d)*mn; T=S+d; D=mn
        u=d/D; h=hint-u*(hint@u); h=nz(h); x=(a*a-b*b+D*D)/(2*D); y=np.sqrt(max(a*a-x*x,0)); return S+u*x+h*y,T
    def limb(s,rest_dir,rest_side,dr,sd):
        """rotation carrying a rest bone direction + reference side to the new ones"""
        A=np.stack([nz(rest_dir),nz(np.cross(rest_dir,rest_side)),nz(np.cross(rest_dir,np.cross(rest_dir,rest_side)))],1); B=np.stack([nz(dr),nz(np.cross(dr,sd)),nz(np.cross(dr,np.cross(dr,sd)))],1); return B@A.T
    def solve(s,p,style):
        """-> local rotations (32,3,3), translations (32,3), scales(32)"""
        J=s.J; W=[None]*32; Pw=np.zeros((32,3)); tr=s.off.copy(); sc=np.ones(32); I=np.eye(3); L=s.L; A=s.A
        def put(b,R,pos=None): i=IX[b]; W[i]=R; Pw[i]=(Pw[PAR[i]]+W[PAR[i]]@s.off[i]) if pos is None else pos
        W[0]=I; pv=Bv(p['pv'])*L; Rp=eul(*p['pr']); put('pelvis',Rp,J['pelvis']+pv); y,pi,ro=p['sp']; py,pp,pr_=p['pr']
        q=Rp
        for b,wt in(('spine1',.28),('spine2',.34),('chest',.38)): q=q@eul(y*wt,pi*wt,ro*wt); put(b,q)
        Rc=q; hy,hp,hr_=p['hd']; Rh=eul(hy,hp,hr_); Rn=Rc@limit(Rc.T@Rh,np.radians(75))[0]; a=Rc.T@Rn; ang=limit(a,np.radians(200))[0]; half=axis_half(a); put('neck',Rc@half); put('head',Rn); put('jaw',Rn@Rx(-np.radians(p['jaw'][0]*28)*-1)); 
        C0=Pw[IX['chest']]; ctr=C0+Rc@(s.sc-J['chest'])
        # weapon + right hand
        grip={}
        def arm(side,target,w,edge,hint,free=False,shield=None,up=None):
            l='_'+side; m=1 if side=='l' else -1; sh=p['shl' if side=='l' else 'shr'][0]; w0,F=s.Hr[side]; gl=F.T@(J['wpn'+l]-w0)     # grip in hand frame
            Sc=C0+Rc@(J['clav'+l]-J['chest']); S0=C0+Rc@(J['uparm'+l]-J['chest']); tgt=ctr+target
            dv=tgt-S0; el=np.clip((dv@(Rc[:,2]))/A,-1,1); fw=np.clip(-(Rc[:,1]@dv)/A,-1,1); Rcl=Rc@Ry(-m*np.radians(np.clip(el*16+sh*14,-8,24)))@Rz(-m*np.radians(np.clip(fw*12,-10,14)))   # shoulder rises and reaches
            put('clav'+l,Rcl); S=Pw[IX['clav'+l]]+Rcl@(J['uparm'+l]-J['clav'+l]); f=nz(tgt-S); Rh=None; W_=tgt
            for _ in range(5):
                # hand frame: d along forearm, t along the shaft
                ww=nz(w); d=f-ww*(f@ww)
                if np.linalg.norm(d)<.25: e_=edge if np.linalg.norm(edge)>.1 else Rc@np.array([0,-1,0.]); d=d+nz(e_-ww*(e_@ww))*.35
                d=nz(d)
                if np.linalg.norm(edge)>.1 and shield is None: e=nz(edge-ww*(edge@ww)); d=nz(d*.6+e*.6) if (d@e)>-.5 else d
                n=np.cross(ww,d); ideal=np.stack([d,n,ww],1)*np.array([1,1,1]); 
                sgn=np.sign(np.linalg.det(F)); ideal[:,1]*=sgn
                neutral=between(ideal[:,0],f)@ideal; R=limit(ideal@neutral.T,np.radians(48))[0]@neutral      # wrist limit, rest is grip slip
                Rh=R; wrist=tgt-Rh@gl; E,Wr=s.ik(S,wrist,s.r.ua,s.r.fa,Rc@Bv(hint)); f=nz(Wr-E)
            H=Rh@F.T; up_=nz(E-S); pole=nz(np.cross(up_,f)) if np.linalg.norm(np.cross(up_,f))>1e-3 else Rc@Bv(hint)
            ru,rf=J['loarm'+l]-J['uparm'+l],J['hand'+l]-J['loarm'+l]; rn=nz(np.cross(ru,rf)); 
            Ru=s.limb(ru,rn,up_,pole); Rf=s.limb(rf,rn,f,pole)
            # share the hand twist along the forearm and upper arm
            tw=Rf.T@H; ax=nz(rf); v=np.array([tw[2,1]-tw[1,2],tw[0,2]-tw[2,0],tw[1,0]-tw[0,1]]); t=np.arctan2((v@ax)/2,(np.trace(tw)-1)/2); t=np.clip(t,-2.4,2.4); Rf=Rf@axang(ax,t*.55); Ru=Ru@axang(nz(ru),np.clip(t*.12,-.4,.4))
            put('uparm'+l,Ru); put('loarm'+l,Rf); put('hand'+l,H); g=Pw[IX['hand'+l]]+H@(J['wpn'+l]-w0); return g,Rh
        def frame(w,e):
            """weapon rotation: +Z -> w, -Y -> e"""
            w=nz(w); e=nz(e-w*(e@w)); x=np.cross(-e,w); return np.stack([x,-e,w],1)
        hr=Bv(p['hr'])*A
        if style=='bow':
            nl=nz(Bv(p['wl'])); ul=Bv(p['ul']); ul=nz(ul-nl*(ul@nl)); gl,_=arm('l',Bv(p['hl'])*A,ul,nl,p['el'])
            if p['dr'][0]<.999: q=gl-nl*.17*s.bowk-ctr+nl*.02; hr=q+(hr-q)*p['dr'][0]
        wr=nz(Bv(p['wr'])); eg=Bv(p['eg']); g,Rhand=arm('r',hr,wr,eg,p['er']); ed=eg if np.linalg.norm(eg)>.1 else Rhand[:,0]
        Rw=frame(wr,ed); i=IX['wpn_r']; W[i]=Rw; Pw[i]=g
        two=style in('twohand','pole','greatsword','club','staff','xbow','gun')
        if two and p['lh'][0]>.5:
            lg=p['lg'][0]*s.wk
            if style in('xbow','gun'): tg=g+Rw@np.array([0,-.30*s.wk,.035*s.wk]); wl=Rw@np.array([.55,-.3,.75]); 
            else: tg=g+wr*lg; wl=wr if style!='pole' or lg<0 else wr
            tg=tg+ (0 if style in('xbow','gun') else 0); gl,_=arm('l',tg-ctr,wl,np.zeros(3) if style in('xbow','gun') else ed,p['el']); W[IX['wpn_l']]=np.eye(3)@W[IX['hand_l']]; Pw[IX['wpn_l']]=gl
            err=tg-gl
            if np.linalg.norm(err)>.02 and style not in('xbow','gun'):   # left hand could not reach: slide the weapon a little towards it
                pass
        else:
            nl=nz(Bv(p['wl'])); ul=Bv(p['ul']); ul=nz(ul-nl*(ul@nl))
            if style!='bow': gl,_=arm('l',Bv(p['hl'])*A,ul,np.zeros(3),p['el'],shield=nl)
            W[IX['wpn_l']]=frame(ul,nl)@Rz(np.radians(p['tw'][0])); Pw[IX['wpn_l']]=gl
        # string / arrow
        if style=='bow':
            Rb=W[IX['wpn_l']]; gb=Pw[IX['wpn_l']]; rest=gb+Rb@np.array([0,.17*s.bowk,0]); k=p['nk'][0]; w0,F=s.Hr['r']; fing=Pw[IX['hand_r']]+W[IX['hand_r']]@(F@np.array([.125*s.r.hand,-.045*s.r.hand,.02*s.r.hand])); a=rest*(1-min(k*3,1))+fing*min(k*3,1) if k>0 else rest
            W[IX['aux']]=Rb; Pw[IX['aux']]=a; d=nz(gb+Rb@np.array([0,0,.012])-a); W[IX['prop']]=between(np.array([0,-1.,0]),d); vis=p['ar'][0]; Pw[IX['prop']]=a if vis<=1.01 else fing; sc[IX['prop']]=1. if vis>.5 else .0
            if vis>1.5: W[IX['prop']]=W[IX['hand_r']]@between(np.array([0,-1.,0]),np.array([.3,-.5,-.8]))
            sc[IX['wpn_r']]=0.
        elif style in('xbow',):
            W[IX['aux']]=Rw; Pw[IX['aux']]=g; W[IX['prop']]=Rw; Pw[IX['prop']]=g+Rw@(J['prop']-J['wpn_r']); sc[IX['prop']]=1. if p['ar'][0]>.5 else 0.
        else: 
            for b in('aux','prop'): W[IX[b]]=Rc; Pw[IX[b]]=C0+Rc@(J[b]-J['chest'])
        # legs
        for l,m,k in(('_l',1,'fl'),('_r',-1,'fr')):
            r,f_,u,yw,pt=p[k]; h=J['thigh'+l]; a0=J['foot'+l]; H=Pw[1]+Rp@(h-J['pelvis']); T=a0+Bv((r,f_,u))*L; Rf=Rz(np.radians(yw))@Rx(-np.radians(pt)); toe=0.
            if pt<0:      # heel off: pivot about the ball, toes stay flat
                ball=J['toe'+l]-a0; T=T+Rz(np.radians(yw))@ball-Rf@ball; toe=-pt if u<.12 else -pt*.5
            Kd=Rz(np.radians(yw*.7+p['pr'][0]*.3))@np.array([m*.12,-1,0.]); K,T2=s.ik(H,T,np.linalg.norm(J['calf'+l]-h),np.linalg.norm(a0-J['calf'+l]),Kd+Rp@np.array([0,-.2,0])); a,b=nz(K-H),nz(T2-K); pole=np.cross(a,b); pole=nz(pole) if np.linalg.norm(pole)>1e-3 else nz(np.cross(a,Kd)); ra,rb=J['calf'+l]-h,a0-J['calf'+l]; rn=nz(np.cross(ra,rb))
            put('thigh'+l,s.limb(ra,rn,a,pole)); put('calf'+l,s.limb(rb,rn,b,pole)); put('foot'+l,Rf); put('toe'+l,Rf@Rx(np.radians(-toe*.95)*-1 if False else -np.radians(toe*.95)))
        # cloth
        tp=[]
        for l in('_l','_r'): q_=Rp.T@W[IX['thigh'+l]]@nz(J['calf'+l]-J['thigh'+l]); tp.append(np.arctan2(-q_[1],-q_[2]))
        put('skirt_f',Rp@Rx(-np.clip(max(tp),-.1,1.5)*.82)); put('skirt_b',Rp@Rx(-np.clip(min(tp),-1.3,.9)*.80)); put('cape1',Rc); put('cape2',Rc)
        # to local
        loc=np.zeros((32,3,3)); t=np.zeros((32,3))
        for i in range(32):
            pa=PAR[i]
            if pa<0: loc[i]=W[i]; t[i]=Pw[i]
            else: loc[i]=W[pa].T@W[i]; t[i]=W[pa].T@(Pw[i]-Pw[pa])
        return loc,t,sc,W,Pw
def axis_half(R):
    a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1)); 
    if a<1e-4: return np.eye(3)
    v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]); return axang(v,a*.5)
def bake(sv,keys,stance,dur,loop=False,style='sword_shield',speed=0.,mark=None,cape=True,root=None):
    """-> dict(q (n,32,4), t (n,5,4) for pelvis,wpn_r,wpn_l,aux,prop (xyz+scale), dur, loop, marks)"""
    n=max(int(round(dur*FPS)),1)+1; tr=track(keys,stance,n,dur,loop); Q=np.zeros((n,32,4)); T=np.zeros((n,5,4)); CW=[]; SK=[]; TB=[IX[b] for b in('pelvis','wpn_r','wpn_l','aux','prop')]
    for i in range(n):
        p={k:v[i] for k,v in tr.items()}; loc,t,sc,W,Pw=sv.solve(p,style); 
        for b in range(32): Q[i,b]=quat(loc[b])
        T[i,:,:3]=t[TB]; T[i,:,3]=sc[TB]; CW.append((W[IX['chest']],Pw[IX['cape1']].copy()))
    # cape: two damped pendulums in the chest frame driven by motion and speed
    reps=3 if loop else 1; a=np.zeros(2); va=np.zeros(2); b=np.zeros(2); vb=np.zeros(2); dt=1/FPS/4; pp=[c[1] for c in CW]; sz=sv.L/.85
    for rep in range(reps):
        for i in range(n):
            R,_=CW[i]; i0,i1=(i-1)%max(n-1,1) if loop else max(i-1,0),(i+1)%max(n-1,1) if loop else min(i+1,n-1); acc=(pp[i1]-2*pp[i]+pp[i0])*FPS*FPS; vel=(pp[i1]-pp[i0])*FPS/2+np.array([0,-speed,0]); g=R.T@(np.array([0,0,-9.8])-.55*np.clip(acc,-14,14)-1.9*np.array([vel[0],vel[1],0])*min(1,1.)); rest=np.array([np.arctan2(g[1],-g[2]),np.arctan2(g[0],-g[2])])   # pitch back, sideways
            for _ in range(4): 
                va+=(60*(rest-a)-9*va)*dt/sz; a=a+va*dt; vb+=(34*(rest*1.05-b)-6*vb)*dt/sz; b=b+vb*dt; a[0]=np.clip(a[0],.02,1.35); b[0]=np.clip(b[0],-.05,1.5); a[1]=np.clip(a[1],-.5,.5); b[1]=np.clip(b[1],-.7,.7)
            Q[i,IX['cape1']]=quat(Ry(-a[1])@Rx(a[0]*.92)); d=b-a; Q[i,IX['cape2']]=quat(Ry(-d[1])@Rx(d[0]+.10*np.sin(i*.9)*min(speed,1)))
    if loop: Q[-1]=Q[0]; T[-1]=T[0]
    for i in range(1,n): s_=(Q[i]*Q[i-1]).sum(-1)<0; Q[i][s_]*=-1
    return dict(q=Q,t=T,dur=dur,loop=loop,marks=mark or {})
