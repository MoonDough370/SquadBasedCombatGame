"""Wardrobe and weapons. Gear(u) adds parts to a Unit, fitted to its rig."""
from forge import *
from anatomy import *
import mats as M
from mats import fbm,noise,mix,C
def dome(k=1.): return lambda v:np.sin(np.clip(v,0,1)*np.pi/2)
def folds(a=.0055,n=9,gather=None):
    """hanging cloth folds: displacement along the normal"""
    def d(c):
        th=c.U*2*np.pi; q=np.stack([np.cos(th)*n/6.28*1.6,np.sin(th)*n/6.28*1.6,c.W*1.3+c.seed],1); f=noise(np.ascontiguousarray(q),1.7)*.7+noise(np.ascontiguousarray(q*[2.1,2.1,1.2]+3),1.7)*.35; w=1. if gather is None else .35+.65*np.exp(-np.abs(c.W-gather)/.25); return a*(np.abs(f)*2-.5)*w
    return d
class Gear:
    def __init__(s,u): s.u=u; s.r=u.rig; s.J=u.rig.J; r=u.rig; s.k=r.tors/.517; s.W=r.sw/.198; s.g=r.girth; s.ka=r.ua/.29; s.kl=np.linalg.norm(s.J['calf_l']-s.J['thigh_l'])/.432; s.h=r.headh/.24
    # ------------------------------------------------------------ torso envelope
    def yc(s,z):
        J=s.J; return np.interp(z,[J['pelvis'][2],J['spine2'][2],J['chest'][2],J['uparm_l'][2]+.06*s.k],[.015,J['spine2'][1],J['chest'][1],J['uparm_l'][1]])
    def env(s,t0=-.10,t1=1.13,off=0.,ridge=0.,waist=1.,belly=0.,flare=0.,n=2.35,top=True,chestk=1.):
        """body envelope from t0 (hips) to t1 (neck base)"""
        r=s.r; W,g=s.W,s.g; R=[]
        for t,w,f,b,e in((-.30,.158,.112,.112,2.2),(-.12,.156,.110,.112,2.3),(.04,.146,.104,.104,2.4),(.22,.131*waist,.100,.090,2.4),(.40,.139*waist,.106,.092,2.4),(.60,.158,.118*chestk,.106,2.45),(.78,.171,.124*chestk,.112,2.5),(.93,.172,.110,.108,2.5),(1.02,.158,.088,.092,2.4),(1.085,.112,.072,.080,2.2),(1.13,.082,.066,.074,2.),(1.20,.066,.060,.066,2.)):
            z=r.leg+r.tors*t; bl=belly*np.exp(-((t-.33)/.26)**2); R.append((z,(w*W**(.75 if t<.5 else .95)*g**(.25 if t<.5 else .1))+off+bl*.55+flare*max(0,.1-t),f*g**.8+off+bl+flare*max(0,.1-t),b*g**.8+off+flare*max(0,.1-t),s.yc(z),ridge*np.clip((t-.1)/.4,0,1)*np.clip((1.05-t)/.2,0,1),e))
        z0,z1=r.leg+r.tors*t0,r.leg+r.tors*t1; f=secs(*R); a,b=f.z
        return lambda u,v:f(u,(z0+(z1-z0)*np.asarray(v)-a)/(b-a))
    TW=('z',['pelvis','spine1','spine2','chest'])
    def shirt(s,mat,off=.012,t0=-.06,t1=1.135,nu=20,nv=9,px=1.,**k):
        s.u.plate('shirt',s.env(t0,t1,off,**k),nu,nv,mat,s.TW,closed=True,px=px,rim=('v1',),t=.012)
    def cuirass(s,mat,trim=M.gold,off=.026,t0=.12,t1=1.04,ridge=.020,nu=22,nv=9,px=1.35,disp=None,rivet=None,neck=True,bw=.013,**k):
        f=s.env(t0,t1,off,ridge,**k); r=s.r
        def cut(P,u,v):   # neckline and arm holes: pull the top edge down at the front
            a=np.abs(np.asarray(u)-.5)*2; d=np.where(a<.22,(1-(a/.22)**2),0)*.05*s.k; P=P.copy(); P[...,2]-=d*np.clip((np.asarray(v)-.8)/.2,0,1)**2; return P
        s.u.plate('cuirass',warp(f,cut) if neck else f,nu,nv,mat,s.TW,closed=True,px=px,trim=('v0','v1'),tmat=trim,bw=bw,disp=disp,rivet=rivet,t=.006)
    def bare_torso(s,mat,m=1.,belly=0.,t0=-.08,t1=1.20,nu=22,nv=20,px=1.2):
        r=s.r; S=Sculpt(); torso(S,r,m,belly); F=S.fn(); zs=np.linspace(t0,t1,7); ax=seg_axis([V(0,s.yc(r.leg+r.tors*t)*.6 if t>.5 else .0,r.leg+r.tors*t) for t in zs],(0,-1,0)); sh=shrink(F,ax,.34*max(s.k*s.g**.5,s.W)*(1+.4*belly)); ev=s.env(t0,t1,-.004)
        def full(u,v):
            u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); P=sh(u,v); E=ev(u,v); k=ss(t0+(t1-t0)*v,.24,.05)[...,None]; c=np.stack([0*u,s.yc(P[...,2])*np.ones_like(u),P[...,2]],-1) if False else 0
            rp=np.linalg.norm(P[...,:2],axis=-1,keepdims=True); re=np.linalg.norm(E[...,:2],axis=-1,keepdims=True); return P+(E-P)*k*(re>rp*.9)
        s.u.plate('torso',full,nu,nv,mat,s.TW,closed=True,px=px,t=0,vs=np.r_[np.linspace(0,.78,12),np.linspace(.82,1,8)])
    def skirt(s,mat,length=.42,off=.014,flare=.10,nu=22,nv=6,waves=9,wave=.010,px=1.,t0=.06,split=0.,ragged=0.,stiff=1.,name='skirt',trim=(),tmat=None,n=2.2,**k):
        r=s.r; f=s.env(-.30,t0,off); z0=r.leg+r.tors*t0; L=length*r.leg/.945; seed=len(s.u.parts)
        top=lambda u:f(u,np.ones_like(u)*1.)
        def fn(u,v):
            u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); P=top(u); c=np.array([0,s.yc(z0),0]); d=P-c; d[...,2]=0; q=1-v; th=(u-.5)*2*np.pi; hip=np.sin(np.clip(q*2.2,0,1)*np.pi/2)*.022*s.g
            w=(1+.35*np.sin(th*3+1.3))*np.sin(th*waves)*wave*q**.8*1.4; R=np.linalg.norm(d,axis=-1,keepdims=True); d=d/(R+1e-9); O=c+d*(R+(hip+flare*q**1.1+w)[...,None]); zz=z0-L*q
            if ragged: zz=zz+ragged*q**6*(np.sin(th*7+seed)+.7*np.sin(th*17+2)+.5*np.sin(th*31))*.5
            O[...,2]=zz; return O
        s.u.plate(name,fn,nu,nv,mat,('skirt',stiff),closed=True,px=px,rim=('v0',),t=.006,trim=trim,tmat=tmat,**k); return fn
    def tabard(s,mat,w=.20,length=.55,t0=.05,off=.034,back=True,px=1.2,nu=8,nv=8,front=True,point=0.,ragged=0.,wave=.008,mb=None,trim=(),tmat=None,name='loin',bw=.010,taper=0.,flare=.10):
        r=s.r; L=length*r.leg/.945; f=s.env(-.3,t0,off); zt=r.leg+r.tors*t0
        for sd in((-1,) if front else ())+((1,) if back else ()):
            def fn(u,v,sd=sd):
                u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); q=1-v; x=(u-.5)*2*w*(1-taper*q); a=np.interp(x,[-w,w],[-1,1]); th=np.arcsin(np.clip(x/(.155*s.W*s.g**.3+off),-1,1))/(2*np.pi); P=f(.5+th if sd<0 else (th*-1)%1.,np.ones_like(u)); y=P[...,1]+sd*(.036*s.g*np.sin(np.clip(q*2,0,1)*np.pi/2)+flare*q*L/.42*.9+wave*np.sin(x/w*7+sd)*q)
                z=zt-L*q*(1-point*np.abs(a)*q**2)
                if ragged: z=z+ragged*q**5*(np.sin(x*70+sd)+.6*np.sin(x*160))*.5
                return np.stack([x,y,z],-1)
            s.u.plate(name+('f' if sd<0 else 'b'),fn,nu,nv,mat if sd<0 or mb is None else mb,lambda p,sd=sd:(lambda q:{'pelvis':1-q,'skirt_f' if sd<0 else 'skirt_b':q})(np.clip((zt-p[:,2])/.10,0,1)),px=px,t=0,flip=False if sd<0 else None,ref=(0,.02,zt-L*.5),two=True,trim=trim,tmat=tmat,bw=bw)
    def surcoat(s,mat,off=.034,t0=.02,t1=1.06,px=1.2,disp=None,**k): s.u.plate('surcoat',s.env(t0,t1,off,**k),20,8,mat,s.TW,closed=True,px=px,rim=('v1',),t=.008,disp=disp or folds(gather=0.))
    def belt(s,mat=M.br_leather,t=.04,h=.050,off=.030,buckle=M.gold,px=1.6,sag=0.,style='sq',rivet=None):
        r=s.r; z=r.leg+r.tors*t; f=s.env(-.3,.4,off); q=lambda zz:(zz-(r.leg-.3*r.tors))/(.7*r.tors); H=h*s.k
        def fn(u,v): th=(np.asarray(u)-.5)*2*np.pi; zz=z+(np.asarray(v)-.5)*H-sag*np.cos(th); P=f(u,q(zz)); P=P.copy(); return P
        s.u.plate('belt',fn,20,2,mat,('mix',{'pelvis':.8,'spine1':.2}),closed=True,px=px,rim=('v0','v1'),t=.008,trim=('v0','v1'),tmat=mat,bw=.004,rivet=rivet)
        if buckle is not None:
            y=fn(np.array(.5),np.array(.5))[1]; zc=z-sag; R=H*.78
            if style=='sq': s.ring('buckle',(0,y-.008,zc),(1,0,0),(0,0,1),R*.95,R*.82,.0075*s.k,buckle,'pelvis',n=4.); s.stud('buckle2',(0,y-.004,zc),(0,-1,0),R*.42,.012,buckle,'pelvis')
            elif style=='disc': s.disc('buckle',(0,y+.002,zc),(0,-1,0),R*1.15,.020*s.k,buckle,'pelvis',pat=True)
            elif style=='skull': s.skull_orn((0,y-.012*s.k,zc),.27*s.k,'pelvis')
    def baldric(s,mat=M.br_leather,w=.045,off=.034,side=1,px=1.3,t0=.10,t1=.98):
        f=s.env(-.3,1.13,off); r=s.r
        def fn(u,v):
            th=(np.asarray(u)-.5)*2*np.pi; t=(t0+t1)/2+(t1-t0)/2*np.sin(th)*side*1.0+(np.asarray(v)-.5)*w/r.tors*1.2; return f(u,(t+.3)/1.43)
        s.u.plate('baldric',fn,24,2,mat,s.TW,closed=True,px=px,t=.006,trim=('v0','v1'),tmat=mat,bw=.003)
    def pouch(s,pos=(.16,-.06),z=.0,sz=(.036,.024,.042),mat=M.br_leather,bone='pelvis'):
        a,y=pos; z=s.r.leg+z; k=s.k; c=V(a*s.W**.7*s.g**.4,y*s.g,z-.045); L=loft([c-V(0,0,sz[2]*k),c-V(0,0,sz[2]*k*.9),c,c+V(0,0,sz[2]*k*.8),c+V(0,0,sz[2]*k)],prof((0,sz[0]*.7*k),(.2,sz[0]*k),(.7,sz[0]*k*.95),(1,sz[0]*k*.7)),prof((0,sz[1]*.6*k),(.3,sz[1]*k*1.15),(1,sz[1]*k*.6)),(1,.0,0),n=3.4)
        s.u.plate('pouch',L,8,4,mat,bone,closed=True,caps=('v0','v1'),t=0,px=1.1)
    # ------------------------------------------------------------ small ornaments
    def ring(s,name,c,x,y,a,b,r,mat,bone,n=2.,mirror=False,nu=6,nv=14,px=1.):
        c,x,y=V(*c),V(*x),V(*y)
        def fn(u,v): th=np.asarray(v)*2*np.pi; ph=np.asarray(u)*2*np.pi; e=2/n; q=c+x*(a*pw(np.cos(th),e))[...,None]+y*(b*pw(np.sin(th),e))[...,None]; d=un(q-c); z=np.cross(x,y); return q+d*(r*np.cos(ph))[...,None]+z*(r*np.sin(ph))[...,None]
        s.u.plate(name,fn,nu,nv,mat,bone,closed=True,t=0,px=px,mirror=mirror,flip=False,ref=c)
        s.fixring()
    def fixring(s):
        p=s.u.parts[-1]; P=p['P']; n=gridnormal(p['fn'],p['us'],p['vs'],P,False); cen=P[:-1].mean(0); p['flip']=bool((n*(P-cen[None])).sum(-1).mean()<0)
    def disc(s,name,c,n,r,h,mat,bone,seg=16,pat=False,mirror=False,rings=3,px=1.2,sq=2.,up=(0,0,1)):
        c,n=V(*c),nrm(V(*n)); x=nrm(np.cross(V(*up),n)) if abs(n@V(*up))<.95 else V(1,0,0); y=np.cross(n,x); e=2/sq
        fn=lambda u,v:c+x*((1-np.asarray(v))*r*pw(np.cos(np.asarray(u)*2*np.pi),e))[...,None]+y*((1-np.asarray(v))*r*pw(np.sin(np.asarray(u)*2*np.pi),e))[...,None]+n*(h*(1-(1-np.asarray(v))**2.2))[...,None]
        def d(cx): q=1-cx.W; th=cx.U*2*np.pi; return .0028*np.cos(q*17)*(q<.95)+.0022*(np.cos(th*8)>.3)*(np.abs(q-.62)<.14)
        s.u.plate(name,fn,seg,rings,mat,bone,closed=True,t=.004,rim=('v0',),px=px,mirror=mirror,ref=c-n*r*3,disp=d if pat else None)
    def stud(s,name,c,n,r,h,mat,bone,mirror=False): s.disc(name,c,n,r,h,mat,bone,seg=8,mirror=mirror,rings=2,px=.9)
    def spike(s,name,c,d,r,L,mat,bone,mirror=False,seg=7,bend=None,px=1.,n=2,rows=3):
        c,d=V(*c),nrm(V(*d)); b=V(*(bend or (0,0,0))); P=[c-d*r*.6,c+d*L*.35+b*.25,c+d*L*.7+b*.65,c+d*L+b]; s.u.plate(name,loft(P,prof((0,r),(.35,r*.72),(1,.0006)),prof((0,r),(.35,r*.72),(1,.0006)),nrm(np.cross(d,V(.3,.2,.9))),n=n),seg,rows,mat,bone,closed=True,t=0,mirror=mirror,px=px)
    def horn(s,name,pts,r0,mat,bone,mirror=False,seg=9,rows=9,flat=.8,px=1.,X=(0,0,1),twist=0.,taper=1.,p=None):
        pts=np.array(pts,float); pr=p or prof((0,r0),(.5,r0*(.72*taper)),(.85,r0*.34),(1,.0008)); s.u.plate(name,loft(curve(pts,max(rows+1,8)),pr,lambda v:pr(v)*flat,X,twist=twist),seg,rows,mat,bone,closed=True,t=0,mirror=mirror,px=px)
    def tubez(s,name,pts,r,mat,bone,seg=6,rows=None,mirror=False,closed_path=False,px=1.,flat=1.,X=(0,0,1),caps=('v0','v1'),n=2.):
        s.u.plate(name,loft(pts,r,(lambda v:r(v)*flat) if callable(r) else r*flat,X,n=n),seg,rows or max(2,len(pts)-1),mat,bone,closed=True,t=0,mirror=mirror,px=px,caps=caps)
    def skull_orn(s,c,sc,bone,mirror=False,mat=None,tris=420,rx=0,rz=0,horns=True,dirn=None):
        """a small sculpted skull as ornament"""
        S=Sculpt(); R=rot(rx=rx,rz=rz); S.xf(V(*c)-R@V(0,0,0),R,sc); head_skull(S,jaw=False); S.xf(); c=V(*c); q=.14*sc
        s.u.sculpt('skullorn',S.fn(),c-q,c+q,.0085*sc if sc<.8 else .006*sc,tris,mat or M.bone(),bone,sym=(abs(c[0])<1e-6 and rz==0),mirror=mirror,px=1.1)
    # ------------------------------------------------------------ arms
    def sleeves(s,mat,r0=.066,r1=.050,r2=.040,to=1.,nu=12,nv=9,px=1.,puff=0.,t0=-.10,cuff=None,name='sleeve',wide=0.,n=2.,disp=None):
        """tube from the shoulder down; to: 0..1 elbow =.5 wrist=1"""
        J=s.J; k=s.ka*s.g**.35; S,E,W=J['uparm_l'],J['loarm_l'],J['hand_l']; P=[S+V(-.055*s.W,0,.012*s.k),S,lerp3(S,E,.5),E,lerp3(E,W,.5),W]; ax=seg_axis(P,(0,-1,.0)); T=.12+.88*to; q=prof((0,r0*1.05),(.16,r0),(.35,r0*.88+puff*.5),(.55,r1+puff),(.78,(r1+r2)/2+puff*.6+wide*.5),(1,r2+wide))
        def fn(u,v): u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); t=(1-v)*T; c,x,y=ax(t.ravel()); th=(u.ravel()-.5)*2*np.pi; r=q(t.ravel())*k; return (c+x*(r*np.cos(th))[:,None]*1.02+y*(r*np.sin(th))[:,None]).reshape(u.shape+(3,))
        s.u.plate(name,fn,nu,nv,mat,('arm','l'),closed=True,mirror=True,px=px,rim=('v0',),t=.008,caps=('v1',),disp=disp)
    def vambrace(s,mat,trim=M.gold,t0=.18,t1=.93,r0=.054,r1=.041,px=1.3,nu=12,nv=4,disp=None,ridge=0.,flare=.0,tr=('v0','v1'),rivet=None,name='vambrace',bw=.009):
        J=s.J; k=s.ka*s.g**.35; L=Limb(J['loarm_l'],J['hand_l'],(1,-.35,.2)); rr=prof((t0,(r0+flare)*k),(t0+.18,r0*k),(t1-.05,r1*k),(t1,(r1+.003)*k)); f=L.tube(rr,t0=t0,t1=t1,ridge=ridge*k)
        s.u.plate(name,f,nu,nv,mat,'loarm_l',closed=True,mirror=True,px=px,trim=tr,tmat=trim,disp=disp,rivet=rivet,bw=bw,t=.005)
    def rerebrace(s,mat,trim=M.gold,t0=.30,t1=.80,r0=.062,r1=.056,px=1.,nu=12,nv=3,**k):
        J=s.J; q=s.ka*s.g**.35; L=Limb(J['uparm_l'],J['loarm_l'],(1,-.3,.3)); s.u.plate('rerebrace',L.tube(prof((t0,r0*q),(t1,r1*q)),t0=t0,t1=t1),nu,nv,mat,'uparm_l',closed=True,mirror=True,px=px,trim=('v0','v1'),tmat=trim,**k)
    def couter(s,mat,trim=M.gold,r=.058,px=1.,wing=.02):
        """elbow cop"""
        J=s.J; k=s.ka*s.g**.35; E=J['loarm_l']; d=nrm(J['hand_l']-J['uparm_l']); o=nrm(V(.75,.65,.1)); o=nrm(o-d*(o@d)); y=np.cross(d,o); R=r*k
        def fn(u,v): a=(np.asarray(u)-.5)*np.pi*1.25; b=(np.asarray(v)-.5)*np.pi*.92; w=1+wing/r*np.cos(b)*np.exp(-((np.abs(a)-1.5)/.5)**2); return E+(o*(R*np.cos(a)*np.cos(b)*1.08)[...,None]+y*(R*w*np.sin(a)*np.cos(b))[...,None]+d*(R*1.12*np.sin(b))[...,None])
        s.u.plate('couter',fn,8,5,mat,('mix',{'uparm_l':.45,'loarm_l':.55}),mirror=True,px=px,rim=('u0','u1','v0','v1'),trim=('u0','u1','v0','v1'),tmat=trim,bw=.007,ref=E)
    def hands(s,mat,tris=620,px=1.25,claw=False,bony=False,scale=1.,cuff=None,h=None):
        S=Sculpt(); hand(S,s.r,'l',scale,claw,bony); w,d,n,t=s.r.handframe('l'); c=w+d*.075*s.r.hand; q=.150*s.r.hand*scale
        if not bony: S.group(.02); S.rc(w-d*.05,w+d*.02,.040*s.r.hand,.042*s.r.hand,.02)
        s.u.sculpt('hand',S.fn(),c-q,c+q,h or .0052*s.r.hand/.62,tris,mat,'hand_l',mirror=True,px=px)
    def gauntcuff(s,mat,trim=M.gold,L=.10,r0=.060,r1=.040,px=1.,disp=None):
        J=s.J; k=s.r.hand/.62; w,d,n,t=s.r.handframe('l'); f=nrm(J['hand_l']-J['loarm_l']); LL=Limb(w-f*L*k,w+d*.02*k,n); s.u.plate('gcuff',LL.tube(prof((0,r0*k),(.6,r1*1.08*k),(1,r1*k)),prof((0,r0*k),(.6,r1*k),(1,r1*.86*k))),12,3,mat,('mix',{'loarm_l':.6,'hand_l':.4}),closed=True,mirror=True,px=px,trim=('v0',),tmat=trim,disp=disp)
    def bare_arms(s,mat,m=1.,nu=16,nv=16,px=1.2,claw=False,hands=True,fat=0.,h_tris=620,hand_mat=None):
        J=s.J; S=Sculpt(); arm(S,s.r,'l',m,fat,hands=False); F=S.fn(); a,b,c=J['uparm_l'],J['loarm_l'],J['hand_l']; w,d,_,_=s.r.handframe('l'); ax=seg_axis([a+V(-.05*s.W,0,.01),a,lerp3(a,b,.5),b,lerp3(b,c,.5),c+d*.012*s.r.hand],(0,-1,.0)); vs=np.r_[np.linspace(0,.42,7),np.linspace(.48,.64,4),np.linspace(.72,1,4)]
        s.u.plate('arm',lambda u,v:shrink(F,ax,.16*s.ka*m**.5*s.g**.3)(u,1-np.asarray(v)),nu,nv,mat,('arm','l',.05*s.ka),closed=True,mirror=True,px=px,t=0,vs=1-vs[::-1])
        if hands: s.hands(hand_mat or mat,tris=h_tris,claw=claw)
    # ------------------------------------------------------------ pauldrons
    def pauldron(s,style,mat,trim=M.gold,size=1.,px=1.35,mirror=True,side='l',lam=3,spikes=0,smat=None,disp=None,up=0.,bone=None,extra=None):
        J=s.J; m=1; k=s.ka*s.g**.35*size; S=J['uparm_l']+V(.004,0,up); ax=nrm(J['loarm_l']-J['uparm_l']); o=nrm(V(.80,0,.60)); o=nrm(o-ax*(o@ax)*.0); y=V(0,1,0); dn=nrm(np.cross(o,y)); dn=dn if dn[2]<0 else -dn; bone=bone or ('mix',{'clav_l':.45,'uparm_l':.55}); sm=smat or trim
        def cap(R,a1,b0,b1,sq=1.,lift=0.,pt=0.):
            def fn(u,v):
                a=(np.asarray(u)-.5)*2*a1; b=b0+(b1-b0)*(1-np.asarray(v)); r=R*(1+lift*np.asarray(1-np.asarray(v))); p=pt*np.maximum(0,1-np.abs(a)/(a1*.75))*(1-np.asarray(v))**2
                return S+o*(r*np.cos(a)*np.cos(b)*1.0)[...,None]+y*(r*sq*np.sin(a)*(.55+.45*np.cos(b)))[...,None]+dn*(r*np.sin(b)*1.05+p)[...,None]
            return fn
        if style=='round':
            s.u.plate('pauld',cap(.105*k,1.35,-1.05,.95,1.05,.03),10,6,mat,bone,mirror=mirror,px=px,rim=('v0','u0','u1','v1'),trim=('u0','u1','v0','v1'),tmat=trim,bw=.011,disp=disp,ref=S)
        elif style=='lames':
            s.u.plate('pauld',cap(.108*k,1.40,-1.05,.42,1.05),10,5,mat,bone,mirror=mirror,px=px,rim=('v0','u0','u1','v1'),trim=('u0','u1','v0','v1'),tmat=trim,bw=.011,disp=disp,ref=S)
            for i in range(lam): b=.34+.30*i; s.u.plate(f'plame{i}',cap((.104-.004*i)*k,1.25-.08*i,b,b+.42,1.03,.05),9,2,mat,('mix',{'clav_l':max(0,.35-.15*i),'uparm_l':min(1,.65+.15*i)}),mirror=mirror,px=px*.9,rim=('v0','u0','u1'),trim=('v0',),tmat=trim,bw=.008,ref=S)
        elif style=='leaf':     # elven: long overlapping leaves
            for i in range(3): s.u.plate(f'pleaf{i}',cap((.112-.007*i)*k,1.18-.16*i,-1.0+.45*i,.30+.42*i,1.0,.10,pt=.045*k),9,5,mat,('mix',{'clav_l':max(0,.5-.25*i),'uparm_l':min(1,.5+.25*i)}),mirror=mirror,px=px,rim=('v0','u0','u1'),trim=('v0','u0','u1'),tmat=trim,bw=.006,ref=S,disp=disp or (lambda c:.0022*np.exp(-(c.mu/.004)**2)+.0012*np.abs(np.sin(c.mu*160))*ss(np.abs(c.mu),.0,.03)))
        elif style=='square':   # dwarven: faceted blocky plates
            for i in range(2):
                f0=cap((.122-.012*i)*k,1.25,-.95+.75*i,.25+.62*i,1.08,.06)
                def fn(u,v,f0=f0): P=f0(u,v); d=P-S; L=np.linalg.norm(d,axis=-1,keepdims=True); q=d/L; b=(np.abs(q)**5).sum(-1,keepdims=True)**(-1/5); return S+d*(.45+.55*b*.93)
                s.u.plate(f'psq{i}',fn,10,5,mat,('mix',{'clav_l':.5-.3*i,'uparm_l':.5+.3*i}),mirror=mirror,px=px,rim=('v0','u0','u1','v1'),trim=('v0','v1','u0','u1'),tmat=trim,bw=.015,ref=S,disp=disp)
        elif style=='rag':      # crude hide flap
            s.u.plate('prag',cap(.108*k,1.3,-1.0,.95,1.05,.10),9,5,mat,bone,mirror=mirror,px=px,rim=('v0','u0','u1'),t=.008,ref=S,disp=disp)
        elif style=='crude':    # ork iron
            s.u.plate('pcr',cap(.112*k,1.32,-1.0,.55,1.05,.02),9,5,mat,bone,mirror=mirror,px=px,rim=('v0','u0','u1','v1'),trim=('v0','u0','u1'),tmat=trim,bw=.012,rivet=(('v0','u0','u1'),.007,.030,.0048),ref=S,disp=disp)
            s.u.plate('pcr2',cap(.106*k,1.15,.45,1.05,1.03,.05),8,2,mat,('mix',{'uparm_l':1}),mirror=mirror,px=px*.9,rim=('v0','u0','u1'),trim=('v0',),tmat=trim,bw=.009,ref=S)
        for i in range(spikes):
            a=(i-(spikes-1)/2)*.62; d=nrm(o*math_cos(a)+y*math_sin(a)+V(0,0,.25)); s.spike(f'psp{i}',S+o*(.100*k*math_cos(a))+y*(.100*k*math_sin(a))+V(0,0,.01),d,.015*k,(.095-.02*abs(a))*k,sm,'uparm_l' if bone is None else bone,mirror=mirror)
        if extra: extra(S,o,y,dn,k)
    def furcollar(s,mat,r=.055,drop=.05,px=1.,wide=1.,t=.93,h=.16):
        r_=s.r; f=s.env(.55,1.14,.0)
        def fn(u,v):
            th=(np.asarray(u)-.5)*2*np.pi; q=np.asarray(v)-0.; a=q*np.pi; base=f(u,(t+.10-h*(1-q)-drop*np.cos(th)*0-.55)/.59+0*th); c=np.array([0,s.J['uparm_l'][1],0]); d=base-c; d[...,2]=0; L=np.linalg.norm(d,axis=-1,keepdims=True); b=r*s.k*np.sin(np.clip(a,.02,np.pi))**.6*(1+.10*np.sin(th*9)+.07*np.sin(th*17+1)); P=base+d/L*(b*wide)[...,None]; P[...,2]+=b*.35-.05*s.k*(1-q)*np.abs(np.cos(th)); return P
        s.u.plate('furcol',fn,22,5,mat,('auto',['chest','clav_l','clav_r'],4),closed=True,px=px,t=0)
        import numpy.random as npr
    def furtufts(s,name,fn,nu,rows,L,mat,bone,seed=0,w=.030,mirror=False,px=.5):
        """real geometry tufts along a surface: leaf-like cards standing off it"""
        rg=np.random.default_rng(seed)
        for j,v0 in enumerate(rows):
            us=(np.arange(nu)+rg.uniform(0,.7,nu)+.5*(j%2))/nu
    # ------------------------------------------------------------ legs
    def trousers(s,mat,r=(.084,.069,.052,.041,.031),nu=12,nv=9,px=.8,puff=0.,t1=1.,name='trouser'):
        J=s.J; k=s.kl**.6*s.g**.5; h,kn,a=J['thigh_l'],J['calf_l'],J['foot_l']; ax=seg_axis([h+V(-.02*s.W,.0,.035*s.kl),h,lerp3(h,kn,.5),kn,lerp3(kn,a,.45),a],(0,-1,0)); q=prof((0,r[0]),(.12,r[0]),(.33,r[1]+puff*.6),(.55,r[2]+puff),(.76,r[3]+puff*.4),(1,r[4]))
        def fn(u,v): u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); t=(1-v)*t1; c,x,y=ax(t.ravel()); th=(u.ravel()-.5)*2*np.pi; rr=q(t.ravel())*k; bk=np.where(np.cos(th)<0,1+.25*np.exp(-((t.ravel()-.72)/.12)**2),1); return (c+x*(rr*np.cos(th)*bk)[:,None]+y*(rr*np.sin(th)*.98)[:,None]).reshape(u.shape+(3,))
        s.u.plate(name,fn,nu,nv,mat,('leg','l',.06*s.kl),closed=True,mirror=True,px=px,t=0)
    def bare_legs(s,mat,m=1.,nu=14,nv=12,px=.9,fat=0.):
        J=s.J; S=Sculpt(); leg(S,s.r,'l',m,fat,foot=False); F=S.fn(); h,kn,a=J['thigh_l'],J['calf_l'],J['foot_l']; ax=seg_axis([h+V(0,0,.05*s.kl),h,lerp3(h,kn,.5),kn,lerp3(kn,a,.5),a+V(0,0,-.03)],(0,-1,0)); s.u.plate('leg',lambda u,v:shrink(F,ax,.20*s.kl*m**.5)(u,1-np.asarray(v)),nu,nv,mat,('leg','l',.06*s.kl),closed=True,mirror=True,px=px,t=0)
    def bare_feet(s,mat,tris=520,px=.8,toes=True):
        S=Sculpt(); leg(S,s.r,'l',1.,0.,foot=True,toes=toes); a,t=s.J['foot_l'],s.J['toeend_l']; f=s.r.foot; lo=np.minimum(a,t)-V(.08*f,.035*f,.06*f); hi=np.maximum(a,t)+V(.08*f,.075*f,.02); lo[2]=-.01; s.u.sculpt('foot',S.fn(),lo,hi,.0062*f,tris,mat,('foot','l'),mirror=True,px=px,clip=None)
    def boots(s,mat,h=.62,r=.056,cuff=None,px=1.,point=0.,tris=420,sole=M.dk_leather,armor=None,disp=None,wide=1.,cuffmat=None,trim=()):
        """shaft (t from the ankle upwards 0..1 of the calf) + sculpted foot"""
        J=s.J; k=s.kl**.6*s.g**.45; kn,a,t,e=J['calf_l'],J['foot_l'],J['toe_l'],J['toeend_l']; f=s.r.foot
        L=Limb(a+V(0,.004,-.01),kn,(0,-1,0)); q=prof((0,.041*wide),(.25,.043),(.6,r),(1,r*1.03)); s.u.plate('bootshaft',L.tube(lambda t_:q(t_)*k,lambda t_:q(t_)*k*.98,lambda t_:q(t_)*k*1.14,t0=0,t1=h),12,5,mat,'calf_l',closed=True,mirror=True,px=px,rim=('v1',),t=.008,disp=disp,trim=trim,bw=.010,tmat=cuffmat or mat)
        S=Sculpt(); S.group(.02*f); z=V(0,0,1); S.rc(a+V(0,.030*f,-.052*f),a+V(0,-.01*f,-.030*f),.041*f*wide,.043*f*wide,.02*f); S.rc(a+V(0,0,-.02),a+V(0,.004,.03),.044*f,.043*k,.02); S.rc(a+V(0,-.02*f,-.028*f),t+V(0,0,.014*f),.040*f*wide,.038*f*wide,.025*f); S.rc(t+V(0,0,.012*f),e+V(0,-.004*f,.008*f+point*.25),.037*f*wide,.027*f,.02*f)
        if point>0: S.rc(e+V(0,0,.008*f),e+V(0,-point,.012+point*.5),.020*f,.004*f,.02)
        S.group(.004,SUB); S.box((a[0],a[1]-.1,-.05),(.3,.6,.05),.004)
        lo=np.minimum(a,e)-V(.085*f*wide,.045*f+point,0); hi=np.maximum(a,e)+V(.075*f*wide,.09*f,.035); lo[2]=-.012
        sm=sole
        def bm(c): r_=(armor or mat)(c); k_=ss(c.P[:,2],.020*f,.014*f); return mix(r_,sm(c),k_)
        s.u.sculpt('boot',S.fn(),lo,hi,.0062*f,tris,bm,('foot','l'),mirror=True,px=px*.95)
        if cuff: s.u.plate('bootcuff',L.tube(prof((h-.16,r*k*1.18),(h-.05,r*k*1.34),(h+.05,r*k*1.12)),t0=h-.16,t1=h+.05),14,4,cuff,'calf_l',closed=True,mirror=True,px=px,t=0)
    def greave(s,mat,trim=M.gold,t0=.10,t1=.90,r=.060,ridge=.008,px=1.2,disp=None,open_=0.,rivet=None,nu=12,nv=5):
        J=s.J; k=s.kl**.6*s.g**.45; L=Limb(J['foot_l'],J['calf_l'],(0,-1,0)); q=prof((0,.050),(.25,.049),(.62,r),(1,r*.96)); f=L.tube(lambda t:q(t)*k,lambda t:q(t)*k*1.05,lambda t:q(t)*k*1.18,t0=t0,t1=t1,ridge=ridge)
        if open_: s.u.plate('greave',arc(f,-open_,open_),nu-2,nv,mat,'calf_l',mirror=True,px=px,rim=('v0','v1','u0','u1'),trim=('v0','v1','u0','u1'),tmat=trim,disp=disp,rivet=rivet,ref=L.A+L.w*L.L*.5)
        else: s.u.plate('greave',f,nu,nv,mat,'calf_l',closed=True,mirror=True,px=px,trim=('v0','v1'),tmat=trim,disp=disp,rivet=rivet)
    def knee(s,mat,trim=M.gold,r=.066,px=1.,wing=.0,disp=None,spike=0,pt=.3):
        J=s.J; k=s.kl**.6*s.g**.45; K=J['calf_l']+V(0,-.010,0); d=nrm(J['foot_l']-J['thigh_l']); o=V(0,-1,0); o=nrm(o-d*(o@d)); y=np.cross(d,o); R=r*k
        def fn(u,v): a=(np.asarray(u)-.5)*np.pi*1.12; b=(np.asarray(v)-.5)*np.pi*.95; w=1+wing/r*np.cos(b)**2*ss(np.abs(a),.9,1.7); return K+o*(R*(np.cos(a)*np.cos(b)*(1.03)+pt*.35*np.exp(-(a/.35)**2)*np.cos(b)))[...,None]+y*(R*w*np.sin(a)*np.cos(b)**.7)[...,None]+d*(R*1.22*np.sin(b))[...,None]
        s.u.plate('knee',fn,9,5,mat,('mix',{'thigh_l':.45,'calf_l':.55}),mirror=True,px=px,rim=('u0','u1','v0','v1'),trim=('u0','u1','v0','v1'),tmat=trim,bw=.008,ref=K+V(0,.05,0),disp=disp)
        if spike: s.spike('knsp',K+o*R,(0,-1,.25),.013*k,spike,trim,('mix',{'thigh_l':.45,'calf_l':.55}),mirror=True)
    def cuisse(s,mat,trim=M.gold,t0=.22,t1=.86,r0=.094,r1=.070,px=1.,ridge=.005,disp=None,ang=125):
        J=s.J; k=s.kl**.6*s.g**.5; L=Limb(J['thigh_l'],J['calf_l'],(.25,-1,0)); q=prof((t0,r0),(t1,r1)); f=L.tube(lambda t:q(t)*k,t0=t0,t1=t1,ridge=ridge); s.u.plate('cuisse',arc(f,-ang,ang),12,4,mat,'thigh_l',mirror=True,px=px,rim=('v0','v1','u0','u1'),trim=('v0','v1','u0','u1'),tmat=trim,disp=disp,ref=L.A+L.w*L.L*.5)
    def tasset(s,mat,trim=M.gold,n=3,L=.24,a0=28,a1=118,off=.040,px=1.1,bw=.009,disp=None,flare=.05,curve_=0.,rivet=None):
        """hip plates: overlapping lames each side"""
        r=s.r; f=s.env(-.3,.2,off); z0=r.leg+.03*r.tors; LL=L*r.leg/.945
        for i in range(n):
            za=z0-LL*(i/n)*1.0; zb=z0-LL*((i+1)/n+.10)
            def fn(u,v,za=za,zb=zb,i=i):
                u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); th=np.radians(a0+(a1-a0)*u); b=f(.5+th/(2*np.pi),np.full(u.shape,.42)); z=zb+(za-zb)*v; c=np.array([0,.015,0]); d=b-c; d[...,2]=0; q=(z0-z)/LL; P=c+d*(1+flare/ .16*(q)*1.0+.012*i+.05*(1-v)*.35)[...,None]; P[...,2]=z-curve_*(np.abs(u-.5)*2)**2; return P
            s.u.plate(f'tas{i}',fn,8,2,mat,lambda p:(lambda q:{'pelvis':1-q*.62,'thigh_l':q*.62})(np.clip((z0-p[:,2])/.16,0,1)),mirror=True,px=px,rim=('v0','u0','u1'),trim=('v0','u0','u1'),tmat=trim,bw=bw,disp=disp,ref=(0,.02,z0-LL/2),rivet=rivet)
    def fauld(s,mat,trim=M.gold,n=3,L=.15,off=.030,flare=.035,px=1.1,t0=.14):
        r=s.r; f=s.env(-.30,.4,off); 
        for i in range(n):
            za=t0-L/r.tors*(i/n); zb=t0-L/r.tors*((i+1)/n+.12/n*3); fl=flare*(i+.5)/n
            def fn(u,v,za=za,zb=zb,fl=fl,i=i): v=np.asarray(v); t=zb+(za-zb)*v; P=f(u,(t+.3)/.7).copy(); c=np.array([0,.015,0]); d=P-c; d[...,2]=0; L_=np.linalg.norm(d,axis=-1,keepdims=True); return P+d/L_*(fl+.006*(1-v)+.002*i)[...,None]
            s.u.plate(f'fauld{i}',fn,18,2,mat,('mix',{'pelvis':1.}),closed=True,px=px,trim=('v0',),tmat=trim,bw=.008)
    # ------------------------------------------------------------ cape
    def cape(s,mat,L=1.05,w0=.17,w1=.42,px=.9,nu=10,nv=10,waves=4,wave=.030,ragged=0.,off=.055,two=True,hem=None,curl=0.):
        J=s.J; W=s.W; z0=J['uparm_l'][2]+.055*s.k; yb=s.yc(z0)+.085*s.g**.8; LL=L*(z0/1.50)
        def fn(u,v):
            u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); q=1-v; a=(u-.5)*2; w=(w0+(w1-w0)*q**.8)*W; x=a*w; sh=np.exp(-(q/.16)**2); y=yb+off*s.g*(1-np.exp(-q*7))+.16*q*s.g+wave*q**.7*np.sin(a*np.pi*waves*.5+1.)-(.085*a*a)*W*(1-.5*q)-curl*a*a*q; z=z0-LL*q-.045*a*a*sh*W
            if ragged: z=z+ragged*q**7*(np.sin(a*11)+.7*np.sin(a*23+1)+.4*np.sin(a*41))*.5
            return np.stack([x,y,z],-1)
        s.u.plate('cape',fn,nu,nv,mat,('cape',),px=px,t=0,two=two,ref=(0,-1,1))
        s.u.parts[-1]['flip']=None
    # ------------------------------------------------------------ helmets (head-local units through X)
    def headsec(s,X,rows): rows=[(z,w*1.05+.001,f_*1.15+.005,b*1.03,y,rg*.8,n) for z,w,f_,b,y,rg,n in rows]; f=secs(*rows); return lambda u,v:X(f(u,v).reshape(-1,3)).reshape(np.broadcast(np.asarray(u),np.asarray(v)).shape+(3,))
    def helm(s,style,X,mat,trim=M.gold,px=1.6,crest=None,k=1.,disp=None,lining=M.dk_leather,plume=None):
        """X maps head-local human units to world"""
        u=s.u; sk=lambda o:[(.128+o,.004,.004,.004,.022,0,2),(.120+o,.035,.045,.045,.022,0,2),(.104+o,.057,.072,.070,.020,0,2),(.080+o,.075,.090,.088,.019,0,2),(.045,.0865,.104,.100,.018,0,2.1),(.010,.0895,.107,.102,.018,0,2.1)]
        def low(z,w,f,b,y=.018,rg=0,n=2.1): return (z,w,f,b,y,rg,n)
        up=(0,0,1)
        if style=='nasal':      # conical norman helm
            R=[(.150,.004,.004,.004,.020,0,2),(.132,.028,.036,.036,.020,0,2),(.100,.057,.074,.070,.019,0,2),(.062,.0785,.097,.092,.018,0,2),(.030,.0875,.107,.101,.018,0,2.05),(.012,.0885,.108,.102,.018,0,2.05)]; f=s.headsec(X,R); u.plate('helm',f,18,7,mat,'head',closed=True,px=px,trim=('v0',),tmat=trim,bw=.014,rivet=(('v0',),.007,.026,.0030),disp=disp)
            s.nasal(X,mat,trim); s.aventail(X)
        elif style=='kettle':
            R=[(.128,.004,.004,.004,.020,0,2),(.120,.036,.044,.044,.020,0,2),(.098,.062,.078,.074,.019,0,2),(.060,.083,.100,.096,.018,0,2.05),(.034,.0875,.105,.100,.018,0,2.05),(.028,.092,.110,.105,.018,0,2.05),(.006,.140,.160,.152,.018,0,2.),(-.002,.150,.172,.162,.018,0,2.)]; u.plate('helm',s.headsec(X,R),20,9,mat,'head',closed=True,px=px,trim=('v0',),tmat=trim,bw=.008,disp=disp or (lambda c:.0025*np.exp(-(np.abs(((c.U*4)%1)-.5)*c.Lu/4/.006)**2))); s.aventail(X)
        elif style=='great':    # flat topped great helm with cross
            R=[(.128,.004,.004,.004,.012,0,2),(.126,.058,.070,.070,.012,0,2),(.112,.076,.090,.090,.012,0,2),(.040,.0905,.110,.104,.012,.004,2.1),(-.060,.0935,.118,.106,.010,.010,2.1),(-.120,.086,.106,.098,.010,.012,2.1)]
            def face(c):
                L=X.inv(c.P); fr=L[:,1]<0; h=((np.abs(L[:,2]-.004)<.0055)&(np.abs(L[:,0])<.066)&(np.abs(L[:,0])>.008)&fr); b=(fr&(((np.abs(L[:,2]-.004)<.017)&(np.abs(L[:,0])<.080))|((np.abs(L[:,0])<.012)&(L[:,2]<.09)))); holes=fr&(L[:,2]<-.035)&(L[:,2]>-.095)&(np.abs(L[:,0])>.022)&(np.abs(L[:,0])<.060)&(np.hypot((L[:,0]/.012)%1-.5,(L[:,2]/.012)%1-.5)<.24); return h|holes,b
            def fm(c): r=mat(c); h,b=face(c); r=mix(r,trim(c),b*1.); h=h*1.; r['col']=r['col']*(1-.97*h)[:,None]; r['metal']=r['metal']*(1-h); r['rough']=r['rough']*(1-h)+h; r['h']=r['h']+.0020*b-.004*h; return r
            u.plate('helm',s.headsec(X,R),20,8,fm,'head',closed=True,px=px*1.15,trim=('v0',),tmat=trim,bw=.010)
        elif style in('barbute','sallet','wight','corinth'):
            pt={'barbute':0,'sallet':0,'wight':.0,'corinth':0}[style]
            R=[(.134,.004,.004,.004,.026,0,2),(.126,.032,.044,.044,.026,.004,2),(.104,.060,.076,.076,.024,.008,2),(.070,.081,.099,.096,.020,.010,2),(.020,.0915,.113,.104,.018,.010,2.05),(-.040,.0920,.116,.106,.016,.010,2.1),(-.100,.086,.112,.112,.014,.010,2.1),(-.128,.090,.112,.128,.014,.008,2.1)]
            def face(c):
                L=X.inv(c.P); fr=L[:,1]<-.02; x,z=np.abs(L[:,0]),L[:,2]; e=np.hypot((x-.034)/.026,(z-.002-.18*(x-.034)*(1 if style!='wight' else 1.6))/.0125)-1; t=np.maximum((x-(.0105+.10*np.clip(-z-.02,0,1))),z+.006); t=np.where(z<-.125,1,t); d=np.where(fr,np.minimum(e*.012,t),1.); return d
            def fm(c): r=mat(c); d=face(c); h=ss(d,.0012,-.0008); rim_=np.exp(-((d-.0055)/.0032)**2); r=mix(r,trim(c),np.clip(rim_*1.2,0,1)); r['h']=r['h']+.0020*rim_-.006*h; r['col']=r['col']*(1-.975*h)[:,None]; r['metal']=r['metal']*(1-h); r['rough']=r['rough']*(1-h)+h; r['grime']=np.clip(r.get('grime',0)+.5*np.exp(-((d-.0105)/.003)**2),0,1); return r
            u.plate('helm',s.headsec(X,R),20,9,fm,'head',closed=True,px=px*1.2,trim=('v0',),tmat=trim,bw=.009,disp=disp)
        elif style=='cap':      # open iron/leather skullcap with brow band and cheek plates
            R=sk(.004); u.plate('helm',s.headsec(X,R),18,6,mat,'head',closed=True,px=px,trim=('v0',),tmat=trim,bw=.016,rivet=(('v0',),.008,.024,.0032),disp=disp)
        elif style=='dwarf':    # heavy ridged helm with brow mask
            R=[(.140,.006,.008,.008,.020,0,2.4),(.130,.046,.056,.056,.020,.004,2.6),(.105,.072,.088,.086,.020,.006,2.7),(.062,.090,.110,.104,.018,.006,2.6),(.022,.0945,.116,.108,.018,.006,2.5),(.004,.0955,.118,.110,.018,.006,2.5)]; u.plate('helm',s.headsec(X,R),20,7,mat,'head',closed=True,px=px,trim=('v0',),tmat=trim,bw=.020,disp=disp,rivet=(('v0',),.010,.030,.0040)); s.nasal(X,trim,trim,w=.015,L=.058); s.cheeks(X,mat,trim); s.aventail(X)
            u.plate('ridge',lambda a,v:X(np.stack([(np.asarray(a)-.5)*.024*np.ones_like(v),.020-.128*np.cos(np.asarray(v)*np.pi*.94+.03)*(1-.05*np.abs(np.asarray(a)-.5)),.020+.128*np.sin(np.asarray(v)*np.pi*.94+.03)],-1).reshape(-1,3)).reshape(np.broadcast(a,v).shape+(3,)),2,12,trim,'head',px=1.,t=.010,rim=('u0','u1','v0','v1'),ref=X((0,.02,.02)))
        elif style=='elf':      # tall swept helm with wings
            R=[(.196,.003,.003,.003,.062,0,2),(.170,.022,.030,.026,.050,.003,2),(.130,.050,.064,.060,.034,.006,2),(.085,.074,.092,.088,.022,.008,2),(.040,.0865,.106,.100,.018,.008,2),(.012,.0890,.109,.103,.018,.008,2)]; u.plate('helm',s.headsec(X,R),18,8,mat,'head',closed=True,px=px,trim=('v0',),tmat=trim,bw=.012,disp=disp or (lambda c:.0016*np.abs(np.sin(c.U*np.pi*18))*ss(c.W,1,.2))); s.nasal(X,trim,trim,w=.009,L=.050,pt=1); s.cheeks(X,mat,trim,long=1)
            for i,(L,a) in enumerate(((.150,.85),(.120,.45),(.085,.10))):
                def fn(uu,v,L=L,a=a,i=i): uu,v=np.broadcast_arrays(np.asarray(uu,float),np.asarray(v,float)); w=.026*np.sin(np.clip(v*.92+.10,0,1)*np.pi)**.7*(1-.25*v); d=np.array([.10,np.cos(a),np.sin(a)]); q=np.array([0,-np.sin(a),np.cos(a)]); return X((np.array([.092,-.030+.012*i,.035-.012*i])+d*(L*v)[...,None]+q*((uu-.5)*2*w+.02*v*v)[...,None]+np.array([1,0,0])*(.012*np.sin(v*2.2)+.004*(1-(uu*2-1)**2))[...,None]).reshape(-1,3)).reshape(uu.shape+(3,))
                u.plate(f'wing{i}',fn,3,6,trim,'head',mirror=True,px=1.1,t=.0015,two=True,rim=(),flip=False,ref=X((-.5,0,.05)),disp=lambda c:.0016*np.cos((c.W*7+np.abs(c.U-.5)*3)*2*np.pi)); u.parts[-1]['flip']=None
        elif style=='ork':      # spiked iron half helm with cheek guards and nose bar
            R=[(.150,.006,.006,.006,.030,0,2),(.140,.050,.060,.060,.030,0,2),(.112,.084,.100,.098,.030,0,2),(.070,.107,.130,.122,.030,0,2),(.044,.1135,.139,.130,.030,0,2.05),(.034,.1145,.141,.131,.030,0,2.05)]; u.plate('helm',s.headsec(X,R),18,7,mat,'head',closed=True,px=px*.85,trim=('v0',),tmat=trim,bw=.018,rivet=(('v0',),.009,.034,.0048),disp=disp or (lambda c:.004*np.exp(-(np.abs(((c.U*4)%1)-.5)*c.Lu/4/.009)**2)))
        elif style=='goblin':
            R=[(.118,.006,.006,.006,.024,0,2),(.112,.040,.050,.050,.024,0,2),(.092,.068,.078,.080,.022,0,2),(.060,.0885,.102,.100,.020,0,2),(.044,.0915,.106,.103,.020,0,2)]; u.plate('helm',s.headsec(X,R),16,6,mat,'head',closed=True,px=px*.9,trim=('v0',),tmat=trim,bw=.012,disp=disp)
        if lining is not None and style in('nasal','kettle','cap','dwarf','elf','ork','goblin'): pass
        if crest=='plume': s.plume(X,plume)
        elif crest=='fin': 
            u.plate('fin',lambda a,v:X(np.stack([(np.asarray(a)-.5)*.010*np.ones_like(v),.022-(.100+.050*np.sin(np.asarray(v)*np.pi)*np.sin(np.asarray(a)*0+1.57))*np.cos(np.asarray(v)*np.pi*.9+.15),.026+(.100+.050*np.sin(np.asarray(v)*np.pi))*np.sin(np.asarray(v)*np.pi*.9+.15)],-1).reshape(-1,3)).reshape(np.broadcast(a,v).shape+(3,)),1,12,trim,'head',px=1.,t=.045,rim=('u0','u1'),ref=X((0,.02,.02)))
    def nasal(s,X,mat,trim,w=.0105,L=.062,pt=0):
        fn=lambda a,v:X(np.stack([(np.asarray(a)-.5)*2*w*(1+.5*(1-np.asarray(v))*(1-pt)-pt*.6*(1-np.asarray(v))),-.114-.022*np.sin(np.clip(1-np.asarray(v),0,1)*np.pi*.62)+.010*(np.abs(np.asarray(a)-.5)*2)**2,.024-L*(1-np.asarray(v))],-1).reshape(-1,3)).reshape(np.broadcast(a,v).shape+(3,)); s.u.plate('nasal',fn,3,4,mat,'head',px=1.2,t=.004,rim=('u0','u1','v0'),trim=('u0','u1','v0') if mat is not trim else (),tmat=trim,bw=.0035,ref=X((0,0,0)))
    def cheeks(s,X,mat,trim,long=0):
        def fn(a,v): a,v=np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float)); q=1-v; th=np.radians(38+62*a+ (10+14*long)*q*(a-.6)); w=1-.42*q*np.abs(a-.45)*0; r=np.stack([np.sin(th)*(.0925-.012*q),.012-np.cos(th)*(.110-.010*q),.014-(.108+.030*long)*q*(1-.55*(np.abs(a-.35)/.65)**2*q)],-1); return X(r.reshape(-1,3)).reshape(a.shape+(3,))
        s.u.plate('cheek',fn,5,5,mat,'head',mirror=True,px=1.3,t=.003,rim=('u0','u1','v0'),trim=('u0','u1','v0'),tmat=trim,bw=.006,ref=X((0,0,-.04)))
    def aventail(s,X,mat=None,L=.115,r=.105,front=True,px=1.):
        """mail curtain from the helmet to the shoulders"""
        J=s.J; mat=mat or M.mail(); a=X((0,.018,.012)); zc=a[2]; b=J['neck'][2]-.028; W=s.W
        def fn(u,v):
            u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); th=(u-.5)*2*np.pi; q=1-v; op=ss(np.abs(th),.75,.55)*ss(q,.62,.30); S,Cc=np.sin(th),np.cos(th); w=.0885*X.s*(1-q)+(.098+.050*q)*W**.6*q; d=.104*X.s*(1-q)+(.100+.012*q)*s.g**.6*q; y=a[1]*(1-q)+(s.yc(b)-.0)*q; z=zc+(b-zc)*q; w=w*(1-.10*np.sin(q*np.pi)); d=d*(1-.05*np.sin(q*np.pi)); P=np.stack([w*S,y-d*Cc,z],-1); P[...,1]+=op*.075*X.s*0; return P
        s.u.plate('aventail',arc(fn,38,322) if front else fn,18,5,mat,('auto',['head','neck','chest'],3),closed=not front,px=px,t=.005,rim=('v0','u0','u1') if front else ('v0',),ref=(0,s.yc(b),(zc+b)/2))
    def coif(s,X,mat=None,px=1.1):
        mat=mat or M.mail(); R=[(.124,.004,.004,.004,.022,0,2),(.114,.036,.046,.046,.022,0,2),(.092,.062,.078,.074,.020,0,2),(.050,.0815,.099,.096,.018,0,2),(.0,.0845,.102,.099,.018,0,2)]; s.u.plate('coif',arc(s.headsec(X,R),-180,180),16,6,mat,'head',closed=True,px=px,t=.004,rim=('v0',)); s.aventail(X,mat,px=px)
    def hood(s,X,mat,px=1.1,point=.05,open_=52,drop=1.,mantle=.16):
        """cloth hood with a mantle over the shoulders"""
        J=s.J; W=s.W; b=J['uparm_l'][2]-.02; yc=s.yc(b)
        def fn(u,v):
            u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); a=(u-.5)*2; th=np.radians(180+a*(180-open_*(1-ss(v,.52,.30)*.75)*(1-ss(v,.60,.82)*.92))); q=v
            t=np.interp(q,[0,.18,.34,.55,.8,1.],[0,1,2,3,4,5]); f=lambda *k:PchipInterpolator(np.arange(6),k)(t); w=f(.215*W,.170*W,.074*W**.4,.0985*X.s,.075*X.s,.006); d=f(.150*s.g**.6,.128*s.g**.6,.090,.118*X.s,.086*X.s,.006); z=f(b-mantle*.55*s.k,b+.045*s.k,J['neck'][2]+.028,X((0,0,.02))[2],X((0,0,.108))[2],X((0,0,.140))[2]); y=f(yc,yc,s.yc(b)+.004,X((0,.024,0))[1],X((0,.030+point*.5,0))[1],X((0,.040+point,0))[1])
            fold=.006*np.sin(th*7+1)*ss(v,.45,.1); return np.stack([(w+fold)*np.sin(th),y-(d+fold)*np.cos(th),z],-1)
        s.u.plate('hood',fn,18,11,mat,('auto',['head','neck','chest'],4),px=px,t=.010,rim=('u0','u1','v0'),inner=.02,ref=X((0,.02,-.05)))
    def plume(s,X,mat,L=.30,h=.10,r=.030):
        pts=[X((0,.030,.120)),X((0,.050,.120+h)),X((0,.120,.125+h)),X((0,.190,.06+h)),X((0,.225,-.06+h)),X((0,.23,-.02))]; pr=prof((0,.010),(.2,r),(.6,r*1.15),(1,.004)); s.u.plate('plume',loft(curve(pts,12),lambda v:pr(v)*.55*X.s,lambda v:pr(v)*1.25*X.s,(1,0,0)),8,10,mat,'head',closed=True,t=0,px=1.1)
    def crown(s,X,mat,n=9,h=.055,z=.040,px=1.4):
        def fn(u,v): u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); th=(u-.5)*2*np.pi; pk=np.abs(((u*n)%1)-.5)*2; H=.020+h*(1-pk)**1.15*(1+.4*(np.abs(th)<.4)); return X(np.stack([(.092+.012*v)*np.sin(th),.018-(.110+.012*v)*np.cos(th),z+H*v],-1).reshape(-1,3)).reshape(u.shape+(3,))
        s.u.plate('crown',fn,n*4,2,mat,'head',closed=True,px=px,t=.004,rim=('v0','v1'),inner=.004,trim=('v0',),tmat=mat,bw=.008)
    # ------------------------------------------------------------ heads
    def head(s,kind,mat,tris=1700,px=1.9,scale=None,pitch=0.,neck=None,clip=None,h=None,dz=0.,dy=0.,pad=(.0,.0),bump=None,ex=None,**k):
        fnm=dict(human=head_human,brute=head_brute,goblin=head_goblin,skull=head_skull,goat=head_goat)[kind]; sc=scale or s.h; nk=neck or .052*s.g**.4*s.h**.5*(1.45 if kind=='brute' else 1.12 if kind=='goat' else 1.)
        S,X=headfield(s.r,fnm,sc,pitch,dz,dy,neck=nk,trap=kind not in('skull',),**k)
        pad={'goblin':(.20,0),'brute':(.10,0),'goat':(.10,.02)}.get(kind,pad)
        if kind=='skull': S.group(.006); a,b=s.J['neck'],X((0,.03,-.03)); [S.ell(lerp3(a,b,t),(.020,.018,.010),.004) for t in np.linspace(-.1,1,7)]
        if ex: ex(S,X)
        z0=s.J['neck'][2]-.035; lo=X((-.17-pad[0],-.24-pad[1],-.17)); hi=X((.17+pad[0],.17,.16)); lo=np.array([-abs(lo[0]),lo[1],min(z0,lo[2])]); hi=np.array([abs(hi[0]),hi[1],hi[2]])
        m=mat(X) if getattr(mat,'needsX',False) else mat
        s.u.sculpt('head',S.fn(),lo,hi,h or .0036*sc,tris,m,('auto',['head','neck','chest'],6) if kind!='brute' else ('auto',['head','neck','chest'],7),sym=True,px=px,clip=clip or (lambda v:v[:,2]>z0+.004),bump=bump); s.X=X
        if kind in EYES and getattr(mat,'eye',None): s.eyes(X,kind,mat.eye,k)
        return X
    def eyes(s,X,kind,em,k):
        x,y,z,r=EYES[kind]; r=r*1.035; x=x*(1+.38*k.get('bull',0)); c=V(x,y,z)
        def fn(u,v): a=(np.asarray(u)-.5)*np.pi*1.05; b=(np.asarray(v)-.5)*np.pi*.92; return X((c+np.stack([r*np.sin(a)*np.cos(b),-r*np.cos(a)*np.cos(b),r*np.sin(b)],-1)).reshape(-1,3)).reshape(np.broadcast(a,b).shape+(3,))
        s.u.plate('eye',fn,5,4,em(X,c,r),'head',mirror=True,t=0,px=1.6,ref=X(c+V(0,.05,0)))
    def hairmesh(s,X,style,mat,px=1.3):
        u=s.u
        def cap(z_front=.055,z_back=-.05,th=.010,long=0.,vol=1.,wild=0.):
            def fn(a,v):
                a,v=np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float)); t=(a-.5)*2*np.pi; back=.5-.5*np.cos(t); zb=z_front+(z_back-long-z_front)*ss(back,.10,.55); q=1-v; ph=q*1.0; z=np.where(True,.124+th-(.124+th-zb)*q**1.15,0); r=np.clip(np.sqrt(np.clip(1-((np.minimum(np.maximum(z,-.0),.124+th)-.030)/(.0945+th))**2,0,1)),0.03,1); r=np.where(z<.03,1.,r); w=(.0745+th)*vol*r; d=(.094+th)*vol*r; lo=np.clip(-(z)/.12,0,2); w=w*(1-.12*lo+.25*long*lo); y=.022+.012*lo; wv=.0045*np.sin(t*13)*q+wild*np.sin(t*7+z*60)*q; return X(np.stack([(w+wv)*np.sin(t),y-(d+wv)*np.cos(t),z],-1).reshape(-1,3)).reshape(a.shape+(3,))
            return fn
        if style=='short': u.plate('hair',cap(.062,-.045,.008),18,7,mat,'head',closed=True,px=px,rim=('v0',),t=.008)
        elif style=='long': u.plate('hair',cap(.066,-.05,.010,.12),20,9,mat,('auto',['head','neck'],3),closed=True,px=px,rim=('v0',),t=.010)
        elif style=='elf': u.plate('hair',cap(.072,-.05,.009,.17,1.02),20,10,mat,('auto',['head','neck','chest'],3),closed=True,px=px,rim=('v0',),t=.010)
        elif style=='wild': u.plate('hair',cap(.066,-.05,.016,.10,1.05,.007),20,9,mat,('auto',['head','neck'],3),closed=True,px=px,rim=('v0',),t=.010)
    def beard(s,X,mat,L=.12,w=.052,px=1.4,braid=0,mous=True,y=0.,bulk=1.,tie=M.gold):
        def fn(a,v):
            a,v=np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float)); q=1-v; t=(a-.5)*2; th=t*1.50; ww=(.0715*(1-q)+w*q)*(1-.55*q**3); x=np.sin(th)*ww; dep=(.085*(1-q)**.6+.040*bulk)*np.cos(th*.98); yy=-.006-dep-.012*np.sin(q*np.pi)*bulk-y*q; z=-.030-.018*(1-np.abs(t))-(L+.030*(1-np.abs(t)**1.6))*q-.0*t; z=np.where(np.abs(t)>.75,z+.035*(np.abs(t)-.75)/.25*(1-q),z); w2=.0035*np.sin(t*15+q*8)*(.3+q); return X(np.stack([x*(1+w2*4),yy+w2,z],-1).reshape(-1,3)).reshape(a.shape+(3,))
        s.u.plate('beard',fn,12,7,mat,('auto',['head','jaw','chest'],3) if L>.2 else 'head',px=px,t=.02,rim=('v0','u0','u1'),ref=X((0,.05,-.05)))
        if mous:
            pts=[X((x_,y_-.004,z_)) for x_,y_,z_ in((.002,-.104,-.050),(.022,-.103,-.058),(.040,-.090,-.080),(.046,-.082,-.115))]; pr=prof((0,.0085),(.4,.0115),(1,.002)); s.u.plate('mous',loft(curve(pts,8),lambda v:pr(v)*X.s,lambda v:pr(v)*.8*X.s,(0,0,1)),6,6,mat,'head',closed=True,mirror=True,t=0,px=px)
        for i in range(braid):
            x=(i-(braid-1)/2)*.034; pts=[X((x,-.085-.035*bulk-y*.8,-.075-L*.75)),X((x*1.25,-.100-.035*bulk-y,-.10-L)),X((x*1.4,-.098-.03*bulk-y,-.155-L))]; pr=prof((0,.012),(.6,.013),(1,.007)); s.u.plate(f'braid{i}',loft(curve(pts,6),lambda v:pr(v)*(1+.16*np.sin(v*22))*X.s,lambda v:pr(v)*X.s,(1,0,0)),6,7,mat,('mix',{'head':.6,'chest':.4}),closed=True,t=0,px=1.); s.ring(f'btie{i}',pts[2]+V(0,0,.014),(1,0,0),(0,1,0),.0095*X.s,.0095*X.s,.004*X.s,tie,('mix',{'head':.6,'chest':.4}),nu=5,nv=8)
# ---------------------------------------------------------------- faces
EYES=dict(human=(.0315,-.0715,-.0005,.0128),brute=(.0465,-.094,-.001,.0245),goblin=(.0365,-.0705,.0025,.0175),goat=(.0465,-.066,.012,.0165))
def face(kind,base,iris=(.25,.36,.42),sclera=(.86,.82,.76),lip=None,brow=None,stubble=None,blush=.25,paint=None,slit=False,glowing=False,teeth=(.80,.72,.52),fur=None,**k):
    """skin with painted eyes, lips, brows, stubble in head-local space"""
    def make(X):
        ex,ey,ez,er=EYES[kind]; lp=C(*(lip or np.clip(C(*base)*[1.0,.66,.62],0,1))); base_=C(*base)
        def zone(c,o):
            L=X.inv(c.P); ax_=np.abs(L[:,0]); x,y,z=L.T; col=o['col']; n=noise(c.P,140.); fr=y<-.03
            def lay(k_,cc,r=None):
                nonlocal col; k_=np.clip(k_,0,1); col=col*(1-k_[:,None])+np.asarray(cc)*k_[:,None]
                if r is not None: o['rough']=o['rough']*(1-k_)+r*k_
            if blush:
                lay(blush*np.exp(-(((ax_-.043)/.020)**2+((z+.032)/.018)**2))*fr,base_*[1.08,.66,.60]); 
                if kind in('human','goblin'): lay(blush*1.2*np.exp(-((x/.014)**2+((z+.030)/.013)**2+((y+.110)/.014)**2)),base_*[1.05,.62,.56])
            # sockets
            lay(.42*np.exp(-(((ax_-ex)/(er*1.7))**2+((z-ez-.001)/(er*.95))**2))*fr,base_*.45)
            if kind in('human','goblin','brute'):
                if kind=='human': zl,w,h_,yy=-.0665*k.get('long',1.),.027,.0085,-.080
                elif kind=='goblin': zl,w,h_,yy=-.0675,.040,.0085,-.075
                else: zl,w,h_,yy=-.080,.070,.018,-.110
                curve_y=0; lay(.62*np.exp(-np.maximum(((np.abs(z-zl+.0015))/h_)**4,(ax_/w)**6))*(y<yy),lp,.42)
            if brow is not None:
                zz=.0265+.0012*k.get('tilt',0)*0; bz=zz+.004*np.sin(np.clip((ax_-.008)/.050,0,1)*np.pi); lay(ss(np.abs(z-bz)+.0022*n,.0050,.0022)*ss(ax_,.007,.012)*ss(ax_,.060,.046)*fr,brow,.8)
            if stubble is not None:
                sc_,amt=stubble; jaw_=ss(z,-.045,-.062)*ss(y,.02,-.01); mo=np.exp(-((z+.050)/.008)**2)*(ax_<.034)*(y<-.08); lay(amt*np.clip(np.maximum(jaw_,mo),0,1)*(.75+.5*n)*(1-np.exp(-((z+.068)/.007)**2)*(ax_<.026)),sc_)
            if paint is not None: paint(L,lay,n)
            if kind=='brute' and k.get('tusk',True):
                t=((ax_>.034)&(ax_<.072)&(y<-.146)&(z>-.092)&(z<0)&(np.hypot(ax_-.056,(y+.181)*.8)<.0145))|((ax_<.036)&(np.abs(z+.080)<.0085)&(y<-.1685)&(y>-.187)); lay(t*1.,C(*teeth)*(1-.35*ss(z,-.05,-.095))[:,None],.35)
            if kind=='goblin': t=(np.abs(z+.066)<.0045)&(ax_<.036)&(y<-.080)&(y>-.110); lay(t*.8,C(*teeth)*.8,.4)
            o['col']=col
        kk={q:v for q,v in k.items() if q not in('long','tilt','tusk')}
        if fur is not None:
            f=fur
            def m(c): o=dict(f(c)); L=X.inv(c.P); q=ss(L[:,1],-.165,-.185)*ss(L[:,2],-.095,-.085); o['col']=o['col']*(1-q[:,None])+base_*q[:,None]; o['h']=o['h']*(1-q); o['rough']=o['rough']*(1-q)+.4*q; zone(c,o); o['col']=np.clip(o['col'],0,1); return o
            return m
        return M.skin(base,zone=zone,**kk)
    def eye(X,c_,er):
        def m(c):
            L=X.inv(c.P); d=L-c_; g=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-9); gz=nrm(V(-.07,-1,-.02)); an=np.arccos(np.clip(g@gz,-1,1)); n=np.ones(len(L))
            ec=np.tile(C(*sclera),(len(L),1))*(1-.35*ss(an,.5,1.1))[:,None]*(1-.35*ss(g[:,2],.15,.5))[:,None]; ir=ss(an,.66,.58); ec=ec*(1-ir[:,None])+C(*iris)*(.50+.85*ss(an,.15,.5)-.6*ss(an,.54,.64))[:,None]*ir[:,None]; pu=ss(an,.29,.23) if not slit else ss((g[:,0]/.10)**2+(g[:,2]/.50)**2,1.1,.8); ec=ec*(1-pu[:,None]*(0 if glowing else .97)); hl=ss(np.hypot(g[:,0]-.18,g[:,2]-.24),.15,.09); ec=ec*(1-hl[:,None])+.95*hl[:,None]
            return dict(col=ec,rough=.10*n,metal=0*n,h=0*n,emis=(ir if glowing else 0*n))
        return m
    make.needsX=True; make.eye=eye; return make
import math
math_cos,math_sin=math.cos,math.sin
