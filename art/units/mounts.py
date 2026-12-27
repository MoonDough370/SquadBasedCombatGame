"""Horses, warg, great stag, war boar, dead horse. mounts.py name ..."""
import sys; sys.path.insert(0,'/home/user/SquadBasedCombatGame/art/lib')
from weapons import *
import heraldry as H, quad as Q, pickle, os
from mats import off
from quad import QX,QB,QRig,ALLQ,horse_joints
from roster import livery,crest,RED,GOLDC,TEAL,TEAL2,GRN,SILV,BLU,COP,VIO,PAL,IVO,BLK
def coat(base,points=None,sock=None,spots=None,rough=.60,blaze=None,shag=0.,under=None,top=1.2,nose=None,nR=.05):
    base=C(*base); points=C(*(points if points is not None else base*.28))
    def m(c):
        P=off(c); a=fbm(P,2.6,4); f=noise(np.ascontiguousarray(P*[260,60,110]),1.)*.6+noise(np.ascontiguousarray(P*[120,30,52]),1.)*.4; col=base*(1+.16*a+(.12+.25*shag)*f)[:,None]; z,y=c.P[:,2],c.P[:,1]; k=ss(z+.05*a,.66,.36)*.9; col=col*(1-k[:,None])+points*k[:,None]; col=col*(1-.18*ss(z,1.10,.80))[:,None]
        if sock is not None: q=ss(z+.03*f,.30,.24)*(z>.09); col=col*(1-q[:,None])+C(*sock)*q[:,None]
        h_=ss(z,.105,.090)*1.; col=col*(1-h_[:,None])+C(.13,.11,.10)*h_[:,None]
        if spots is not None: Pw=P+.045*np.stack([noise(P+7,9.),noise(P+3,9.),noise(P+1,9.)],1); s_=ss(noise(Pw+2.2,15.)+.25*noise(P+1.3,31.),.26,.36)*ss(y,-.2,.3)*ss(z,1.0,1.2); col=col*(1-s_[:,None])+C(*spots)*s_[:,None]
        if under is not None: k=ss(c.N[:,2]+.25*a,.15,-.55)*.8*ss(z,.35,.55); col=col*(1-k[:,None])+C(*under)*k[:,None]; k=ss(c.N[:,2]+.3*a+.15*f,.35,.8)*.65; col=col*(1-k[:,None])+C(*points)*k[:,None]
        if nose is not None: k=ss(np.linalg.norm(c.P-nose,axis=1),nR*1.25,nR*.9); col=col*(1-k[:,None])+C(.05,.045,.05)*k[:,None]; f=f*(1-k)
        cv=np.asarray(cavity_(c)); col=col*(1-.35*cv)[:,None]; return dict(col=np.clip(col,0,1),rough=rough+.10*f+.25*shag,metal=0*a,h=(.0012+.0026*shag)*f,grime=0*a)
    return m
def cavity_(c): return M.cavity(c)
def qbody(J,k=1.,m=1.,neckw=1.,rump=1.,belly=1.,legw=1.,deep=1.,hump=0.,paws=False):
    """field of trunk, neck and legs"""
    S=Sculpt(); s=k; e=lambda p,r,q=.05,R=None:S.ell(p,[r[0]*s*m,r[1]*s,r[2]*s],q*s,R); y=lambda b:J[b]
    S.group(.08*s); mid=(J['spine1']+J['spine2'])/2; e(mid-V(0,0,.19*s),(.285*belly,.58,.30*deep),.08); e(J['chest']-V(0,.02*s,.14*s),(.265,.36,.34*deep),.08); e(J['pelvis']-V(0,-.05*s,.09*s),(.275*rump,.36,.29),.08); e(J['spine2']+V(0,-.18*s,.05*s+hump*.5),(.10+hump*.4,.30,.12+hump),.06)
    for q in(1,-1):
        X=V(q,1,1); e(J['hum_l']*X+V(-q*.02,.10,.10)*s,(.10,.22,.28),.06,rot(rx=18)); e(J['fem_l']*X+V(q*.02,.0,-.12)*s,(.115*rump,.25,.30),.06,rot(rx=-14)); S.rc(J['rad_l']*X+V(0,.02,.05)*s,J['can_l']*X,.088*s*legw,.050*s*legw,.04*s); S.rc(J['can_l']*X+V(0,0,.05)*s,J['can_l']*X-V(0,0,.05)*s,.052*s*legw,.050*s*legw,.03*s); S.rc(J['can_l']*X,J['hoof_l']*X,.040*s*legw,.036*s*legw,.03*s)
        S.rc(J['tib_l']*X+V(0,.03,.06)*s,J['met_l']*X,.115*s*legw,.050*s*legw,.05*s); S.rc(J['met_l']*X+V(0,.035,.05)*s,J['met_l']*X-V(0,0,.05)*s,.044*s*legw,.048*s*legw,.02*s); S.rc(J['met_l']*X,J['hhoof_l']*X,.042*s*legw,.038*s*legw,.03*s)
        for h_,t_ in(('hoof_l','hooft_l'),('hhoof_l','hhooft_l')):
            a,b=J[h_]*X,J[t_]*X; S.ell(a,(.047*s*legw,.050*s*legw,.050*s*legw),.02*s); S.rc(a,lerp3(a,b,.55)+V(0,0,.03*s),.040*s*legw,.050*s*legw,.02*s)
            if not paws: S.rc(b+V(0,.02,.075)*s,b+V(0,.0,.022)*s,.050*s*legw,.064*s*legw,.012*s)
            else: S.ell(b+V(0,.03,.045)*s,(.072*s*legw,.105*s*legw,.055*s),.02*s); [S.rc(b+V(x,-.03,.045)*s,b+V(x*1.1,-.115,.030)*s,.024*s*legw,.018*s*legw,.008*s) for x in(-.045,-.015,.015,.045)]
    n1,n2,h=J['neck1'],J['neck2'],J['head']; S.rc(J['chest']+V(0,-.04,.0)*s,n1+V(0,.02,-.02)*s,.24*s*neckw,.20*s*neckw,.08*s); S.rc(n1,n2,.195*s*neckw,.140*s*neckw,.06*s); S.rc(n2,h+V(0,.02,-.03)*s,.140*s*neckw,.105*s*neckw,.05*s); S.rc(n1+V(0,.10,.10)*s,n2+V(0,.06,.06)*s,.09*s*neckw,.07*s*neckw,.05*s)
    S.group(.004,SUB); S.box((0,0,-.05),(2,3,.05),.003); return S
def qhead(J,kind,s):
    """muzzle along head->headtip"""
    S=Sculpt(); a,b=J['head'],J['headtip']; d=nrm(b-a); up=nrm(np.cross(V(1,0,0),d)); up=up if up[2]>0 else -up; L=np.linalg.norm(b-a); P=lambda x,t,u:a+d*(t*L)+up*(u*s)+V(x*s,0,0); R=np.stack([V(1,0,0),d,up],1); E=lambda p,r,q,op=ADD:S.ell(p,[r[0]*s,r[1]*L,r[2]*s],q*s,R,op)
    if kind in('horse','stag'):
        w=1. if kind=='horse' else .84; S.group(.03*s); E(P(0,.02,-.01),(.098*w,.24,.110),.03); E(P(0,.26,-.055),(.080*w,.26,.100),.04); S.rc(P(0,.22,.0),P(0,.88,-.045),.066*s*w,.048*s*w,.03*s); S.rc(P(0,.25,-.10),P(0,.84,-.092),.052*s*w,.034*s*w,.03*s); E(P(0,.92,-.052),(.056*w,.10,.050),.02); E(P(0,.86,-.108),(.038*w,.10,.024),.02)
        for q in(1,-1): E(P(q*.060*w,.18,-.075),(.032,.15,.072),.02); E(P(q*.066*w,.20,.040),(.026,.085,.022),.015)
        S.group(.010*s,SUB)
        for q in(1,-1): E(P(q*.092*w,.215,.012),(.022,.045,.018),.008,SUB); E(P(q*.044*w,.955,-.030),(.014,.030,.013),.006,SUB)
        S.group(.004*s,SUB); S.poly([P(-.060*w,.74,-.088),P(0,1.03,-.088),P(.060*w,.74,-.088)],[.003*s,.006*s,.003*s],.003)
        eyes=[(.0665*w,.215,.012,.0235)]; ear=[(.050*w,-.06,.10),(.075*w,-.10,.17),(.070*w,-.05,.25)] if kind=='horse' else [(.075,.0,.08),(.15,-.10,.12),(.23,-.14,.10)]
    elif kind=='wolf':
        S.group(.03*s); E(P(0,.05,.0),(.125,.32,.115),.03); S.rc(P(0,.30,-.020),P(0,.90,-.045),.070*s,.044*s,.03*s); S.rc(P(0,.25,-.075),P(0,.84,-.105),.058*s,.030*s,.02*s); E(P(0,.96,-.022),(.030,.06,.026),.015)
        for q in(1,-1): E(P(q*.095,.10,-.05),(.060,.24,.085),.03); E(P(q*.052,.24,.052),(.036,.10,.022),.018)
        S.group(.008*s,SUB)
        for q in(1,-1): E(P(q*.074,.27,.022),(.026,.050,.016),.006,SUB)
        S.group(.006*s,SUB); S.poly([P(-.075,.42,-.068),P(-.045,.80,-.074),P(0,.95,-.070),P(.045,.80,-.074),P(.075,.42,-.068)],[.008*s,.019*s,.008*s],.004); S.group(.002)
        for q in(1,-1):
            for t,h_ in((.86,.050),(.74,.022),(.64,.022),(.54,.020)): S.rc(P(q*.036*(1+(.86-t)),t,-.056),P(q*.037*(1+(.86-t)),t,-.056-h_),.0085*s,.001,.002)
            S.rc(P(q*.032,.80,-.100),P(q*.034,.80,-.052),.0075*s,.001,.002)
        eyes=[(.070,.250,.020,.0265)]; ear=None
        S.group(.012*s)
        for q in(1,-1): S.poly([P(q*.078,-.02,.07),P(q*.100,-.06,.125),P(q*.112,-.09,.205)],[.052*s,.036*s,.004],.01*s); S.poly([P(q*.105,.01,.07),P(q*.118,-.05,.12)],[.030*s,.018*s],.01*s)
        S.group(.010*s,SUB)
        for q in(1,-1): S.poly([P(q*.105,.03,.085),P(q*.116,-.01,.135),P(q*.117,-.06,.175)],[.026*s,.018*s,.003],.008*s)
    else:   # boar
        S.group(.04*s); E(P(0,.02,.0),(.15,.32,.165),.03); S.rc(P(0,.25,-.03),P(0,.92,-.075),.100*s,.064*s,.04*s); S.rc(P(0,.20,-.12),P(0,.78,-.135),.078*s,.036*s,.03*s); E(P(0,.98,-.070),(.068,.045,.060),.012)
        for q in(1,-1): E(P(q*.10,.12,-.08),(.065,.26,.10),.03); E(P(q*.075,.26,.062),(.040,.10,.024),.02)
        S.group(.006*s,SUB)
        for q in(1,-1): E(P(q*.026,1.03,-.066),(.013,.03,.019),.004,SUB); E(P(q*.105,.27,.030),(.022,.040,.015),.006,SUB)
        S.group(.005*s,SUB); S.poly([P(-.085,.40,-.112),P(-.05,.86,-.118),P(0,.95,-.112),P(.05,.86,-.118),P(.085,.40,-.112)],[.004*s,.008*s,.004*s],.004); S.group(.004)
        for q in(1,-1): S.poly(curve([P(q*.056,.72,-.125),P(q*.105,.80,-.105),P(q*.125,.83,-.030),P(q*.105,.78,.045)],9),[.021*s,.017*s,.010*s,.002],.006); S.poly(curve([P(q*.058,.62,-.085),P(q*.100,.66,-.070),P(q*.105,.66,-.02)],6),[.015*s,.011*s,.002],.005)
        eyes=[(.086,.268,.030,.0205)]; ear=[(.095,-.02,.11),(.145,-.10,.18),(.160,-.06,.27)]
    S.group(.012*s)
    if ear is None: return S,P,eyes
    for q in(1,-1): S.poly(curve([P(q*x,t,u) for x,t,u in ear],7),[.030*s,.026*s,.004],.010*s)
    return S,P,eyes
def saddle(g,u,J,s,cl,fit,w=.26,rug=True,hump=0.):
    sd=J['saddle']; z=sd[2]-.06*s; o=V(0,sd[1],z)
    def sheet(y0,y1,drop,off_,fl=0.,sg=1): 
        def fn(a,v): a,v=np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float)); th=(v-.5)*2; x=np.sin(np.clip(th*1.9,-1.62,1.62))*(w*s+off_); d=np.maximum(np.abs(th)-.80,0)/.20; zz=z+off_+.045*s-(1-np.cos(np.clip(np.abs(th)*1.9,0,1.62)))*.26*s-d*drop*s; return np.stack([x*(1+.05*d*fl),o[1]+y0*s+(y1-y0)*s*a+.0*x,zz],-1)
        return fn
    vs=np.r_[0,.05,.10,np.linspace(.16,.84,9),.90,.95,1]
    if rug: u.plate('rug',sheet(-.36,.40,.30,.030*s),6,1,cl,('auto',['spine1','spine2','chest'],3),px=.8,t=.008,vs=vs,trim=('u0','u1','v0','v1'),tmat=M.cloth(fit),bw=.035,rim=('u0','u1','v0','v1'),ref=o-V(0,0,.5))
    u.plate('seat',lambda a,v:sheet(-.24,.26,.20,.046*s)(a,v)+np.stack([0*np.asarray(a)*np.asarray(v),0*np.asarray(a)*np.asarray(v),.085*s*np.abs(np.asarray(a)*2-1)**2.4*np.exp(-((np.asarray(v)-.5)/.13)**2)],-1),8,1,M.br_leather,'saddle',px=.9,t=.02,vs=vs,rim=('u0','u1','v0','v1'),trim=('u0','u1'),tmat=M.dk_leather,bw=.02,ref=o-V(0,0,.5))
    stirrup(u,J,s,w)
def stirrup(u,J,s,w):
    x,y,z=w*s+.075*s,J['saddle'][1]-.06*s,J['saddle'][2]-.42*s
    u.plate('strap',lambda a,v:np.stack([x+.012*s+0*np.asarray(a)*np.asarray(v),y+(np.asarray(a)-.5)*.034*s+0*np.asarray(v),z+.16*s-(1-np.asarray(v))*.24*s+0*np.asarray(a)],-1),1,3,M.dk_leather,'saddle',mirror=True,px=.6,t=.006,rim=('u0','u1'),ref=V(0,y,z))
    c=np.array([(x+.012*s,y+.055*s*np.sin(q),z-.135*s+.060*s*np.cos(q)) for q in np.linspace(0,2*np.pi,13)[:-1]]+[(x+.012*s,y,z-.075*s)]); u.plate('stir',loft(c,.007*s,.012*s,(1,0,0)),6,12,M.steel,'saddle',closed=True,mirror=True,t=0,px=.6)
def girth(u,J,s,y,r,mat,zc,rz,w=.035,bone='spine2',name='girth'):
    u.plate(name,lambda a,v:np.stack([r*s*np.sin(np.asarray(a)*2*np.pi),y+(np.asarray(v)-.5)*w*s*2+0*np.asarray(a),zc-rz*s*np.cos(np.asarray(a)*2*np.pi)],-1),18,1,mat,bone,closed=True,px=.7,t=.006,rim=('v0','v1'))
def finish(u,kind,J,meta): u.meta=dict(meta,rest=np.array(u.rig.head_pos).tolist(),quad=1); u.build(); os.makedirs('/home/user/work/clips',exist_ok=True); pickle.dump(Q.qclips(kind,J),open(f'/home/user/work/clips/q_{u.name}.pkl','wb'))
U={}
def mount(fn): U[fn.__name__]=fn; return fn
def eyes(u,P,ey,s,iris,bone='head',glow=False):
    for x,t,q,r in ey:
        c=P(x,t,q); fn=lambda a,v:c+r*s*np.stack([np.cos((np.asarray(v)-.5)*np.pi)*np.cos(np.asarray(a)*2*np.pi),np.cos((np.asarray(v)-.5)*np.pi)*np.sin(np.asarray(a)*2*np.pi),np.sin((np.asarray(v)-.5)*np.pi)+0*np.asarray(a)],-1); u.plate('eye',fn,8,5,(lambda k:dict(col=np.tile(C(*iris),(len(k.P),1))*(.2+.8*ss(np.linalg.norm(k.P-c-V(r*s,0,0),axis=1),.012*s,.018*s))[:,None],rough=.1*np.ones(len(k.P)),metal=0*k.P[:,0],h=0*k.P[:,0])) if not glow else M.glow(iris),bone,closed=True,mirror=True,t=0,px=1.2)
def body(u,J,s,mat,tris=3600,px=.8,h=.016,**k):
    S=qbody(J,s,**k); F=S.fn(); lo=V(-.5*s,J['neck2'][1]-.45*s,-.01); hi=V(.5*s,J['tail1'][1]+.2*s,J['head'][2]+.25*s); return u.sculpt('body',F,lo,hi,h*s,tris,mat,('auto',[b for b in ALLQ if not b.startswith('tail')],7),sym=True,px=px),F
def head(u,J,s,kind,mat,tris=1500,px=1.5,iris=(.16,.09,.05),glow=False):
    S,P,ey=qhead(J,kind,s); a,b=J['head'],J['headtip']; lo=np.minimum(a,b)-.34*s; hi=np.maximum(a,b)+.34*s
    jt=J['jaw']; dj=nrm(b-a)
    u.sculpt('head',S.fn(),lo,hi,.0088*s,tris,mat,'head',sym=True,px=px); eyes(u,P,ey,s,iris,glow=glow); return P
def mane(u,J,s,mat,L=.34,w=.035,neckw=1.,px=1.,rag=0.):
    pts=curve([J['neck1']+V(0,.16,.17)*s,J['neck2']+V(0,.13*neckw,.12)*s,J['head']+V(0,.05,.10)*s,J['head']+V(0,-.10,.075)*s],16); n=np.gradient(pts,axis=0); up=un(np.cross(np.tile(V(1,0,0),(16,1)),n)); up=np.where((up[:,2]<0)[:,None],-up,up)
    def fn(a,v):
        a,v=np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float)); i=a*15; q=lambda A:np.stack([np.interp(i,np.arange(16),A[:,k]) for k in range(3)],-1); p,U_=q(pts),q(up); l=L*s*np.sin(np.clip(a*.85+.12,0,1)*np.pi)**.5*(1+.16*np.sin(a*37)+.12*np.sin(a*71)); t=1-v; nr=np.interp(a,[0,.45,.8,1],[.200,.165,.118,.085])*neckw; x=s*(.012+(nr+.022+.012*np.sin(a*23+t*3)*t)*np.sin(np.clip(t*1.25,0,1)*np.pi/2)); return p+U_*(.050*s*np.sin(np.clip(t*2.2,0,1)*np.pi)-l*t**1.5)[...,None]+np.stack([x,0*x,0*x],-1)
    u.plate('mane',fn,16,5,mat,('auto',['neck1','neck2','head'],4),px=px,t=0,two=True,ref=V(-1,-.8,1.5))
    u.plate('manet',lambda a,v:fn(a,1-.45*np.asarray(v))*V(-1,1,1),16,2,mat,('auto',['neck1','neck2','head'],4),px=px*.7,t=0,two=True,ref=V(1,-.8,1.5))
def tail(u,J,s,mat,r=.07,L=1.,px=.8):
    pts=curve([J['tail1']-V(0,.06,.0)*s,J['tail2'],J['tail3'],lerp3(J['tail3'],J['tailt'],L)],10); pr=prof((0,r*.55*s),(.25,r*s*.95),(.65,r*1.45*s),(.9,r*.9*s),(1,.008)); u.plate('tail',loft(pts,lambda v:pr(v)*(1+.12*np.sin(np.asarray(v)*31)),pr,(1,0,0)),9,9,mat,('auto',['tail1','tail2','tail3'],5),closed=True,t=0,px=px)
def capar(u,J,s,mat,z0=.62,y0=-.80,y1=1.0,w=.34,rag=0.,px=1.,trim=(GOLDC),neck=True,zk=1.):
    zt=J['spine1'][2]+.055*s
    def fn(a,v):
        a,v=np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float)); t=1-v; y=(y0+(y1-y0)*a)*s; e=np.clip(1-np.abs((a-.5)*2)**5,0,1)**.5; zt=np.interp(y/s,[-.75,-.45,-.05,.25,.55,.85],np.array([1.56,1.635,1.545,1.555,1.60,1.55])*zk)*s; g=np.clip(t/.42,0,1); dn=np.clip((t-.42)/.58,0,1); W=w*s*(.45+.55*e)+.05*s*dn; x=np.sin(g*np.pi/2)*W+.028*s*np.sin(a*44)*dn; zz=zt-.26*s*(1-np.cos(g*np.pi/2))-dn*(zt-.30*s-z0*s)*1.0
        if rag: zz=zz+rag*dn**4*(np.sin(a*61)+.7*np.sin(a*130))*.5
        return np.stack([x,y+.05*s*dn*(a-.5),zz],-1)
    u.plate('capar',fn,18,8,mat,lambda p:(lambda d,i,w4:{**{b:d[b] for b in d}})(*wcap(u.rig,p,s,zt)),mirror=True,px=px,t=0,two=True,ref=V(0,.1,J['spine1'][2]-.3*s),trim=('v0','u0','u1'),tmat=M.cloth(trim),bw=.035*s)
def wcap(r,p,s,zt):
    d={}; J=r.J
    for b in('pelvis','spine1','spine2','chest'): q=np.abs(p[:,1]-(J[b][1]+r.tails[b][1])/2); d[b]=np.exp(-(q/(.22*s))**2)
    tot=sum(d.values())+1e-9; lo=np.clip((zt-.42*s-p[:,2])/(.45*s),0,1)*.42; m=p[:,0]>0
    for b in d: d[b]=d[b]/tot*(1-lo)
    f=ss(p[:,1],.15*s,-.25*s); d['rad_l']=lo*f*m; d['tib_l']=lo*(1-f)*m; d['rad_r']=lo*f*(~m); d['tib_r']=lo*(1-f)*(~m); return d,0,0
def bridle(u,P,s,mat,fit,L=1.):
    for t,h_ in((.30,.105),(.68,.075)): u.plate(f'br{t}',(lambda t,h_:lambda a,v:P(0,t,-.045)+np.stack([np.sin(np.asarray(a)*2*np.pi)*(h_*.98)*s,0*np.asarray(a),0*np.asarray(a)],-1)+(P(0,0,1)-P(0,0,0))[None]*(np.cos(np.asarray(a)*2*np.pi)*(h_*1.06))[...,None]+(P(0,1,0)-P(0,0,0))[None]*((np.asarray(v)-.5)*.055)[...,None])(t,h_),12,1,mat,'head',closed=True,px=.7,t=.004,rim=('v0','v1'))
def armor_head(u,P,s,mat,trim):
    def fn(a,v): a,v=np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float)); th=(a-.5)*2*1.25; t=-.10+.92*(1-v); w=np.interp(t,[-.1,.15,.35,.6,.85],[.102,.112,.094,.074,.062]); h_=np.interp(t,[-.1,.15,.35,.6,.85],[.125,.115,.075,.045,.018]); q=P(0,0,0); dx,dt,du=P(1,0,0)-q,P(0,1,0)-q,P(0,0,1)-q; return q+dx*(np.sin(th)*w)[...,None]+dt*t[...,None]+du*(h_+.012-(1-np.cos(th))*.10)[...,None]
    def m(c): r=mat(c); return r
    u.plate('chamf',fn,8,8,m,'head',px=1.3,t=.006,rim=('u0','u1','v0','v1'),trim=('u0','u1','v0','v1'),tmat=trim,bw=.012,ref=P(0,.3,-.1))
def antlers(u,P,s,mat,k=1.):
    for i,(pts,r) in enumerate((([(.045,-.02,.10),(.12,-.25,.26),(.26,-.50,.42),(.34,-.50,.66),(.27,-.35,.92)],.024),([(.10,-.20,.23),(.13,.06,.36),(.12,.25,.50)],.016),([(.22,-.45,.38),(.32,-.28,.50),(.36,-.05,.64)],.015),([(.33,-.50,.60),(.46,-.42,.74),(.50,-.28,.90)],.014))):
        c=curve([P(x*k,t*k,z*k) for x,t,z in pts],12); pr=prof((0,r*s),(.6,r*.72*s),(1,.001)); u.plate(f'antl{i}',loft(c,pr,pr,(0,1,0)),6,8,mat,'head',closed=True,mirror=True,t=0,px=.8)
def mk(name,J,seed=1): r=QRig(name,J); u=Unit(name,r,1024,seed); return u,Arms.__new__(Arms)
@mount
def horse(caparison=None):
    s=1.; J=horse_joints(1.); u,g=mk('horse',J,3); ct=coat((.33,.17,.09),(.07,.05,.045),sock=(.62,.57,.50)); body(u,J,s,ct); P=head(u,J,s,'horse',ct); hr=M.hair((.075,.055,.05)); mane(u,J,s,hr); tail(u,J,s,hr); saddle(g,u,J,s,livery(IVO,1),BLK); girth(u,J,s,J['saddle'][1]+.02,.305,M.dk_leather,J['spine2'][2]-.185,.335); bridle(u,P,s,M.dk_leather,M.gold); finish(u,'horse',J,dict(saddle=J['saddle'].tolist()))
@mount
def warhorse():
    s=1.04; J=horse_joints(s); u,g=mk('warhorse',J,4); ct=coat((.14,.10,.085),(.05,.04,.04)); body(u,J,s,ct,m=1.05); P=head(u,J,s,'horse',ct); hr=M.hair((.06,.05,.05)); mane(u,J,s,hr); tail(u,J,s,hr); emb=lambda c:(GOLDC,np.maximum(H.at('ashkeep',c.P[:,1],c.P[:,2],.66*s,1.05*s,.17),H.at('ashkeep',c.P[:,1],c.P[:,2],-.52*s,1.0*s,.15)),0); capar(u,J,s,livery(RED,1,pattern=emb),z0=.58); saddle(g,u,J,s,livery(RED,1),GOLDC,rug=False,w=.30); armor_head(u,P,s,M.etched(M.steel,M.scrolls(30),gild=M.gold),M.gold); bridle(u,P,s,M.dk_leather,M.gold); finish(u,'horse',J,dict(saddle=J['saddle'].tolist()))
@mount
def wolf():
    s=.90; J=horse_joints(s,leg=.80,wid=1.0,headd=(0,-.60,-.06),nk=((0,-.58,1.42),(0,-.80,1.54),(0,-.94,1.62))); 
    for l,m in(('_l',1),('_r',-1)): J['met'+l]+=V(0,.02,-.06)*s
    J['tail2']=J['tail1']+V(0,.22,-.10)*s; J['tail3']=J['tail2']+V(0,.26,-.20)*s; J['tailt']=J['tail3']+V(0,.18,-.26)*s
    u,g=mk('wolf',J,5); d_=nrm(J['headtip']-J['head']); fr=coat((.31,.28,.26),(.10,.09,.095),rough=.75,shag=1.,under=(.60,.54,.46),nose=J['headtip']+V(0,-.02,.0),nR=.055); body(u,J,s,fr,m=.98,neckw=1.22,rump=.86,belly=.78,legw=1.28,deep=1.02,hump=.07,paws=True); P=head(u,J,s*1.25,'wolf',fr,iris=(.95,.62,.08)); mane(u,J,s,M.fur((.16,.14,.14)),L=.24,w=.05,neckw=1.22); tail(u,J,s,M.fur((.24,.22,.21)),r=.11); saddle(g,u,J,s,livery(TEAL,1),TEAL2,w=.25); girth(u,J,s,J['saddle'][1]+.02,.275,M.dk_leather,J['spine2'][2]-.17,.31); bridle(u,P,s*1.25,M.dk_leather,M.bronze); finish(u,'wolf',J,dict(saddle=J['saddle'].tolist()))
@mount
def stag():
    s=.98; J=horse_joints(s,leg=1.05,wid=.92,neck=.98,headd=(0,-.36,-.24)); J['tail2']=J['tail1']+V(0,.05,-.06); J['tail3']=J['tail2']+V(0,.03,-.07); J['tailt']=J['tail3']+V(0,.0,-.06)
    u,g=mk('stag',J,6); ct=coat((.46,.31,.18),(.20,.13,.09),spots=(.74,.66,.52)); body(u,J,s,ct,m=.90,neckw=.92,legw=.88,belly=.90); P=head(u,J,s,'stag',ct,iris=(.10,.07,.05)); antlers(u,P,s,M.horn((.74,.66,.52),(.86,.80,.68),.03,.001)); mane(u,J,s,M.fur((.40,.29,.19)),L=.15,w=.05); tail(u,J,s,M.fur((.62,.54,.42)),r=.045); saddle(g,u,J,s,livery(GRN,1),SILV); girth(u,J,s,J['saddle'][1]+.02,.275,M.green_leather,J['spine2'][2]-.17,.325); armor_head(u,P,s,M.etched(M.mithril,M.scrolls(30),gild=M.gold_pale),M.gold_pale); bridle(u,P,s,M.green_leather,M.gold_pale); finish(u,'stag',J,dict(saddle=J['saddle'].tolist()))
@mount
def boar():
    s=.90; J=horse_joints(s,leg=.62,wid=1.10,headd=(0,-.62,-.30),nk=((0,-.56,1.36),(0,-.76,1.42),(0,-.88,1.42))); J['tail2']=J['tail1']+V(0,.10,-.10)*s; J['tail3']=J['tail2']+V(0,.04,-.14)*s; J['tailt']=J['tail3']+V(0,.02,-.10)*s
    u,g=mk('boar',J,7); fr=coat((.25,.16,.10),(.12,.08,.06),rough=.75,shag=1.); body(u,J,s,fr,m=1.14,neckw=1.38,rump=1.02,belly=1.06,legw=1.10,deep=1.10,hump=.07); P=head(u,J,s*1.3,'boar',fr,iris=(.75,.25,.05)); mane(u,J,s,M.fur((.12,.085,.07)),L=.10,w=.06,neckw=1.38); tail(u,J,s,M.fur((.16,.10,.07)),r=.03); saddle(g,u,J,s,livery(BLU,1),COP,w=.33); girth(u,J,s,J['saddle'][1]+.02,.36,M.br_leather,J['spine2'][2]-.18,.36); armor_head(u,P,s*1.70,M.etched(M.steel,M.knot(22),gild=M.bronze),M.bronze); finish(u,'boar',J,dict(saddle=J['saddle'].tolist()))
@mount
def skhorse():
    s=1.; J=horse_joints(1.); u,g=mk('skhorse',J,8); bn=M.bone((.60,.58,.48),(.18,.16,.10)); S=Sculpt(); S.group(.012); T=[J['tail1'],J['pelvis']+V(0,0,.09),J['spine1']+V(0,0,.06),J['spine2']+V(0,0,.06),J['chest']+V(0,.02,.13),J['neck1']+V(0,.03,.06),J['neck2'],J['head']]; c=curve(T,40)
    for p in c: S.ell(p,(.032,.030,.034),.012); S.rc(p,p+V(0,.02,.055),.014,.007,.01)
    for i in range(10):
        y=J['chest'][1]-.16+i*.082; z=np.interp(y,[-.6,.5],[J['chest'][2]+.09,J['spine1'][2]+.05]); w=np.interp(i,[0,3,9],[.15,.24,.22]); d=np.interp(i,[0,4,9],[.44,.50,.34])
        for q in(1,-1): S.poly(curve([(q*.02,y,z),(q*w*.8,y+.02,z-.05),(q*w,y+.03,z-d*.5),(q*w*.55,y-.0,z-d*.92),(q*.03,y-.02,z-d)],12),[.014,.013,.010],.006)
    S.rc((0,-.60,1.0),(0,-.05,.92),.022,.016,.01)
    for q in(1,-1):
        X=V(q,1,1); S.ell(J['scap_l']*X+V(q*.06,-.10,-.16),(.018,.075,.19),.01,rot(rx=32)); S.ell(J['fem_l']*X+V(-q*.02,.0,.03),(.05,.17,.07),.03)
        for a,b,r0,r1 in(('hum_l','rad_l',.034,.030),('rad_l','can_l',.028,.028),('can_l','hoof_l',.026,.024),('fem_l','tib_l',.038,.036),('tib_l','met_l',.034,.026),('met_l','hhoof_l',.026,.025)): A,B=J[a]*X,J[b]*X; S.rc(A,B,r0*.72,r1*.72,.02); S.ell(A,(r0*1.25,)*3,.015); S.ell(B,(r1*1.15,)*3,.015)
        for h_,t_ in(('hoof_l','hooft_l'),('hhoof_l','hhooft_l')): a,b=J[h_]*X,J[t_]*X; S.rc(a,lerp3(a,b,.6)+V(0,0,.02),.024,.030,.01); S.rc(b+V(0,.02,.075),b+V(0,0,.022),.044,.060,.01)
    u.sculpt('bones',S.fn(),V(-.4,-1.3,-.01),V(.4,1.0,2.2),.0125,4200,bn,('auto',[b for b in ALLQ if not b.startswith('tail')],7),sym=True,px=.8)
    S=Sculpt(); a,b=J['head'],J['headtip']; d=nrm(b-a); up=nrm(np.cross(V(1,0,0),d)); up=up if up[2]>0 else -up; P=lambda x,t,q:a+d*(t*.538)+up*q+V(x,0,0); R=np.stack([V(1,0,0),d,up],1); S.group(.02); S.ell(P(0,.05,.0),(.075,.13,.075),.02,R); S.rc(P(0,.2,.01),P(0,.90,-.04),.050,.026,.02); S.ell(P(0,.94,-.05),(.032,.05,.022),.01,R)
    for q in(1,-1): S.rc(P(q*.060,.15,-.02),P(q*.030,.55,-.05),.020,.012,.02); S.rc(P(q*.055,.05,-.10),P(q*.024,.80,-.115),.022,.012,.01)
    S.rc(P(0,.80,-.115),P(0,.92,-.10),.020,.014,.01); S.group(.008,SUB)
    for q in(1,-1): S.ell(P(q*.068,.24,.018),(.030,.040,.026),.006,R); S.ell(P(q*.022,.80,-.010),(.010,.055,.012),.005,R)
    u.sculpt('head',S.fn(),np.minimum(a,b)-.2,np.maximum(a,b)+.2,.0075,1300,bn,'head',sym=True,px=1.4); eyes(u,P,[(.052,.24,.016,.016)],1.,(.35,.75,1.),glow=True)
    mane(u,J,s,M.hair((.16,.15,.17)),L=.20); tail(u,J,s,M.hair((.14,.13,.15)),r=.05); capar(u,J,s,livery(VIO,1),zk=.975,z0=.72,rag=.16,trim=PAL,w=.30); saddle(g,u,J,s,livery(VIO,1),PAL,rug=False,w=.28); armor_head(u,P,.98,M.black_iron,M.verdigris); finish(u,'skhorse',J,dict(saddle=J['saddle'].tolist()))
if __name__=='__main__':
    for n in sys.argv[1:] or list(U): U[n]()
