"""Character forge: a unit is a list of parts (parametric plates + SDF sculpts). Every part shares one texture atlas that is
baked analytically: the high detail surface is evaluated per texel, so no ray-cast baking is needed.
Blender space: Z up, front = -Y, character's left = +X, metres."""
import numpy as np, json, struct, os, subprocess, io, time
import cv2
from scipy.interpolate import PchipInterpolator
from scipy import ndimage
import sdf
from sdf import V, nrm, rot, fbm, noise, Sculpt, curve
import mats
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.abspath(HERE+'/../..'); OUT=ROOT+'/game/assets/units'; WORK='/home/user/work/units'; os.makedirs(WORK,exist_ok=True)
def ss(x,a,b): t=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return t*t*(3-2*t)
def lerp(a,b,t): return a+(b-a)*t
def prof(*kv):
    """profile through (t,value) points"""
    k=np.array(kv,float); f=PchipInterpolator(k[:,0],k[:,1]); a,b=k[0,0],k[-1,0]; return lambda t:f(np.clip(t,a,b))
def pw(x,e): return np.sign(x)*np.abs(x)**e
def un(v): return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
# ---------------------------------------------------------------- surfaces fn(u,v)->P ; u in 0..1 round, v in 0..1 along
def secs(*rows):
    """egg sections stacked in z: (z, half width, front depth, back depth, centre y, ridge, exponent). v=0 is the lowest row"""
    r=np.array(sorted(rows),float); f=PchipInterpolator(r[:,0],r[:,1:],axis=0); z0,z1=r[0,0],r[-1,0]
    def fn(u,v,off=0.):
        th=(u-.5)*2*np.pi; z=z0+(z1-z0)*np.asarray(v); k=f(z); a,fr,b,cy,rg,n=[k[...,i] for i in range(6)]; S,C=np.sin(th),np.cos(th); e=2/n
        d=np.where(C>0,fr,b)+off; w=np.abs(np.angle(np.exp(1j*th))); d=d+np.where(C>0,rg*np.maximum(0,1-w/.55)**1.5,0)
        return np.stack([(a+off)*pw(S,e),cy-d*pw(C,e),z+0*th],-1)
    fn.z=(z0,z1); return fn
def arc(fn,a0,a1,v0=0.,v1=1.):
    """part of a surface: angles in degrees from the front, positive to the character's left"""
    def g(u,v): return fn(.5+(a0+(a1-a0)*u)/360.,v0+(v1-v0)*np.asarray(v))
    return g
def warp(fn,w):
    return lambda u,v: w(fn(u,v),u,v)
def loft(C,a,b,X,n=2.,up=None,twist=0.):
    """tube with elliptical/diamond/box section along path C(v): half sizes a (along X) and b"""
    C=np.asarray(C,float); m=len(C); t=np.linspace(0,1,m)
    if m>2: d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; t=d/d[-1]
    f=PchipInterpolator(t,C,axis=0); g=f.derivative(); A=a if callable(a) else (lambda v:a+0*v); B=b if callable(b) else (lambda v:b+0*v); N=n if callable(n) else (lambda v:n+0*v); X=np.asarray(X,float)
    def fn(u,v):
        v=np.asarray(v,float); th=u*2*np.pi; c=f(v); T=un(g(np.clip(v,1e-4,1-1e-4))); x=un(X-T*(T@X)[...,None]); y=np.cross(T,x); e=2/N(v); th=th+twist*v; s,q=np.sin(th),np.cos(th)
        return c+x*(A(v)*pw(q,e))[...,None]+y*(B(v)*pw(s,e))[...,None]
    fn.path=f; return fn
class Limb:
    """frame along a limb; th=0 faces `front`. radius functions of t along the axis"""
    def __init__(s,A,B,front): s.A,s.B=V(*A),V(*B); s.L=np.linalg.norm(s.B-s.A); s.w=nrm(s.B-s.A); f=V(*front); s.f=nrm(f-s.w*(f@s.w)); s.s=np.cross(s.w,s.f)
    def tube(s,rx,rf=None,rb=None,t0=0.,t1=1.,ridge=0.,n=2.,off=(0,0)):
        c=lambda q:q if callable(q) else (lambda t:q+0*t)
        rx=c(rx); rf=c(rf) if rf is not None else rx; rb=c(rb) if rb is not None else rf
        def fn(u,v):
            t=t0+(t1-t0)*np.asarray(v,float); th=(np.asarray(u)-.5)*2*np.pi; e=2/n; C,S=pw(np.cos(th),e),pw(np.sin(th),e); w=np.abs(np.angle(np.exp(1j*th))); d=np.where(C>0,rf(t),rb(t))*C+np.where(C>0,ridge*np.maximum(0,1-w/.6)**1.4,0)+off[0]
            return s.A+s.w*(t*s.L)[...,None]+s.f*d[...,None]+s.s*(rx(t)*S+off[1])[...,None]
        return fn
def shrink(field,axis,out=.30,rad=None,it=34,lo=0.):
    """parametric tube wrapped on an SDF: axis(v) centre line with frame (x,y); marches inwards from `out`"""
    def fn(u,v):
        u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); sh=u.shape; th=(u.ravel()-.5)*2*np.pi; c,x,y=axis(v.ravel()); d=np.cos(th)[:,None]*x+np.sin(th)[:,None]*y; r=np.full(len(th),out)
        for _ in range(it): r=np.maximum(r-field(c+d*r[:,None])*.85,lo)
        return (c+d*r[:,None]).reshape(sh+(3,))
    return fn
def seg_axis(pts,front):
    """smooth centre line through pts, frame front/side"""
    p=np.array(pts,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; f=PchipInterpolator(d/d[-1],p,axis=0); g=f.derivative(); F=V(*front)
    def ax(v): c=f(v); T=un(g(v)); x=un(F-T*(T@F)[:,None]); return c,x,np.cross(T,x)
    return ax
# ---------------------------------------------------------------- raster for SDF meshes
import numba as nb
@nb.njit(cache=True)
def raster(uv,F,W,H,tid,bary):
    for t in range(len(F)):
        a,b,c=uv[F[t,0]],uv[F[t,1]],uv[F[t,2]]; x0=max(0,int(min(a[0],b[0],c[0])*W)-2); x1=min(W-1,int(max(a[0],b[0],c[0])*W)+2); y0=max(0,int(min(a[1],b[1],c[1])*H)-2); y1=min(H-1,int(max(a[1],b[1],c[1])*H)+2)
        d=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
        if abs(d)<1e-14: continue
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                px,py=(x+.5)/W-a[0],(y+.5)/H-a[1]; v=(px*(c[1]-a[1])-(c[0]-a[0])*py)/d; w=((b[0]-a[0])*py-px*(b[1]-a[1]))/d; u=1-v-w; m=min(u,v,w)
                if m>=-1e-6 or (tid[y,x]<0 and m>-.35 and m>bary[y,x,3]):
                    tid[y,x]=t; bary[y,x,0]=u; bary[y,x,1]=v; bary[y,x,2]=w; bary[y,x,3]=m if m<0 else 0.
class Ctx: curv=None; field=None; shape=None
class Unit:
    def __init__(s,name,rig,size=1024,seed=1,density=1.):
        s.name,s.rig,s.size,s.seed,s.dens=name,rig,size,seed,density; s.parts=[]; s.meta={}
    # ------------------------------------------------ parametric plate
    def plate(s,name,fn,nu,nv,mat,bone,closed=False,mirror=False,px=1.,t=.004,rim=('v0','v1'),trim=(),bw=.012,tmat=None,disp=None,rivet=None,flip=None,caps=(),ref=None,inner=.012,us=None,vs=None,two=False,aspect=1.):
        """mat: material fn(ctx). bone: weight spec. trim: raised edge strips. rivet=(edge list, inset, spacing, radius). caps: 'v0','v1' to close tube ends with a fan"""
        us=np.linspace(0,1,nu+1) if us is None else np.asarray(us,float); vs=np.linspace(0,1,nv+1) if vs is None else np.asarray(vs,float)
        U,W=np.meshgrid(us,vs,indexing='ij'); P=fn(U,W); s.parts.append(dict(kind='p',name=name,fn=fn,us=us,vs=vs,P=P,mat=mat,bone=bone,closed=closed,mirror=mirror,px=px,t=t,rim=rim if not closed else tuple(e for e in rim if e[0]=='v'),trim=trim,bw=bw,tmat=tmat,disp=disp,rivet=rivet,flip=flip,caps=caps,ref=ref,inner=inner,two=two,aspect=aspect)); return s.parts[-1]
    # ------------------------------------------------ SDF sculpt (symmetric: only x>=0 is textured)
    def sculpt(s,name,field,lo,hi,h,tris,mat,bone,sym=False,mirror=False,px=1.,smooth=2,clip=None,bump=None):
        """sym: mesh is symmetric about x=0; half is kept and mirrored. mirror: whole mesh is duplicated on the other side"""
        if sym: hi=np.array(hi,float); lo=np.array(lo,float); lo[0]=-4*h
        v,F=sdf.mesh(field,lo,hi,h,smooth)
        if clip is not None: k=clip(v); keep=k[F].all(1); F=F[keep]
        v,F=compact(v,F); v,F=decimate(v,F,tris*(1.15 if sym else 1),sym)
        n=sdf.normals(v,F); g=field(v+n*.002)-field(v-n*.002)
        if np.median(g)<0: F=F[:,::-1]
        s.parts.append(dict(kind='s',name=name,field=field,v=v,F=F,mat=mat,bone=bone,mirror=mirror or sym,sym=sym,px=px,bump=bump)); return s.parts[-1]
    # ------------------------------------------------
    def assemble(s):
        """low meshes with chart rectangles"""
        import xatlas
        S=s.size; ch=[]; tot=0
        for p in s.parts:
            if p['kind']=='p':
                P=p['P']; Lu=np.linalg.norm(np.diff(P,axis=0),axis=-1).sum(0); Lv=np.linalg.norm(np.diff(P,axis=1),axis=-1).sum(1); p['L']=(np.percentile(Lu,80)*p['aspect'],np.percentile(Lv,80)/p['aspect'])
                a,b=p['L']; p['raw']=(a*p['px'],b*p['px'])
            else:
                at=xatlas.Atlas(); n=sdf.normals(p['v'],p['F']); at.add_mesh(p['v'].astype(np.float32),p['F'].astype(np.uint32),n.astype(np.float32)); co=xatlas.ChartOptions(); co.max_iterations=2; co.normal_deviation_weight=1.2; co.max_cost=3.; po=xatlas.PackOptions(); po.padding=4; po.resolution=512; po.bruteForce=True; po.create_image=False; at.generate(co,po)
                vm,F,uv=at[0]; W,H=at.width,at.height; v=p['v'][vm]; uv=np.asarray(uv,float); nn=n[vm]
                m=uv.max(0)+3/np.array([W,H]); m=np.minimum(m,1); uv=uv/m; W*=m[0]; H*=m[1]
                e1=v[F[:,1]]-v[F[:,0]]; e2=v[F[:,2]]-v[F[:,0]]; A3=np.linalg.norm(np.cross(e1,e2),axis=1).sum(); q=uv*[W,H]; d1=q[F[:,1]]-q[F[:,0]]; d2=q[F[:,2]]-q[F[:,0]]; A2=np.abs(d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]).sum(); k=np.sqrt(A3/A2)
                p.update(v=v,F=F.astype(np.int64),uv=uv,n=nn,raw=(W*k*p['px'],H*k*p['px']))
        raw=np.array([p['raw'] for p in s.parts]); lo,hi=50,6000
        def sizes(k): return np.maximum(np.ceil(raw*k).astype(int),6)+PAD*2
        for _ in range(16):
            k=np.sqrt(lo*hi); r=pack(sizes(k),S)
            if r is None: hi=k
            else: lo=k; best=(sizes(k),r)
        s.k=lo
        for p,(w,h),(x,y) in zip(s.parts,*best): p['rect']=(x,y,w,h)
    def lowmesh(s):
        """collect low geometry -> arrays"""
        VV,NN,TT,FF,WI,WW=[],[],[],[],[],[]; off=0; S=s.size; s.ranges=[]
        for p in s.parts:
            x,y,w,h=p['rect']; iw,ih=w-2*PAD,h-2*PAD
            if p['kind']=='p':
                P=p['P']; nu,nv,_=P.shape; n=gridnormal(p['fn'],p['us'],p['vs'],P,p['closed']); c=p['ref']; c=P.reshape(-1,3).mean(0) if c is None else np.asarray(c,float)
                flip=((n*(P-c)).sum(-1).mean()<0) if p['flip'] is None else p['flip']; p['sg']=-1 if flip else 1; n=n*p['sg']; p['n']=n
                U,W_=np.meshgrid(p['us'],p['vs'],indexing='ij'); uv=np.stack([(x+PAD+U*iw)/S,(y+PAD+W_*ih)/S],-1)
                I=np.arange(nu*nv).reshape(nu,nv); a,b,c_,d=I[:-1,:-1],I[1:,:-1],I[1:,1:],I[:-1,1:]; F=np.concatenate([np.stack([a,b,c_],-1).reshape(-1,3),np.stack([a,c_,d],-1).reshape(-1,3)])
                fv=P.reshape(-1,3); e=np.cross(fv[F[:,1]]-fv[F[:,0]],fv[F[:,2]]-fv[F[:,0]]); sgn=(e*n.reshape(-1,3)[F[:,0]]).sum(-1).sum()
                if sgn<0: F=F[:,::-1]
                v=[P.reshape(-1,3)]; N=[n.reshape(-1,3)]; T=[uv.reshape(-1,2)]; G=[F]; o=nu*nv
                if p['t']>0:
                    L0=[]
                    if 'v0' in p['rim']: L0.append(I[:,0])
                    if 'v1' in p['rim']: L0.append(I[:,-1][::-1])
                    if 'u0' in p['rim']: L0.append(I[0][::-1])
                    if 'u1' in p['rim']: L0.append(I[-1])
                    for l in L0:
                        q=fv[l]; m=len(l); nn=N[0][l]; inn=np.gradient(q,axis=0); inn=un(np.cross(nn,inn)); cc=p_in(p,l,nu,nv,p['inner']); r1=q-nn*p['t']; r2=cc-nn*p['t']*1.15; side=un(q-cc)
                        v+= [q,r1,r1,r2]; N+=[side,side,-nn,-nn]; T+=[T[0][l]]*4; k=np.arange(m-1)
                        for A,B in((o,o+m),(o+2*m,o+3*m)):
                            f=np.concatenate([np.stack([A+k,A+k+1,B+k+1],-1),np.stack([A+k,B+k+1,B+k],-1)]); vv=np.vstack(v); nnn=np.vstack(N); e=np.cross(vv[f[:,1]]-vv[f[:,0]],vv[f[:,2]]-vv[f[:,0]])
                            if (e*nnn[f[:,0]]).sum()<0: f=f[:,::-1]
                            G.append(f)
                        o+=4*m
                for cp in p['caps']:
                    l=I[:,0] if cp=='v0' else I[:,-1]; l=l[:-1] if p['closed'] else l; q=fv[l]; cen=q.mean(0); nrmc=un(cen-(fv[I[:,1 if cp=='v0' else -2]].mean(0))); m=len(l); v+=[q,cen[None]]; N+=[np.tile(nrmc,(m,1)),nrmc[None]]; T+=[T[0][l],T[0][l].mean(0)[None]*0+T[0][l[0]][None]]; k=np.arange(m); f=np.stack([o+k,o+(k+1)%m,np.full(m,o+m)],-1); vv=np.vstack(v); e=np.cross(vv[f[:,1]]-vv[f[:,0]],vv[f[:,2]]-vv[f[:,0]])
                    if (e@nrmc).sum()<0: f=f[:,::-1]
                    G.append(f); o+=m+1
                v,N,T,F=np.vstack(v),np.vstack(N),np.vstack(T),np.vstack(G)
                # drop degenerate tris (poles)
                e=np.linalg.norm(np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]]),axis=1); F=F[e>1e-10]
                if p['two']: m=len(v); v=np.vstack([v,v-N*.0015]); T=np.vstack([T,T]); F=np.vstack([F,F[:,::-1]+m]); N=np.vstack([N,-N])
            else: v,N,F=p['v'],p['n'],p['F']; T=(p['uv']*[iw,ih]+[x+PAD,y+PAD])/S
            wi,ww=s.rig.weights(p['bone'],v)
            for m in ((0,1) if p['mirror'] else (0,)):
                if m:
                    vv=v*[-1,1,1]; NN.append(N*[-1,1,1]); FF.append(F[:,::-1]+off); wi=s.rig.mirror[wi]
                else: vv=v; NN.append(N); FF.append(F+off)
                VV.append(vv); TT.append(T); WI.append(wi); WW.append(ww); s.ranges.append((p['name'],off,off+len(v))); off+=len(v)
        return dict(v=np.vstack(VV),n=un(np.vstack(NN)),uv=np.vstack(TT),F=np.vstack(FF),wi=np.vstack(WI),ww=np.vstack(WW))
    # ------------------------------------------------ baking
    def bake(s,M):
        S=s.size; col=np.zeros((S,S,3),np.float32); nor=np.zeros((S,S,3),np.float32); nor[...,2]=1; rgh=np.zeros((S,S),np.float32); met=rgh.copy(); msk=rgh.copy(); cov=np.zeros((S,S),bool); Pm=np.zeros((S,S,3),np.float32); Nm=Pm.copy(); gr=rgh.copy()
        for i,p in enumerate(s.parts):
            x,y,w,h=p['rect']; iw,ih=w-2*PAD,h-2*PAD; c=Ctx(); c.seed=s.seed*17+i; c.name=p['name']
            if p['kind']=='p':
                uu=np.clip((np.arange(w)+.5-PAD)/iw,0,1); vv=np.clip((np.arange(h)+.5-PAD)/ih,0,1); U,W_=np.meshgrid(uu,vv); fn=p['fn']; P=fn(U,W_)
                e=1.5e-3; Du=(fn(np.minimum(U+e,1),W_)-fn(np.maximum(U-e,0),W_)); Dv=(fn(U,np.minimum(W_+e,1))-fn(U,np.maximum(W_-e,0))); N=np.cross(Du,Dv); L=np.linalg.norm(N,axis=-1,keepdims=True)
                lo=lowlookup(p,uu,vv); N=np.where(L>1e-12,N/(L+1e-20),lo['N']); fs=np.sign((N*lo['N']).sum(-1,keepdims=True)); fs[fs==0]=1; N=N*fs
                gu=np.linalg.norm(np.diff(P,axis=1),axis=-1); mu=np.hstack([np.zeros((h,1)),np.cumsum(gu,1)]); gv=np.linalg.norm(np.diff(P,axis=0),axis=-1); mv=np.vstack([np.zeros((1,w)),np.cumsum(gv,0)]); Lu,Lv=mu[:,-1:],mv[-1:]
                d=np.full(U.shape,9.); sc=np.zeros(U.shape)
                for ed in p['trim'] or ():
                    q,al={'v0':(mv,mu),'v1':(Lv-mv,mu),'u0':(mu,mv),'u1':(Lu-mu,mv)}[ed]; k=q<d; d=np.where(k,q,d); sc=np.where(k,al,sc)
                c.P=P.reshape(-1,3); c.N=N.reshape(-1,3); c.U,c.W=U.ravel(),W_.ravel(); c.mu=(mu-Lu/2).ravel(); c.mv=mv.ravel(); c.Lu=np.broadcast_to(Lu,U.shape).ravel(); c.Lv=np.broadcast_to(Lv,U.shape).ravel(); c.d=d.ravel(); c.s=sc.ravel(); c.shape=U.shape; c.param=True
                r=p['mat'](c); H=r.get('h',0)*np.ones(len(c.P))
                if p['disp'] is not None: H=H+p['disp'](c)
                if p['trim']:
                    bw=p['bw']; tm=(p['tmat'] or mats.gold)(c); k=ss(c.d,bw+.0010,bw-.0006); r=mats.mix(r,tm,k); H=H*(1-k)+k*(tm.get('h',0)+.0016*np.exp(-((c.d-bw*.25)/(bw*.22))**2)+.0012)-.0012*np.exp(-((c.d-bw-.0025)/.002)**2); r['grime']=r.get('grime',0)+.5*np.exp(-((c.d-bw-.002)/.0035)**2)
                if p['rivet']: 
                    es,ins,sp,rr=p['rivet']; 
                    for ed in es:
                        q,al,tl={'v0':(mv,mu,Lu),'v1':(Lv-mv,mu,Lu),'u0':(mu,mv,Lv),'u1':(Lu-mu,mv,Lv)}[ed]; n_=np.maximum(np.round(tl/sp),1); ph=(al/tl*n_-.5); dd=np.hypot((ph-np.round(ph))*tl/n_,q-ins).ravel(); k=ss(dd,rr*1.15,rr*.85); rm=(p['tmat'] or mats.gold)(c); r=mats.mix(r,rm,k); H=H+np.sqrt(np.maximum(1-(dd/rr)**2,0))*rr*.7; r['grime']=r.get('grime',0)+.6*np.exp(-((dd-rr*1.2)/(rr*.4))**2)
                Hi=H.reshape(U.shape); Q=P+N*Hi[...,None]; wrap=p['closed']
                dx=np.gradient(Q,axis=1); dy=np.gradient(Q,axis=0); nh=np.cross(dx,dy); l=np.linalg.norm(nh,axis=-1,keepdims=True); nh=np.where(l>1e-14,nh/(l+1e-20),N); fs=np.sign((nh*N).sum(-1,keepdims=True)); fs[fs==0]=1; nh=nh*fs
                k=np.clip(((nh*N).sum(-1)-.05)/.2,0,1)[...,None]; nh=un(nh*k+N*(1-k)); tn=tangent(nh,lo['N'],lo['a'],lo['b']); mask=np.ones(U.shape,bool); N_=lo['N']; P_=lo['P']
                c.curv=None
            else:
                tid=np.full((h,w),-1,np.int64); ba=np.full((h,w,4),-9.); uv=(p['uv']*[iw,ih]+PAD)/[w,h]; raster(uv,p['F'],w,h,tid,ba); mask=tid>=0; t=tid[mask]; b=ba[mask][:,:3]; b=np.clip(b,-.2,1.2); b/=b.sum(1,keepdims=True); F=p['F'][t]; v=p['v']; pl=(v[F]*b[...,None]).sum(1); nl=un((p['n'][F]*b[...,None]).sum(1))
                f=p['field']; q,g=f.project(pl,4); bad=np.linalg.norm(q-pl,axis=1)>.03; q[bad]=pl[bad]; g=np.where(((g*nl).sum(1)<.1)[:,None],nl,g)
                c.P=q; c.N=g; c.param=False; c.shape=None; c.mu=c.mv=c.d=None; c.field=f; rg=q.max(0)-q.min(0); k_=int(np.argmax(rg)); c.W=(q[:,k_]-q[:,k_].min())/(rg[k_]+1e-9); c.U=np.arctan2(q[:,0]-q[:,0].mean(),-(q[:,1]-q[:,1].mean()))/(2*np.pi)+.5; c.Lu=np.full(len(q),.3); c.Lv=np.full(len(q),rg[k_]); e=.004; c.curv=np.clip((f(q+g*e)+f(q-g*e))/e,-1,1) if False else curvature(f,q,g)
                r=p['mat'](c); H=r.get('h',0)*np.ones(len(q))
                if p['bump'] is not None: H=H+p['bump'](c)
                t1=un(np.cross(g,V(.31,.53,.79))); t2=np.cross(g,t1); e=.0016; hs=[]
                for tt in(t1,t2):
                    c2=Ctx(); c2.__dict__.update(c.__dict__); c2.P=q+tt*e; r2=p['mat'](c2); h2=r2.get('h',0)*np.ones(len(q)); h2=h2+(p['bump'](c2) if p['bump'] is not None else 0); hs.append((h2-H)/e)
                nh=un(g-t1*np.clip(hs[0],-1.2,1.2)[:,None]-t2*np.clip(hs[1],-1.2,1.2)[:,None])
                e1=v[F[:,1]]-v[F[:,0]]; e2=v[F[:,2]]-v[F[:,0]]; u0=p['uv'][F]*[iw/s.size,ih/s.size]; d1=u0[:,1]-u0[:,0]; d2=u0[:,2]-u0[:,0]; det=d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]; det=np.where(np.abs(det)<1e-14,1e-14,det); a=(e1*d2[:,1:]-e2*d1[:,1:])/det[:,None]; bb=(e2*d1[:,:1]-e1*d2[:,:1])/det[:,None]
                tn=tangent(nh,nl,a,bb); N_,P_=nl,pl
            sl=(slice(y,y+h),slice(x,x+w)); 
            def put(D,a): D[sl][mask]=a if p['kind']=='s' else np.asarray(a).reshape(U.shape+D.shape[2:])[mask]
            put(col,np.clip(r['col'],0,1)); put(nor,tn if p['kind']=='s' else tn); put(rgh,np.clip(r['rough'],.04,1)*np.ones(len(c.P))); put(met,np.clip(r['metal'],0,1)*np.ones(len(c.P))); mk=np.clip(r.get('tint',0),0,1)*.6*np.ones(len(c.P)); em=r.get('emis',0)*np.ones(len(c.P)); put(msk,np.where(em>.5,1.,mk)); put(gr,np.clip(r.get('grime',0),0,1)*np.ones(len(c.P))); put(Pm,P_); put(Nm,N_); cov[sl]|=mask
        ao=ambient(M,Pm,Nm,cov); s.ao=ao
        k=np.clip(1-ao,0,1)[...,None]; g=np.clip(gr,0,1)[...,None]; emi=(msk>.95)[...,None]
        c2=col*(1-.62*k**1.2*(1-emi))*(1-.45*g*(1-emi)); col=np.where(emi,col,c2+np.array([.02,.014,.008])*k); rgh=np.clip(rgh+.22*k[...,0]*met+.25*g[...,0]*met,0.04,1)
        idx=ndimage.distance_transform_edt(~cov,return_distances=False,return_indices=True) if not cov.all() else None
        if idx is not None:
            for A in(col,nor,rgh,met,msk,ao): A[...]=A[idx[0],idx[1]]
        nor=un(nor); s.maps=dict(col=(np.clip(col,0,1)*255+.5).astype(np.uint8),nor=((nor*.5+.5)*255+.5).astype(np.uint8),orm=(np.stack([ao,rgh,met],-1)*255+.5).astype(np.uint8),msk=(msk*255+.5).astype(np.uint8)); s.cov=cov.mean()
    def build(s,lods=(.36,.09),preview=True,quick=False):
        t=time.time(); s.assemble(); M=s.lowmesh(); s.M=M; s.bake(M); print(s.name,'tris',len(M['F']),'verts',len(M['v']),'px/m %.0f'%s.k,'cover %.2f'%s.cov,'t %.1f'%(time.time()-t),flush=True)
        d=f'{WORK}/{s.name}'; os.makedirs(d,exist_ok=True); m=s.maps
        cv2.imwrite(d+'/col.png',m['col'][...,::-1]); cv2.imwrite(d+'/nor.png',m['nor'][...,::-1]); cv2.imwrite(d+'/orm.png',m['orm'][...,::-1]); cv2.imwrite(d+'/msk.png',m['msk'])
        np.savez(d+'/mesh.npz',**M,ao=0); json.dump(dict(name=s.name,rig=s.rig.name,meta=s.meta,ranges=s.ranges),open(d+'/meta.json','w')); return s
PAD=3
def p_in(p,l,nu,nv,band):
    """points a little inside the edge, on the surface"""
    i,j=np.divmod(l,nv); P=p['P']; Lu,Lv=p['L']; us,vs=p['us'],p['vs']; u,v=us[i].copy(),vs[j].copy(); eu,ev=min(band/max(Lu,1e-6),.3),min(band/max(Lv,1e-6),.3)
    if (j==j[0]).all(): v=v+(ev if j[0]==0 else -ev)
    else: u=u+(eu if i[0]==0 else -eu)
    return p['fn'](u,v)
def gridnormal(fn,us,vs,P,closed):
    U,W=np.meshgrid(us,vs,indexing='ij'); e=4e-3
    if closed: Du=fn((U+e)%1.,W)-fn((U-e)%1.,W)
    else: Du=fn(np.minimum(U+e,1),W)-fn(np.maximum(U-e,0),W)
    Dv=fn(U,np.minimum(W+e,1))-fn(U,np.maximum(W-e,0)); n=np.cross(Du,Dv); L=np.linalg.norm(n,axis=-1,keepdims=True); bad=L[...,0]<1e-11; n=n/(L+1e-20)
    if bad.any():
        for j in range(P.shape[1]):
            if bad[:,j].any(): k=1 if j==0 else(-2 if j==P.shape[1]-1 else j); q=n[:,k][~bad[:,k]]; n[bad[:,j],j]=nrm(q.mean(0)) if len(q) else V(0,0,1)
    if closed: n[0]=n[-1]=un(n[0]+n[-1])
    return n
def lowlookup(p,uu,vv):
    us,vs,P,n=p['us'],p['vs'],p['P'],p['n']; i=np.clip(np.searchsorted(us,uu,side='right')-1,0,len(us)-2); j=np.clip(np.searchsorted(vs,vv,side='right')-1,0,len(vs)-2); du=(us[i+1]-us[i]); dv=(vs[j+1]-vs[j]); fu=(uu-us[i])/du; fv=(vv-vs[j])/dv
    I,J=np.meshgrid(i,j); FU,FV=np.meshgrid(fu,fv); DU,DV=np.meshgrid(du,dv); A,B,C,D=[lambda X,a=a:X[I+a[0],J+a[1]] for a in((0,0),(1,0),(1,1),(0,1))]; t=(FU>=FV)[...,None]; fu,fv=FU[...,None],FV[...,None]
    f=lambda X:np.where(t,A(X)*(1-fu)+B(X)*(fu-fv)+C(X)*fv,A(X)*(1-fv)+C(X)*fu+D(X)*(fv-fu))
    a=np.where(t,B(P)-A(P),C(P)-D(P))/DU[...,None]; b=np.where(t,C(P)-B(P),D(P)-A(P))/DV[...,None]
    x,y,w,h=p['rect']; return dict(P=f(P),N=un(f(n)),a=a/(w-2*PAD),b=b/(h-2*PAD))
def tangent(n,N,a,b):
    """exactly the frame three.js derives from uv derivatives; +Y up in the image (glTF)"""
    sg=np.sign((np.cross(a,b)*N).sum(-1,keepdims=True)); sg[sg==0]=1; T=np.cross(b,N)*sg; B=np.cross(N,a)*sg; m=np.sqrt(np.maximum((T*T).sum(-1),(B*B).sum(-1)))[...,None]+1e-20; T,B=T/m,B/m
    tt,tb,bb=(T*T).sum(-1),(T*B).sum(-1),(B*B).sum(-1); nt,nb_=(n*T).sum(-1),(n*B).sum(-1); det=tt*bb-tb*tb; ok=det>1e-3; det=np.where(ok,det,1); x=np.where(ok,(nt*bb-nb_*tb)/det,0); y=np.where(ok,(nb_*tt-nt*tb)/det,0); z=np.maximum((n*N).sum(-1),.08); r=np.stack([x,-y,z],-1); r[...,:2]=np.clip(r[...,:2],-3,3); return un(r)
def curvature(f,q,g,e=.006):
    t1=un(np.cross(g,V(.31,.53,.79))); t2=np.cross(g,t1); return np.clip((f(q+t1*e)+f(q-t1*e)+f(q+t2*e)+f(q-t2*e))/(4*e)*1.0,-1,1)   # >0 convex, <0 cavity
def compact(v,F):
    u,i=np.unique(F,return_inverse=True); return v[u],i.reshape(-1,3)
def decimate(v,F,n,sym):
    import fast_simplification as fs
    if len(F)>n*8: 
        v,F=fs.simplify(v.astype(np.float32),F.astype(np.int32),target_reduction=1-n*5/len(F),agg=3); v,F=compact(np.asarray(v,float),np.asarray(F))
    import bpy
    me=bpy.data.meshes.new('t'); me.from_pydata(v.tolist(),[],F.tolist()); o=bpy.data.objects.new('t',me); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active=o; o.select_set(True)
    m=o.modifiers.new('d','DECIMATE'); m.ratio=min(1,n/max(len(F),1)); m.use_collapse_triangulate=True
    if sym: b=o.modifiers.new('b','MIRROR'); o.modifiers.remove(b)
    dg=bpy.context.evaluated_depsgraph_get(); e=o.evaluated_get(dg); m2=e.to_mesh(); m2.calc_loop_triangles(); V_=np.array([x.co[:] for x in m2.vertices]); T=np.array([t.vertices[:] for t in m2.loop_triangles]); e.to_mesh_clear(); bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    if sym:   # cut at x=0 and snap
        import bmesh
        me=bpy.data.meshes.new('t'); me.from_pydata(V_.tolist(),[],T.tolist()); bm=bmesh.new(); bm.from_mesh(me); g=bm.verts[:]+bm.edges[:]+bm.faces[:]; bmesh.ops.bisect_plane(bm,geom=g,plane_co=(0,0,0),plane_no=(1,0,0),clear_inner=True,dist=1e-4); bmesh.ops.triangulate(bm,faces=bm.faces[:]); bm.verts.ensure_lookup_table(); bm.verts.index_update(); V_=np.array([x.co[:] for x in bm.verts]); T=np.array([[q.index for q in f.verts] for f in bm.faces]); bm.free(); bpy.data.meshes.remove(me); V_[np.abs(V_[:,0])<2e-3,0]=0
    return compact(V_,T)
def pack(sz,S):
    """skyline packing of rectangles; returns positions or None"""
    o=np.argsort(-sz[:,1]*4096-sz[:,0]); sky=[(0,0,S)]; pos=np.zeros((len(sz),2),int)
    if (sz[:,0]*sz[:,1]).sum()>S*S: return None
    for i in o:
        w,h=sz[i]; best=None
        for a in range(len(sky)):
            x=sky[a][0]
            if x+w>S: break
            y=0; b=a; r=w
            while r>0: y=max(y,sky[b][1]); r-=sky[b][2] if b>a else sky[b][2]; b+=1
            if y+h<=S and (best is None or (y+h,x)<best[:2]): best=(y+h,x,y)
        if best is None: return None
        _,x,y=best; pos[i]=(x,y); ns=[]
        for (sx,sy,sw) in sky:
            if sx+sw<=x or sx>=x+w: ns.append((sx,sy,sw)); continue
            if sx<x: ns.append((sx,sy,x-sx))
            if sx+sw>x+w: ns.append((x+w,sy,sx+sw-x-w))
        ns.append((x,y+h,w)); ns.sort(); sky=[]
        for q in ns:
            if sky and sky[-1][1]==q[1]: sky[-1]=(sky[-1][0],q[1],sky[-1][2]+q[2])
            else: sky.append(q)
    return pos
def ambient(M,P,N,cov,rays=40,dist=.20):
    """AO by ray casting against the assembled low mesh"""
    import embreex.rtcore_scene as rtcs; from embreex.mesh_construction import TriangleMesh; from embreex import rtcore as rtc
    sc=rtcs.EmbreeScene(rtc.EmbreeDevice()); TriangleMesh(sc,M['v'][M['F']].astype(np.float32)); S=P.shape[0]; q=2; Ps,Ns,C=P[::q,::q],N[::q,::q],cov[::q,::q]; I=np.argwhere(C); p=Ps[C]; n=un(Ns[C]); rng=np.random.default_rng(3); a=np.zeros(len(p)); t1=un(np.cross(n,V(.3,.5,.81))); t2=np.cross(n,t1); g=np.pi*(3-5**.5)
    for i in range(rays):
        z=np.sqrt(1-(i+.5)/rays); r=np.sqrt(1-z*z); ph=g*i+rng.random(len(p))*6.28; d=t1*(r*np.cos(ph))[:,None]+t2*(r*np.sin(ph))[:,None]+n*z; o=p+n*.004+d*.003; h=sc.run((o).astype(np.float32),d.astype(np.float32),query='DISTANCE'); a+=np.clip(1-h/dist,0,1)**1.0*(h<dist)
    im=np.ones(C.shape,np.float32); im[C]=1-a/rays; w=C.astype(np.float32); b=cv2.GaussianBlur(im*w,(0,0),.9)/(cv2.GaussianBlur(w,(0,0),.9)+1e-6); b=np.where(C,b,1); return np.clip(cv2.resize(b.astype(np.float32),(S,S),interpolation=cv2.INTER_LINEAR),0,1)
