"""Signed distance sculpting for the hero skeleton: primitives, block-culled evaluator, sparse marching cubes, noise.
Same idea as art/lib/sdf.py, with flattened sweeps (ribs, blades) and a detail displacement hook used by both the mesher and the baker."""
import numpy as np, numba as nb
from skimage import measure
RC,ELL,BOX,FLAT,TRI=0,1,2,3,4
ADD,SUB,INT=0,1,2
def V(*a): return np.array(a,float)
def nrm(v): v=np.asarray(v,float); return v/(np.linalg.norm(v)+1e-12)
def rot(rx=0,ry=0,rz=0):
    a,b,c=np.radians([rx,ry,rz]); ca,sa,cb,sb,cc,sc=np.cos(a),np.sin(a),np.cos(b),np.sin(b),np.cos(c),np.sin(c)
    return np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]])@np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
def curve(pts,n):
    """Catmull-Rom through pts, n samples"""
    p=np.array(pts,float); p=np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]); m=len(p)-3; o=[]
    for t in np.linspace(0,m-1e-9,n):
        i=int(t); u=t-i; a,b,c,d=p[i:i+4]; o.append(.5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(3*b-a-3*c+d)*u**3))
    return np.array(o)
class Sculpt:
    """primitives live in groups; inside a group they blend with their own k, groups combine with the group's k and op"""
    def __init__(s,k=.004): s.p=[]; s.g=[]; s.c=0; s.ch=0; s.T=(np.zeros(3),np.eye(3),1.); s.group(k)
    def group(s,k=.004,op=ADD): s.g.append([len(s.p),k*s.T[2],op]); return s
    def at(s,o=(0,0,0),R=None,sc=1.): s.T=(np.asarray(o,float),np.eye(3) if R is None else np.asarray(R,float),sc); return s
    def pt(s,p): return s.T[0]+s.T[1]@(np.asarray(p,float)*s.T[2])
    def _a(s,t,op,k,par): r=np.zeros(20); r[0]=t; r[1]=op; r[2]=max(k*s.T[2],1e-6); r[3:3+len(par)]=par; r[19]=s.ch; s.p.append(r)
    def rc(s,a,b,r1,r2=None,k=.004,op=ADD): q=s.T[2]; s._a(RC,op,k,[*s.pt(a),*s.pt(b),r1*q,(r1 if r2 is None else r2)*q]); return s
    def flat(s,a,b,r1,r2,n,f,k=.004,op=ADD):
        """capsule squashed by factor f along direction n"""
        q=s.T[2]; s._a(FLAT,op,k,[*s.pt(a),*s.pt(b),r1*q,r2*q,*nrm(s.T[1]@np.asarray(n,float)),f]); return s
    def _r(s,t,c,r,k,R,op): R=s.T[1]@(np.eye(3) if R is None else R); s._a(t,op,k,[*s.pt(c),*(np.asarray(r,float)*s.T[2]),*R.T.ravel()]); return s
    def ell(s,c,r,k=.004,R=None,op=ADD): return s._r(ELL,c,(r,r,r) if np.isscalar(r) else r,k,R,op)
    def box(s,c,r,k=.004,R=None,op=ADD): return s._r(BOX,c,r,k,R,op)
    def poly(s,pts,r,k=.004,op=ADD,n=None,f=None):
        """tube through pts; r is resampled along it; n,f: flattened along n (one vector or one per point)"""
        pts=[np.asarray(p,float) for p in pts]; m=len(pts); r=np.atleast_1d(np.asarray(r,float)); r=np.interp(np.linspace(0,1,m),np.linspace(0,1,len(r)),r)
        if n is not None: n=np.asarray(n,float); n=np.tile(n,(m,1)) if n.ndim==1 else n
        s.c+=1; s.ch=s.c              # one chain: its segments join without swelling
        for i in range(m-1):
            if n is None: s.rc(pts[i],pts[i+1],r[i],r[i+1],k,op)
            else: s.flat(pts[i],pts[i+1],r[i],r[i+1],n[i]+n[i+1],f,k,op)
        s.ch=0; return s
    def sheet(s,P,r,k=.004,op=ADD):
        """thick surface through a grid of points P[u][v], half thickness r (scalar or grid)"""
        P=np.asarray(P,float); nu,nv=P.shape[:2]; r=np.broadcast_to(np.asarray(r,float),(nu,nv)); q=s.T[2]; s.c+=1; s.ch=s.c
        for i in range(nu-1):
            for j in range(nv-1):
                for t in(((i,j),(i+1,j),(i+1,j+1)),((i,j),(i+1,j+1),(i,j+1))): s._a(TRI,op,k,[*s.pt(P[t[0]]),*s.pt(P[t[1]]),*s.pt(P[t[2]]),*(r[a]*q for a in t)])
        s.ch=0; return s
    def web(s,A,B,r,k=.004,mid=0.,n=None):
        """thin sheet: capsules strung between matching points of two curves; mid bulges it along n"""
        r=np.atleast_1d(r); A,B=np.asarray(A,float),np.asarray(B,float); T=np.linspace(0,1,5); n=np.zeros(3) if n is None else np.asarray(n,float)
        return s.sheet([[a+(b-a)*t+n*mid*4*t*(1-t) for t in T] for a,b in zip(A,B)],np.interp(T,np.linspace(0,1,len(r)),r),k)
    def done(s,disp=None,amp=0.):
        P=np.array(s.p); e=[g[0] for g in s.g[1:]]+[len(P)]; G=np.array([[g[0],b,g[1]*1.,g[2]] for g,b in zip(s.g,e) if b>g[0]],float); return Field(P,G,disp,amp)
class Field:
    """callable signed distance; disp(X)->metres added on top (positive = carved away), amp bounds it"""
    def __init__(s,P,G,disp=None,amp=0.): s.P,s.G,s.disp,s.amp=P,G,disp,amp
    def base(s,X):
        X=np.ascontiguousarray(X,np.float64)
        if len(X)<4000 or len(s.P)<12: return evalpts(X,s.P,s.G)
        c=.008; q=np.floor((X-X.min(0))/c).astype(np.int64); n=q.max(0)+1; key=(q[:,0]*n[1]+q[:,1])*n[2]+q[:,2]; o=np.argsort(key,kind='stable'); ks=key[o]; st=np.r_[0,np.flatnonzero(np.diff(ks))+1,len(o)]; C=(q[o[st[:-1]]]+.5)*c+X.min(0); d=np.empty(len(X)); d[o]=evalcells(X[o],st.astype(np.int64),C,c*.87,s.P,s.G); return d
    def __call__(s,X): d=s.base(X); return d if s.disp is None else d+s.disp(X)
    def bounds(s):
        a=s.P[s.P[:,1]==0]; lo,hi=[],[]
        for q in a:
            if q[0]==4: v=q[3:12].reshape(3,3); r=q[12:15].max(); lo+=[v.min(0)-r]; hi+=[v.max(0)+r]
            elif q[0] in(0,3): r=max(q[9],q[10]); lo+=[np.minimum(q[3:6],q[6:9])-r]; hi+=[np.maximum(q[3:6],q[6:9])+r]
            else: r=np.abs(q[9:18].reshape(3,3)).T@q[6:9]; lo+=[q[3:6]-r]; hi+=[q[3:6]+r]
        m=.004+s.amp; return np.min(lo,0)-m,np.max(hi,0)+m
def grad(f,X,e=.0004):
    g=np.stack([f(X+d)-f(X-d) for d in np.eye(3)*e],-1); return g/(np.linalg.norm(g,axis=1,keepdims=True)+1e-12)
@nb.njit(fastmath=True,cache=True)
def smin(a,b,k): h=max(k-abs(a-b),0.)/k; return min(a,b)-h*h*k*.25
@nb.njit(fastmath=True,cache=True)
def tri(q,x,y,z):
    """thick triangle: distance to the closest point minus the interpolated radius"""
    ax,ay,az=q[3],q[4],q[5]; bx,by,bz=q[6]-ax,q[7]-ay,q[8]-az; cx,cy,cz=q[9]-ax,q[10]-ay,q[11]-az; px,py,pz=x-ax,y-ay,z-az
    d1=bx*px+by*py+bz*pz; d2=cx*px+cy*py+cz*pz; bb=bx*bx+by*by+bz*bz; cc=cx*cx+cy*cy+cz*cz; bc=bx*cx+by*cy+bz*cz
    det=bb*cc-bc*bc+1e-24; v=(cc*d1-bc*d2)/det; w=(bb*d2-bc*d1)/det
    if v<0 or w<0 or v+w>1:
        best=1e9; v0=w0=0.
        t=min(1.,max(0.,d1/(bb+1e-20))); e=(px-bx*t)**2+(py-by*t)**2+(pz-bz*t)**2
        if e<best: best=e; v0=t; w0=0.
        t=min(1.,max(0.,d2/(cc+1e-20))); e=(px-cx*t)**2+(py-cy*t)**2+(pz-cz*t)**2
        if e<best: best=e; v0=0.; w0=t
        ex,ey,ez=cx-bx,cy-by,cz-bz; t=min(1.,max(0.,((px-bx)*ex+(py-by)*ey+(pz-bz)*ez)/(ex*ex+ey*ey+ez*ez+1e-20))); e=(px-bx-ex*t)**2+(py-by-ey*t)**2+(pz-bz-ez*t)**2
        if e<best: v0=1-t; w0=t
        v=v0; w=w0
    dx,dy,dz=px-bx*v-cx*w,py-by*v-cy*w,pz-bz*v-cz*w; return np.sqrt(dx*dx+dy*dy+dz*dz)-(q[12]+(q[13]-q[12])*v+(q[14]-q[12])*w)
@nb.njit(fastmath=True,cache=True)
def prim(q,x,y,z):
    t=int(q[0])
    if t==4: return tri(q,x,y,z)
    if t==0 or t==3:
        bx,by,bz=q[6]-q[3],q[7]-q[4],q[8]-q[5]; px,py,pz=x-q[3],y-q[4],z-q[5]
        h=min(1.,max(0.,(px*bx+py*by+pz*bz)/(bx*bx+by*by+bz*bz+1e-14))); dx,dy,dz=px-bx*h,py-by*h,pz-bz*h; r=q[9]+(q[10]-q[9])*h; L=np.sqrt(dx*dx+dy*dy+dz*dz)
        if t==0: return L-r
        w=dx*q[11]+dy*q[12]+dz*q[13]; f=q[14]; a2=L*L-w*w; k0=np.sqrt(a2+w*w*f*f); k1=np.sqrt(a2+w*w*f*f*f*f)
        return -r/f if k1<1e-9 else (k0-r)*k0/k1
    px,py,pz=x-q[3],y-q[4],z-q[5]; u=q[9]*px+q[10]*py+q[11]*pz; v=q[12]*px+q[13]*py+q[14]*pz; w=q[15]*px+q[16]*py+q[17]*pz; a,b,c=q[6],q[7],q[8]
    if t==1:
        k0=np.sqrt((u/a)**2+(v/b)**2+(w/c)**2); k1=np.sqrt((u/a**2)**2+(v/b**2)**2+(w/c**2)**2)
        return -min(a,b,c) if k1<1e-9 else k0*(k0-1)/k1
    r=.18*min(a,b,c); dx,dy,dz=abs(u)-a+r,abs(v)-b+r,abs(w)-c+r
    return np.sqrt(max(dx,0)**2+max(dy,0)**2+max(dz,0)**2)+min(max(dx,dy,dz),0.)-r
@nb.njit(fastmath=True,cache=True)
def combine(P,G,idx,st,x,y,z):
    res=1e3
    for g in range(G.shape[0]):
        if st[g]==st[g+1]: continue
        d=1e3
        q=st[g]
        while q<st[g+1]:
            j=idx[q]; e=prim(P[j],x,y,z); o=P[j,1]; k=P[j,2]; c=P[j,19]; q+=1
            if c>0:
                while q<st[g+1] and P[idx[q],19]==c: e=min(e,prim(P[idx[q]],x,y,z)); q+=1
            if o==0: d=smin(d,e,k)
            elif o==1: d=-smin(-d,e,k)
            else: d=-smin(-d,-e,k)
        k=G[g,2]
        if G[g,3]==0: res=smin(res,d,k)
        elif G[g,3]==1: res=-smin(-res,d,k)
        else: res=-smin(-res,-d,k)
    return res
@nb.njit(parallel=True,fastmath=True,cache=True)
def evalpts(X,P,G):
    n=X.shape[0]; out=np.empty(n); idx=np.arange(P.shape[0]); st=np.zeros(G.shape[0]+1,np.int64)
    for g in range(G.shape[0]): st[g+1]=int(G[g,1])
    for i in nb.prange(n): out[i]=combine(P,G,idx,st,X[i,0],X[i,1],X[i,2])
    return out
@nb.njit(parallel=True,fastmath=True,cache=True)
def evalblocks(C,O,rad,P,G):
    m=C.shape[0]; n=O.shape[0]; out=np.empty((m,n))
    for b in nb.prange(m):
        idx=np.empty(P.shape[0],np.int64); st=np.zeros(G.shape[0]+1,np.int64); c=0; e=np.empty(P.shape[0])
        for g in range(G.shape[0]):
            a0,a1=int(G[g,0]),int(G[g,1]); lo=1e3
            for j in range(a0,a1):
                e[j]=prim(P[j],C[b,0],C[b,1],C[b,2])
                if P[j,1]==0: lo=min(lo,e[j])
            for j in range(a0,a1):
                if P[j,1]==0: use=e[j]-lo<3.2*rad+2.5*P[j,2]+.003
                else: use=P[j,1]==2 or e[j]<3.2*rad+P[j,2]+.003
                if use: idx[c]=j; c+=1
            st[g+1]=c
        for i in range(n): out[b,i]=combine(P,G,idx,st,C[b,0]+O[i,0],C[b,1]+O[i,1],C[b,2]+O[i,2])
    return out
@nb.njit(parallel=True,fastmath=True,cache=True)
def evalcells(X,cs,C,rad,P,G):
    """points sorted into small cells; every cell only looks at the primitives that can matter there"""
    out=np.empty(X.shape[0])
    for b in nb.prange(C.shape[0]):
        idx=np.empty(P.shape[0],np.int64); st=np.zeros(G.shape[0]+1,np.int64); c=0; e=np.empty(P.shape[0])
        for g in range(G.shape[0]):
            a0,a1=int(G[g,0]),int(G[g,1]); lo=1e3
            for j in range(a0,a1):
                e[j]=prim(P[j],C[b,0],C[b,1],C[b,2])
                if P[j,1]==0: lo=min(lo,e[j])
            for j in range(a0,a1):
                if P[j,1]==0: use=e[j]-lo<3.2*rad+2.5*P[j,2]+.003
                else: use=P[j,1]==2 or e[j]<3.2*rad+P[j,2]+.003
                if use: idx[c]=j; c+=1
            st[g+1]=c
        for i in range(cs[b],cs[b+1]): out[i]=combine(P,G,idx,st,X[i,0],X[i,1],X[i,2])
    return out
def mesh(f,h,smooth=1):
    """-> verts, faces (outward winding) of the displaced field at spacing h, evaluated only in blocks near the surface"""
    lo,hi=f.bounds(); B=8; nbk=np.ceil((hi-lo)/(h*B)).astype(int); c=np.stack(np.meshgrid(*[np.arange(m) for m in nbk],indexing='ij'),-1).reshape(-1,3)
    cd=f.base(lo+(c*B+B/2)*h); act=np.abs(cd)<h*B*.87*2.2+f.amp+.002
    vol=np.where(cd>0,1.,-1.).reshape(nbk)
    for a in range(3): vol=np.repeat(vol,B,a)
    vol=np.pad(vol,((0,1),)*3,mode='edge'); o=np.stack(np.meshgrid(*[np.arange(B+1)]*3,indexing='ij'),-1).reshape(-1,3); ac=c[act]
    for s in range(0,len(ac),3000):
        q=ac[s:s+3000]; I=(q[:,None]*B+o[None]).reshape(-1,3); d=evalblocks(lo+(q*B+B/2)*h,(o-B/2)*h,h*B*.87,f.P,f.G).ravel()
        if f.disp is not None:
            w=np.abs(d)<f.amp+h*3; d[w]+=f.disp(lo+I[w]*h)
        vol[I[:,0],I[:,1],I[:,2]]=d
    for a in range(3): t=np.moveaxis(vol,a,0); t[0]=1; t[-1]=1
    v,F,_,_=measure.marching_cubes(vol,0.,allow_degenerate=False); v=lo+v*h
    if smooth: v=taubin(v,F,smooth)
    return v,F.copy()
def taubin(v,F,it=1,l=.5,m=-.52):
    import scipy.sparse as sp
    n=len(v); e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); A=sp.coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr(); A.data[:]=1; L=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
    for _ in range(it):
        for q in(l,m): v=v+q*(L@v-v)
    return v
def biggest(v,F,keep=.02):
    """drop floating crumbs"""
    import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components as cc
    n,l=cc(sp.coo_matrix((np.ones(len(F)*2),(np.r_[F[:,0],F[:,1]],np.r_[F[:,1],F[:,2]])),(len(v),)*2),False); c=np.bincount(l[F[:,0]],minlength=n); ok=c[l[F[:,0]]]>c.max()*keep; F=F[ok]; u,i=np.unique(F,return_inverse=True); return v[u],i.reshape(-1,3)
# ---------------------------------------------------------------- noise
@nb.njit(cache=True)
def _h(i,j,k): n=(i*374761393+j*668265263+k*1274126177)&0xffffffff; n=((n^(n>>13))*1274126177)&0xffffffff; return ((n^(n>>16))&0xffff)/65535.
@nb.njit(parallel=True,cache=True)
def _noise(X):
    o=np.empty(len(X))
    for q in nb.prange(len(X)):
        x,y,z=X[q,0]+91.3,X[q,1]+47.1,X[q,2]+13.7; i,j,k=int(np.floor(x)),int(np.floor(y)),int(np.floor(z)); a,b,c=x-i,y-j,z-k; a=a*a*a*(a*(a*6-15)+10);b=b*b*b*(b*(b*6-15)+10);c=c*c*c*(c*(c*6-15)+10); s=0.
        for di in range(2):
            for dj in range(2):
                for dk in range(2): s+=_h(i+di,j+dj,k+dk)*(a if di else 1-a)*(b if dj else 1-b)*(c if dk else 1-c)
        o[q]=s*2-1
    return o
def noise(X,f): return _noise(np.ascontiguousarray(X*np.asarray(f,float),np.float64))
def fbm(X,f,o=4): f=np.asarray(f,float); return sum(noise(X+i*7.7,f*2**i)*.5**i for i in range(o))/1.9
@nb.njit(parallel=True,cache=True)
def _cell(X):
    """F1,F2,id of 3d cellular noise"""
    o=np.empty((len(X),3))
    for q in nb.prange(len(X)):
        x,y,z=X[q,0],X[q,1],X[q,2]; i,j,k=int(np.floor(x)),int(np.floor(y)),int(np.floor(z)); a=b=9.; w=0.
        for di in range(-1,2):
            for dj in range(-1,2):
                for dk in range(-1,2):
                    I,J,K=i+di,j+dj,k+dk; d=(I+_h(I,J,K)-x)**2+(J+_h(I+57,J+13,K)-y)**2+(K+_h(I,J+71,K+31)-z)**2
                    if d<a: b=a; a=d; w=_h(I+7,J+3,K+9)
                    elif d<b: b=d
        o[q,0]=np.sqrt(a); o[q,1]=np.sqrt(b); o[q,2]=w
    return o
def cell(X,f): return _cell(np.ascontiguousarray(X*np.asarray(f,float),np.float64))
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
