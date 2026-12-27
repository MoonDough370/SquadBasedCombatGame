"""Tiny signed-distance sculpting kit: numba evaluator + sparse marching cubes."""
import numpy as np, numba as nb
from skimage import measure
RC,ELL,BOX,FCONE=0,1,2,3
ADD,SUB,INT=0,1,2
def V(*a): return np.array(a,float)
def nrm(v): v=np.asarray(v,float); return v/(np.linalg.norm(v)+1e-12)
def frame(x,up):
    """rows = local axes; x along first axis, up ~ third"""
    x=nrm(x); z=np.asarray(up,float); z=nrm(z-x*np.dot(x,z)); y=np.cross(z,x); return np.stack([x,y,z])
def rot(rx=0,ry=0,rz=0):
    a,b,c=np.radians([rx,ry,rz])
    X=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    Y=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]])
    Z=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]])
    return Z@Y@X
class Sculpt:
    def __init__(s): s.p=[]; s.g=[]; s.T=None
    def group(s,k=.01,op=ADD): s.g.append([len(s.p),k,op]); return s
    def xf(s,o=None,R=None,sc=1.): s.T=None if o is None else (np.asarray(o,float),R,sc)
    def _pt(s,p):
        p=np.asarray(p,float)
        if s.T is None: return p
        return s.T[0]+s.T[1]@(p*s.T[2])
    def _add(s,t,op,k,par):
        r=np.zeros(24); r[0]=t; r[1]=op; r[2]=max(k,1e-5); r[3:3+len(par)]=par; s.p.append(r)
    def rc(s,a,b,r1,r2,k=.03,op=ADD):
        q=1. if s.T is None else s.T[2]
        s._add(RC,op,k*q,[*s._pt(a),*s._pt(b),r1*q,r2*q])
    def _rt(s,t,c,r,k,R,op):
        """R: local->world columns"""
        R=np.eye(3) if R is None else R
        q=1.
        if s.T is not None: R=s.T[1]@R; q=s.T[2]
        s._add(t,op,k*q,[*s._pt(c),*(np.asarray(r,float)*q),*R.T.ravel()])
    def ell(s,c,r,k=.03,R=None,op=ADD): s._rt(ELL,c,r,k,R,op)
    def box(s,c,r,k=.03,R=None,op=ADD): s._rt(BOX,c,r,k,R,op)
    def mus(s,a,b,w,t,up,k=.02,ext=1.12,op=ADD):
        a=np.asarray(a,float); b=np.asarray(b,float)
        F=frame(b-a,up); s.ell((a+b)/2,(np.linalg.norm(b-a)/2*ext,w,t),k,F.T,op)
    def poly(s,pts,r,k=.01,op=ADD):
        pts=[np.asarray(p,float) for p in pts]; n=len(pts)
        r=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(np.atleast_1d(r))),np.atleast_1d(r))
        for i in range(n-1): s.rc(pts[i],pts[i+1],r[i],r[i+1],k,op)
    def pack(s):
        P=np.array(s.p); G=np.array([[g[0],(s.g[i+1][0] if i+1<len(s.g) else len(P)),g[1],g[2]] for i,g in enumerate(s.g)],float)
        return P,G
    def fn(s):
        return Field(*s.pack())
class Field:
    def __init__(s,P,G): s.P=P; s.G=G
    def __call__(s,X): return evalpts(np.ascontiguousarray(X,dtype=np.float64),s.P,s.G)
    def project(s,pts,it=6):
        p=np.array(pts,float)
        for _ in range(it): p=p-(s(p)[:,None]*grad(s,p,.0015))*.9
        return p,grad(s,p,.0015)
def curve(pts,n):
    """Catmull-Rom"""
    p=np.array(pts,float); p=np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]); out=[]
    m=len(p)-3
    for t in np.linspace(0,m-1e-9,n):
        i=int(t); u=t-i; a,b,c,d=p[i:i+4]
        out.append(.5*((2*b)+(-a+c)*u+(2*a-5*b+4*c-d)*u*u+(-a+3*b-3*c+d)*u**3))
    return np.array(out)
@nb.njit(fastmath=True,cache=True)
def smin(a,b,k):
    h=max(k-abs(a-b),0.)/k; return min(a,b)-h*h*k*.25
@nb.njit(fastmath=True,cache=True)
def smax(a,b,k): return -smin(-a,-b,k)
@nb.njit(fastmath=True,cache=True)
def prim(q,x,y,z):
    t=int(q[0]); 
    if t==0:
        ax,ay,az=q[3],q[4],q[5]; bx,by,bz=q[6]-ax,q[7]-ay,q[8]-az
        px,py,pz=x-ax,y-ay,z-az
        L=bx*bx+by*by+bz*bz+1e-12
        h=min(1.,max(0.,(px*bx+py*by+pz*bz)/L))
        return np.sqrt((px-bx*h)**2+(py-by*h)**2+(pz-bz*h)**2)-(q[9]+(q[10]-q[9])*h)
    px,py,pz=x-q[3],y-q[4],z-q[5]
    u=q[9]*px+q[10]*py+q[11]*pz; v=q[12]*px+q[13]*py+q[14]*pz; w=q[15]*px+q[16]*py+q[17]*pz
    a,b,c=q[6],q[7],q[8]
    if t==1:
        k0=np.sqrt((u/a)**2+(v/b)**2+(w/c)**2); k1=np.sqrt((u/a**2)**2+(v/b**2)**2+(w/c**2)**2)
        if k1<1e-9: return -min(a,b,c)
        return k0*(k0-1)/k1
    r=.2*min(a,b,c)
    dx,dy,dz=abs(u)-a+r,abs(v)-b+r,abs(w)-c+r
    return np.sqrt(max(dx,0)**2+max(dy,0)**2+max(dz,0)**2)+min(max(dx,dy,dz),0.)-r
@nb.njit(parallel=True,fastmath=True,cache=True)
def evalpts(X,P,G):
    n=X.shape[0]; out=np.empty(n,np.float32)
    for i in nb.prange(n):
        x,y,z=X[i,0],X[i,1],X[i,2]; res=1e3
        for g in range(G.shape[0]):
            d=1e3
            for j in range(int(G[g,0]),int(G[g,1])):
                e=prim(P[j],x,y,z); o=P[j,1]; k=P[j,2]
                if o==0: d=smin(d,e,k)
                elif o==1: d=smax(d,-e,k)
                else: d=smax(d,e,k)
            if G[g,3]==0: res=smin(res,d,G[g,2])
            elif G[g,3]==1: res=smax(res,-d,G[g,2])
            else: res=smax(res,d,G[g,2])
        out[i]=res
    return out
@nb.njit(parallel=True,fastmath=True,cache=True)
def evalblocks(C,O,rad,P,G):
    m=C.shape[0]; n=O.shape[0]; out=np.empty((m,n),np.float32)
    for b in nb.prange(m):
        cx,cy,cz=C[b,0],C[b,1],C[b,2]; idx=np.empty(P.shape[0],np.int64); st=np.zeros(G.shape[0]+1,np.int64); e=np.empty(P.shape[0]); c=0
        for g in range(G.shape[0]):
            a0,a1=int(G[g,0]),int(G[g,1]); lo=1e3
            for j in range(a0,a1):
                e[j]=prim(P[j],cx,cy,cz)
                if P[j,1]==0: lo=min(lo,e[j])
            for j in range(a0,a1):
                if P[j,1]==0:
                    if e[j]-lo<2.8*rad+2*P[j,2]+.01 and e[j]<3*rad+.09: idx[c]=j; c+=1
                elif e[j]<2.8*rad+P[j,2]+.03 or P[j,1]==2: idx[c]=j; c+=1
            st[g+1]=c
        for i in range(n):
            x,y,z=cx+O[i,0],cy+O[i,1],cz+O[i,2]; res=1e3
            for g in range(G.shape[0]):
                if st[g]==st[g+1]: continue
                d=1e3
                for q in range(st[g],st[g+1]):
                    j=idx[q]; v=prim(P[j],x,y,z); o=P[j,1]; k=P[j,2]
                    if o==0: d=smin(d,v,k)
                    elif o==1: d=smax(d,-v,k)
                    else: d=smax(d,v,k)
                if G[g,3]==0: res=smin(res,d,G[g,2])
                elif G[g,3]==1: res=smax(res,-d,G[g,2])
                else: res=smax(res,d,G[g,2])
            out[b,i]=res
    return out
def mesh(f,lo,hi,h,smooth=2,marg=1.6):
    """f(Nx3)->sd. returns verts, faces"""
    lo=np.asarray(lo,float); hi=np.asarray(hi,float); B=8
    nb_=np.ceil((hi-lo)/(h*B)).astype(int); n=nb_*B+1
    c=np.stack(np.meshgrid(*[np.arange(m) for m in nb_],indexing='ij'),-1).reshape(-1,3)
    cd=f(lo+(c*B+B/2)*h); act=np.abs(cd)<h*B*.87*marg+.004
    vol=np.repeat(np.repeat(np.repeat(np.where(cd>0,1.,-1.).reshape(nb_).astype(np.float32),B,0),B,1),B,2)
    vol=np.pad(vol,((0,1),)*3,mode='edge')
    o=np.stack(np.meshgrid(*[np.arange(B+1)]*3,indexing='ij'),-1).reshape(-1,3)
    ac=c[act]
    for s in range(0,len(ac),4000):
        I=(ac[s:s+4000,None]*B+o[None]).reshape(-1,3)
        vol[I[:,0],I[:,1],I[:,2]]=evalblocks(lo+(ac[s:s+4000]*B+B/2)*h,(o-B/2)*h,h*B*.87,f.P,f.G).ravel() if isinstance(f,Field) else f(lo+I*h)
    vol[0]=vol[-1]=1; vol[:,0]=vol[:,-1]=1; vol[:,:,0]=vol[:,:,-1]=1
    v,F,_,_=measure.marching_cubes(vol,0.,allow_degenerate=False)
    v=lo+v*h
    if smooth: v=taubin(v,F,smooth)
    return v,F[:,::-1].copy()
def taubin(v,F,it=2,l=.5,m=-.52):
    import scipy.sparse as sp
    n=len(v); e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]])
    A=sp.coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr(); A.data[:]=1
    D=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1)); L=D@A
    for _ in range(it):
        for q in (l,m): v=v+q*(L@v-v)
    return v
def normals(v,F):
    n=np.zeros_like(v); fn=np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]])
    for i in range(3): 
        for a in range(3): n[:,a]+=np.bincount(F[:,i],fn[:,a],len(v))
    return n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-12)
def grad(f,X,e=.002):
    g=np.stack([f(X+d)-f(X-d) for d in np.eye(3)*e],-1); return g/(np.linalg.norm(g,axis=1,keepdims=True)+1e-9)
# value noise -------------------------------------------------
@nb.njit(cache=True)
def _h(i,j,k):
    n=(i*374761393+j*668265263+k*1274126177)&0xffffffff; n=((n^(n>>13))*1274126177)&0xffffffff
    return ((n^(n>>16))&0xffff)/65535.
@nb.njit(parallel=True,cache=True)
def noise(X,f):
    o=np.empty(len(X))
    for q in nb.prange(len(X)):
        x,y,z=X[q,0]*f+91.3,X[q,1]*f+47.1,X[q,2]*f+13.7
        i,j,k=int(np.floor(x)),int(np.floor(y)),int(np.floor(z)); a,b,c=x-i,y-j,z-k
        a=a*a*(3-2*a);b=b*b*(3-2*b);c=c*c*(3-2*c); s=0.
        for di in range(2):
            for dj in range(2):
                for dk in range(2):
                    s+=_h(i+di,j+dj,k+dk)*(a if di else 1-a)*(b if dj else 1-b)*(c if dk else 1-c)
        o[q]=s*2-1
    return o
def fbm(X,f,o=4):
    X=np.ascontiguousarray(X,dtype=np.float64)
    return sum(noise(X+i*7.7,f*2**i)*.5**i for i in range(o))/1.9
