"""Fast ray-cast preview (embree + numpy GGX): quick.py out.jpg res name[:az[:scale[:tz[:el]]]] ... ; ~2 s a view"""
import numpy as np, sys, cv2, math
from embreex import rtcore_scene as rs
from embreex.mesh_construction import TriangleMesh
W='/home/user/work/units'
un=lambda a:a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-12)
def view(name,az=25,sc=None,tz=None,el=6,res=700,asp=.72,bg=(.052,.060,.075),M=None,maps=None):
    d=f'{W}/{name}'; M=M or dict(np.load(d+'/mesh.npz')); v,F=M['v'].astype(np.float32),M['F'].astype(np.int32); z1=v[:,2].max(); z0=v[:,2].min(); sc=sc or max(z1-z0,.3)*1.10; tz=(z1+z0)/2 if tz is None else tz
    T=maps or [cv2.imread(f'{d}/{f}.png').astype(np.float32)/255 for f in('col','nor','orm','msk')]; S=T[0].shape[0]
    H,Wd=res,int(res*asp); a,e=math.radians(az),math.radians(el); D=np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)]); R=np.array([math.cos(a),math.sin(a),0]); U=np.cross(D,R)
    SS=2; yy,xx=np.mgrid[0:H*SS,0:Wd*SS]; px=sc/(H*SS); O=np.array([0,0,tz])+D*9+R*((xx+.5-Wd*SS/2)*px)[...,None]-U*((yy+.5-H*SS/2)*px)[...,None]; O=O.reshape(-1,3).astype(np.float32); dr=np.tile(-D,(len(O),1)).astype(np.float32)
    s=rs.EmbreeScene(); TriangleMesh(s,v[F]); r=s.run(O,dr,query='INTERSECT',output=True); g=r['primID']; ok=g>=0; img=np.zeros((len(O),3)); yv=(yy/(H*SS)).reshape(-1,1); img[:]=np.array(bg)*(1.25-.9*yv)
    f=F[g[ok]]; b1,b2=r['u'][ok][:,None],r['v'][ok][:,None]; b0=1-b1-b2; mix=lambda A:A[f[:,0]]*b0+A[f[:,1]]*b1+A[f[:,2]]*b2; P=mix(v); N=un(mix(M['n'])); uv=mix(M['uv'])
    gn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); back=(gn@D)<0
    def smp(t): return cv2.remap(t,(uv[:,0]*S-.5).astype(np.float32).reshape(1,-1) if False else np.pad((uv[:,0]*S-.5).astype(np.float32),(0,(-len(uv))%4096)).reshape(-1,4096),np.pad((uv[:,1]*S-.5).astype(np.float32),(0,(-len(uv))%4096)).reshape(-1,4096),cv2.INTER_LINEAR).reshape(-1,3)[:len(uv)][:,::-1]
    col=smp(T[0])**2.2; nt=smp(T[1])*2-1; orm=smp(T[2]); ms=smp(T[3])[:,0]
    e1=v[f[:,1]]-v[f[:,0]]; e2=v[f[:,2]]-v[f[:,0]]; t=M['uv']; d1=t[f[:,1]]-t[f[:,0]]; d2=t[f[:,2]]-t[f[:,0]]; det=d1[:,:1]*d2[:,1:]-d2[:,:1]*d1[:,1:]; sg=np.sign(det); q1=e1; tt=un((e1*d2[:,1:]-e2*d1[:,1:])*sg); bb=un((e2*d1[:,:1]-e1*d2[:,:1])*sg)
    # +v is down in the image; the green channel points to -v
    n=un(tt*nt[:,:1]-bb*nt[:,1:2]+N*nt[:,2:]); n=np.where(((n@D)<0)[:,None]&back[:,None],-n,n)
    ao,ro,me=orm[:,0:1],np.clip(orm[:,1:2],.06,1),orm[:,2:3]; F0=.04*(1-me)+col*me; dif=col*(1-me); out=np.zeros_like(P)
    nv=np.clip(n@D,1e-3,1)[:,None]
    for L,E in(((-3,-4,5),(3.3,3.0,2.7)),((4,-2,2.5),(.75,.9,1.1)),((1.5,4,4),(2.4,2.3,2.2)),((-4,3,2),(.7,.85,1.05))):
        L=un(np.array(L,float)); Ld=un(L@np.stack([R,U,D]).T@np.stack([R,U,D])) if False else L; nl=np.clip(n@Ld,0,1)[:,None]; h=un(Ld+D); nh=np.clip(n@h,0,1)[:,None]; a2=ro**4; dd=a2/(np.pi*(nh*nh*(a2-1)+1)**2+1e-9); k=(ro+1)**2/8; G=1/((nl*(1-k)+k)*(nv*(1-k)+k)*4); Fr=F0+(1-F0)*(1-max(h@D,0))**5
        sh=np.asarray(s.run((P+N*.004).astype(np.float32),np.tile(Ld,(len(P),1)).astype(np.float32)))<0; sh=sh.reshape(-1,1); out+=np.array(E)*nl*sh*(dif/np.pi+np.minimum(dd*G,30)*Fr)
    rf=2*(n@D)[:,None]*n-D; up=rf[:,2:3]*.5+.5; env=(np.array([.05,.05,.055])*(1-up)+np.array([.42,.48,.58])*up)*(.55+.9*np.exp(-((rf[:,2:3]-.25)/(.12+ro*.6))**2)); amb=np.array([.10,.105,.11])*(1-n[:,2:3])/2*2+np.array([.30,.34,.40])*(n[:,2:3]*.5+.5); out+=ao*(dif*amb+env*(F0+(1-F0)*(1-ro)**2*(1-nv)**5*.8)*(1-.35*ro)); out=np.where((ms>.9)[:,None],col*3,out); img[ok]=out
    x=img*1.15; x=(x*(2.51*x+.03))/(x*(2.43*x+.59)+.14); im=(np.clip(x,0,1)**(1/2.2)).reshape(H*SS,Wd*SS,3); im=cv2.resize(im,(Wd,H),interpolation=cv2.INTER_AREA); return (im[...,::-1]*255).astype(np.uint8)
def sheet(out,res,views,per=6):
    ims=[]
    for a in views: q=a.split(':'); ims.append(view(q[0],*[None if x=='' else float(x) for x in q[1:]],res=res))
    n=min(len(ims),per); rows=[np.hstack(ims[i:i+n]+[np.zeros_like(ims[0])]*(n-len(ims[i:i+n]))) for i in range(0,len(ims),n)]; cv2.imwrite(out,np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,88])
if __name__=='__main__': sheet(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
