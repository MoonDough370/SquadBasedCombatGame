"""stage 2: atlas.py - unwrap every low piece into two atlases (body, sword), then rasterise: per texel piece, position, normal, tangent"""
import sys,os,glob,numpy as np,time,xatlas,numba as nb
W=os.environ['SK_WORK']
@nb.njit(cache=True)
def raster(uv,F,size,tid):
    bc=np.zeros((size,size,2),np.float32); best=np.full((size,size),-1e9,np.float32)
    for f in range(F.shape[0]):
        x0,y0=uv[F[f,0]]; x1,y1=uv[F[f,1]]; x2,y2=uv[F[f,2]]; d=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if abs(d)<1e-12: continue
        for y in range(max(0,int(min(y0,y1,y2)-2.5)),min(size,int(max(y0,y1,y2)+3.5))):
            for x in range(max(0,int(min(x0,x1,x2)-2.5)),min(size,int(max(x0,x1,x2)+3.5))):
                px,py=x+.5,y+.5; b=((px-x0)*(y2-y0)-(x2-x0)*(py-y0))/d; c=((x1-x0)*(py-y0)-(px-x0)*(y1-y0))/d; a=1-b-c; m=min(a,b,c)
                if m>=0: s=1.
                else:            # gutter: up to two texels outside, nearest edge wins
                    a2,b2,c2=max(a,0.),max(b,0.),max(c,0.); t=a2+b2+c2; a2/=t;b2/=t;c2/=t; qx=a2*x0+b2*x1+c2*x2; qy=a2*y0+b2*y1+c2*y2; e=np.sqrt((qx-px)**2+(qy-py)**2)
                    if e>2.2: continue
                    s=-e; b=b2; c=c2
                if s>best[y,x]: best[y,x]=s; tid[y,x]=f; bc[y,x,0]=b; bc[y,x,1]=c
    return bc
def vnormals(v,F):
    fn=np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]]); n=np.zeros_like(v); 
    for k in range(3):
        a,b,c=v[F[:,k]],v[F[:,(k+1)%3]],v[F[:,(k+2)%3]]; e,g=b-a,c-a; w=np.arccos(np.clip((e*g).sum(1)/(np.linalg.norm(e,axis=1)*np.linalg.norm(g,axis=1)+1e-15),-1,1))
        for q in range(3): n[:,q]+=np.bincount(F[:,k],fn[:,q]/(np.linalg.norm(fn,axis=1)+1e-15)*w,len(v))
    return n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-15)
def tangents(v,n,uv,F):
    """MikkTSpace per face corner, straight from Blender so the bake matches what engines rebuild"""
    import bpy; me=bpy.data.meshes.new('t'); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.astype(np.float32).ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(len(F),dtype=np.int32)*3); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool))
    u=me.uv_layers.new(name='UVMap'); q=uv[F.ravel()].copy(); q[:,1]=1-q[:,1]; u.uv.foreach_set('vector',q.astype(np.float32).ravel()); me.normals_split_custom_set_from_vertices(n.astype(np.float32)); me.calc_tangents(); t=np.empty(F.size*3,np.float32); s=np.empty(F.size,np.float32); me.loops.foreach_get('tangent',t); me.loops.foreach_get('bitangent_sign',s); assert len(me.loops)==F.size; return t.reshape(-1,3,3),s.reshape(-1,3)
def run(which,size,pad):
    t=time.time(); P=[]; 
    for f in sorted(glob.glob(W+'/p/*.npz')):
        d=np.load(f); m=str(d['mat']); n=str(d['name']); sw=n in('blade','hilt','grip')
        if sw==(which=='sword'): P.append((int(os.path.basename(f)[:3]),n,m,d['v'],d['F'],d['wi'],d['ww']))
    A=xatlas.Atlas(); 
    for i,n,m,v,F,*_ in P:
        s={'skull':1.55,'mandible':1.4,'teeth_u':1.6,'teeth_l':1.6,'eyes':.5,'discs':.55}.get(n,.6 if m=='sinew' else 1.15 if n[:2] in('mc','ph') else 1.); A.add_mesh((v*s*100).astype(np.float32),F.astype(np.uint32),(vnormals(v,F)).astype(np.float32))
    c=xatlas.ChartOptions(); c.max_cost=float(os.environ.get('MC','7')); c.normal_deviation_weight=float(os.environ.get('ND','1.4')); c.normal_seam_weight=1.; c.straightness_weight=3.; c.roundness_weight=.01; c.max_iterations=2; o=xatlas.PackOptions(); o.padding=pad; o.resolution=size; o.bilinear=True; o.bruteForce=False; A.generate(c,o); print(which,'charts',A.chart_count,'atlas',A.width,A.height,'util',A.utilization,'count',A.atlas_count,'%.0fs'%(time.time()-t),flush=True)
    V_,N_,U_,F_,WI,WW,PI,n0=[],[],[],[],[],[],[],0; sc=1/max(A.width,A.height)
    for k,(i,n,m,v,F,wi,ww) in enumerate(P):
        vm,ix,uv=A[k]; nn=vnormals(v,F); V_.append(v[vm]); N_.append(nn[vm]); U_.append(uv*np.array([A.width,A.height])*sc if uv.max()<=1.001 else uv*sc); F_.append(ix.astype(int)+n0); WI.append(wi[vm]); WW.append(ww[vm]); PI.append(np.full(len(ix),i)); n0+=len(vm)
    v,n,uv,F=map(np.vstack,(V_,N_,U_,F_)); T,sg=tangents(v,n,uv,F)
    np.savez(f'{W}/{which}.npz',T=T,sg=sg,v=np.vstack(V_),n=np.vstack(N_),uv=np.vstack(U_),F=np.vstack(F_),wi=np.vstack(WI),ww=np.vstack(WW),piece=np.concatenate(PI)); print(which,'verts',n0,'tris',sum(map(len,F_)),'uv max',np.vstack(U_).max(0),'%.0fs'%(time.time()-t))
if __name__=='__main__': run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
