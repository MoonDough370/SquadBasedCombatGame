"""Torn cloth: two waist rags and a cape rag. Grid meshes with alpha-tested tears, skinned to the cloth chains, painted analytically."""
from field import *
from layout import CH,IX,NAMES
import surface as mats
TS=2048
def smooth_u(u,a,b): return ss(a,b,u)
def belt(q,o=.0): return V((.158+o)*np.sin(q),.012-(.104+o)*np.cos(q),1.024-.012*np.cos(q)+.012*np.sin(q))
def panel_front(u,v):       # u -1..1 to the creature's left, v 0..1 down
    q=u*.74*(1+.10*v); t=belt(q,.002+.004*(1-abs(u))); L=.50*v; fold=(.003+.017*v)*np.sin(u*7.5+1.1+.8*np.sin(v*2.4))+.006*v*np.sin(u*17+v*3); out=nrm(V(np.sin(q)*.7,-1,0)); return t+V(u*.022*v,0,-L)+out*(.004+.040*v**1.3*.8+fold)
def panel_back(u,v):
    q=np.pi-u*.86*(1+.08*v); t=belt(q,.002); L=.56*v; fold=(.003+.019*v)*np.sin(u*8.2+.4+.9*np.sin(v*2.1))+.006*v*np.sin(u*19+v*2); out=nrm(V(np.sin(q)*.6,1,0)); return t+V(u*.024*v,0,-L)+out*(.004+.045*v**1.2*.9+fold)
def panel_cape(u,v):
    x=.122+u*.092; z0=1.500-.028*abs(u-.1)**1.6+.004; top=V(x,.098+.018*(1-u*u)-.012*u,z0); fold=(.004+.022*v)*np.sin(u*6.8+2.0+.9*np.sin(v*2.8))+.007*v*np.sin(u*15+v*4); b=.028*np.sin(min(v*9,np.pi/2)); return top+V(.030*u*v+.010*v,b+.080*v**1.15+fold,-.88*v)
# name, surface, chains (u=-1 side, u=+1 side), width m, length m, columns, rows, pixel box
PANELS=[('ragf',panel_front,('ragf_r','ragf_l'),.24,.50,18,22,(8,8,580,1190)),('ragb',panel_back,('ragb_r','ragb_l'),.29,.56,20,24,(604,8,680,1310)),('cape',panel_cape,('cape_b','cape_a'),.24,.88,18,30,(1300,8,580,2030))]
def alpha_field(k,U,Vv):
    """signed metres inside the cloth: negative = torn away"""
    name,_,_,w,L,*_=PANELS[k]; x=U*w/2; y=Vv*L; X=np.stack([x+k*3.3,y,np.zeros_like(x)],-1).reshape(-1,3); N=lambda f,o=0:noise(X+o,f).reshape(U.shape)
    hem=L*(.80+.13*N(16)+.10*N(47,3))+.012*N(160,5)+.0035*N(620,8); d=hem-y                                 # ragged hem
    side=w/2*(.955)-np.abs(x)-.010*np.clip(Vv*1.3-.2,0,1)*(1+N(26,2))-.004*N(130,4)*Vv-.0016*np.abs(N(700,9))*Vv; d=np.minimum(d,side)
    for q,(c,t,wd) in enumerate({0:((-.45,.50,.012),(.12,.34,.016),(.62,.62,.010)),1:((-.60,.45,.014),(-.10,.55,.011),(.38,.38,.018)),2:((-.52,.52,.014),(-.02,.36,.017),(.48,.60,.013))}[k]):       # long tears up from the hem
        cx=(c+.10*N(11,20+q)+.03*N(70,30+q))*w/2; ww=wd*np.clip((Vv-t)/(1-t),0,1)**.7*1.5-.0012+(Vv<t)*-.02; d=np.minimum(d,np.abs(x-cx)-ww-.0014*np.abs(N(700,40)))
    c=cell(X+9,20 if k<2 else 16); h=(c[:,0]-.17-.10*c[:,2]).reshape(U.shape)*.05+.02*(c[:,2].reshape(U.shape)>.36)+.0016*N(500,50)+.03*np.clip(.28-Vv,0,1); return np.minimum(d,h)
def build():
    vs,uv,Fs,wi,ww,n0=[],[],[],[],[],0; I=np.zeros
    col=np.zeros((TS,TS,3))+np.array(mats.rgb(60,44,74)); al=np.zeros((TS,TS)); hgt=np.zeros((TS,TS)); ao=np.ones((TS,TS))
    for k,(name,fn,(cr,cl),w,L,nu,nv,(px,py,pw,ph)) in enumerate(PANELS):
        us,vv=np.linspace(-1,1,nu+1),np.linspace(0,1,nv+1); P=np.array([[fn(u,v) for u in us] for v in vv]); G=np.array([[j*(nu+1)+i,j*(nu+1)+i+1,(j+1)*(nu+1)+i+1,(j+1)*(nu+1)+i] for j in range(nv) for i in range(nu)])
        Uc,Vc=np.meshgrid(np.linspace(-1,1,nu*6+1),np.linspace(0,1,nv*6+1)); a=alpha_field(k,Uc,Vc)>-.001; keep=np.array([a[j*6:j*6+7,i*6:i*6+7].any() for j in range(nv) for i in range(nu)]); G=G[keep]; T=np.vstack([G[:,[0,3,2]],G[:,[0,2,1]]])
        if name!='ragf': T=T[:,::-1]
        n=len(P.reshape(-1,3)); U,Vq=np.meshgrid(us,vv); u_=U.ravel(); v_=Vq.ravel(); used=np.unique(T); rm=np.full(n,-1); rm[used]=np.arange(len(used)); vs.append(P.reshape(-1,3)[used]); uv.append(np.stack([(px+(u_*.5+.5)*pw)/TS,(py+v_*ph)/TS],1)[used]); Fs.append(rm[T]+n0); n0+=len(used)
        W=np.zeros((n,len(NAMES))); s=ss(-.75,.75,u_); at='pelvis' if name[0]=='r' else 'chest'; t=v_*3.15-.12              # chain rows
        for q in range(4):
            r=np.clip(1-np.abs(t-(q-.5)),0,1) if q else np.clip(.5-t,0,1); 
            if q==3: r=np.where(t>2.5,1,r)
            for c,m in((cr,1-s),(cl,s)): W[:,IX[at] if q==0 else IX[f'{c}{q}']]+=r*m
        W=W[used]; i=np.argsort(-W,1)[:,:4]; q=np.take_along_axis(W,i,1); wi.append(i.astype(np.uint8)); ww.append(q/q.sum(1,keepdims=True))
        # paint
        Y,X=np.mgrid[0:ph,0:pw]; Ux=(X+.5)/pw*2-1; Vx=(Y+.5)/ph; d=alpha_field(k,Ux,Vx); p3=np.stack([Ux*w/2+k*3.3,np.zeros_like(Ux),Vx*L],-1).reshape(-1,3); N=lambda f,o=0,oc=4:fbm(p3+o,f,oc).reshape(Ux.shape)
        fold=np.sin(Ux*(7.5+.6*k)+1.1+.8*np.sin(Vx*2.4)); a0=N(9); c=mats.mix(mats.rgb(72,48,86),mats.rgb(46,33,58),ss(-.45,.45,a0)); c=mats.mix(c,mats.rgb(104,86,106),ss(.0,.6,fold*.35+N(40,2))*.45)
        e=np.minimum(w/2*.955-np.abs(Ux*w/2),L*2); band=ss(.014,.0155,e)*(1-ss(.0265,.028,e)); band=np.maximum(band,ss(.030,.031,e)*(1-ss(.0335,.0345,e))); zig=ss(.0,.0012,np.abs(((Vx*L/.022)%1)-.5)*.022-np.abs(e-.0205)*.9); wear=ss(-.25,.25,N(60,7)+.25); c=mats.mix(c,mats.rgb(146,120,72),band*wear*.75*(1-.7*zig))      # worn border embroidery
        muck=np.clip(ss(.35,1.0,Vx+.30*N(22,3)+.08)*1.0+ss(.012,.0,d)*.35,0,1); c=mats.mix(c,mats.rgb(64,50,38),muck*.80); c=mats.mix(c,mats.rgb(58,20,14),ss(.30,.52,N(15,12))*.55); c=mats.mix(c,mats.rgb(28,22,24),ss(.1,.6,-fold*.6+.2*N(30,1))*.45)
        xx,yy=X*(w/pw),Y*(L/ph); weave=np.sin(xx*2*np.pi*560)*np.sin(yy*2*np.pi*560); thr=N(np.array([900,1,60]),3,2)*.5+N(np.array([60,1,900]),6,2)*.5; c=c*(1+.10*weave+.22*thr)[...,None]
        sl=np.s_[py:py+ph,px:px+pw]; col[sl]=np.clip(c,0,1); al[sl]=ss(-.0007,.0007,d); hgt[sl]=.00022*weave+.00035*thr+.0012*N(28,4)-.0010*ss(.006,0,d)+.0005*band*wear; ao[sl]=np.clip(.80+.20*fold,.5,1)
    # bleed colour under the cut-outs
    import cv2; m=(al>.02).astype(np.uint8); dst,lab=cv2.distanceTransformWithLabels(1-m,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); ys,xs=np.where(m); lut=np.zeros((lab.max()+1,2),int); lut[lab[ys,xs]]=np.stack([ys,xs],1); q=lut[lab]; col=np.where(m[...,None]>0,col,col[q[...,0],q[...,1]])
    px=.00042; gx=(np.roll(hgt,-1,1)-np.roll(hgt,1,1))/(2*px); gy=(np.roll(hgt,-1,0)-np.roll(hgt,1,0))/(2*px); nn=np.stack([-gx,gy,np.ones_like(gx)],-1); nn/=np.linalg.norm(nn,axis=-1,keepdims=True)
    return dict(v=np.vstack(vs),uv=np.vstack(uv),F=np.vstack(Fs),wi=np.vstack(wi),ww=np.vstack(ww)),dict(color=np.dstack([col,al]),normal=nn*.5+.5,orm=np.dstack([ao,np.full_like(ao,.93),np.zeros_like(ao)]))
if __name__=='__main__':
    import os,cv2; W=os.environ['SK_WORK']; m,t=build(); np.savez(W+'/cloth.npz',**m); os.makedirs(W+'/tex',exist_ok=True); u8=lambda a:np.clip(a*255+.5,0,255).astype(np.uint8)
    cv2.imwrite(W+'/tex/cloth_color.png',u8(t['color'])[...,[2,1,0,3]]); cv2.imwrite(W+'/tex/cloth_normal.png',u8(t['normal'])[...,::-1]); cv2.imwrite(W+'/tex/cloth_orm.png',u8(t['orm'])[...,::-1]); print('cloth',len(m['v']),len(m['F']))
