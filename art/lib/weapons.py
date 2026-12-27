"""Weapons, in canonical pose: grip at the hand socket, shaft along +Z, edge towards -Y."""
from armory import *
class Arms(Gear):
    def P(s,side='r'): return s.J['wpn_'+side].copy()
    def B(s,side): return 'wpn_'+side
    def shaft(s,side,z0,z1,r,mat,seg=7,px=.8,taper=1.,rows=3,name='shaft',bone=None,x=0,y=0,flat=1.):
        o=s.P(side); pr=prof((0,r),(1,r*taper)); s.u.plate(name,loft([o+V(x,y,z0),o+V(x,y,(z0+z1)/2),o+V(x,y,z1)],pr,lambda v:pr(v)*flat,(1,0,0)),seg,rows,mat,bone or s.B(side),closed=True,t=0,px=px,caps=('v0','v1'))
    def wrap(s,side,z0,z1,r,mat=M.dk_leather,px=1.,seg=8,bone=None): s.shaft(side,z0,z1,r,M.wraps(mat,.018,.0022,.3),seg=seg,px=px,rows=1,name='wrap',bone=bone)
    def blade(s,side,z0,L,w,t,mat=M.steel_bright,prof_=None,curve_=0.,px=1.3,fuller=True,ricasso=0.,edge2=True,n=1.15,rows=8,name='blade',bone=None,pat=None,dirn=1):
        """w,t half width / half thickness; prof_(v) width factor; curve_ bends the blade backwards (+y)"""
        o=s.P(side); f=prof_ or prof((0,1),(.55,.86),(.85,.62),(.95,.36),(1,.02)); C_=[o+V(0,curve_*(q**2),z0+L*q) for q in np.linspace(0,1,9)]
        def bm(c):
            r=dict(mat(c)); e=np.abs(np.cos(c.U*2*np.pi)); fl=ss(np.abs(np.cos(c.U*2*np.pi)),.30,.18)*ss(c.W,.72,.64)*ss(c.W,.0,.03) if fuller else 0*e; ed=ss(e,.80,.93); r['h']=r['h']-.0022*fl; r['col']=np.clip(r['col']*(1-.28*fl+.16*ed)[:,None],0,1); r['rough']=r['rough']-.08*ed+.08*fl; r['grime']=r.get('grime',0)+.25*fl
            if pat is not None: k=pat(c)*(1-ed); r['col']=r['col']*(1-.5*k)[:,None]; r['h']=r['h']-.0008*k; r['rough']=r['rough']+.1*k
            return r
        s.u.plate(name,loft(C_,lambda v:w*f(v),lambda v:t*np.maximum(f(v),.12)**.7,(0,1,0),n=n),8,rows,bm,bone or s.B(side),closed=True,t=0,px=px,vs=np.r_[np.linspace(0,.8,rows-2),.92,1] if rows>5 else None)
    def guard(s,side,z,w,r,mat,droop=0.,px=1.,flat=1.4,bone=None,bulb=1.5,name='guard'):
        o=s.P(side); pts=[o+V(0,y*w,z+droop*abs(y)**1.8) for y in np.linspace(-1,1,7)]; pr=prof((0,r*bulb),(.12,r),(.5,r*1.25),(.88,r),(1,r*bulb)); s.u.plate(name,loft(pts,pr,lambda v:pr(v)*flat*.8,(0,0,1),n=2.6),7,8,mat,bone or s.B(side),closed=True,t=0,px=px,caps=('v0','v1'))
    def ball(s,side,z,r,mat,bone=None,sq=1.,name='pommel',px=1.,y=0,x=0,seg=9,rows=6): o=s.P(side)+V(x,y,z); a=np.linspace(-1,1,7); s.u.plate(name,lambda u,v:o+np.stack([r*np.cos((np.asarray(v)-.5)*np.pi)*np.cos(np.asarray(u)*2*np.pi)*sq,r*np.cos((np.asarray(v)-.5)*np.pi)*np.sin(np.asarray(u)*2*np.pi),r*np.sin((np.asarray(v)-.5)*np.pi)+0*np.asarray(u)],-1),seg,rows,mat,bone or s.B(side),closed=True,t=0,px=px)
    # --- swords
    def sword(s,side='r',L=.80,w=.026,style='arming',mat=M.steel_bright,fit=M.gold,grip=M.dk_leather,k=1.,bone=None,two=False):
        g=(.17 if two else .055)*k; b=bone
        if style in('arming','great'): s.blade(side,.058*k,L,w,.0052*k,mat,bone=b); s.guard(side,.050*k,(.105 if not two else .15)*k,.0085*k,fit,-.012 if two else .010,bone=b); s.ball(side,-g-.028*k,.021*k,fit,b,.6)
        elif style=='elf': s.blade(side,.055*k,L,w*.85,.0048*k,mat,prof((0,.62),(.12,.80),(.55,1.05),(.78,.95),(.93,.5),(1,.02)),curve_=.10*L,bone=b,pat=M.scrolls(44)); s.guard(side,.048*k,.075*k,.0065*k,fit,.045*k,bone=b); s.ball(side,-g-.022*k,.015*k,fit,b,.8)
        elif style=='falchion': s.blade(side,.055*k,L,w*1.1,.0052*k,mat,prof((0,.75),(.5,1.),(.78,1.45),(.90,1.15),(1,.03)),curve_=-.03,bone=b,fuller=False); s.guard(side,.048*k,.075*k,.0085*k,fit,bone=b); s.ball(side,-g-.024*k,.019*k,fit,b)
        elif style=='notched': s.blade(side,.055*k,L,w,.0055*k,mat,lambda v:prof((0,1),(.7,.92),(.9,.6),(1,.03))(v)*(1-.12*(np.sin(np.asarray(v)*31)>.72)-.10*(np.sin(np.asarray(v)*47+1)>.85)),bone=b,rows=16); s.guard(side,.048*k,.085*k,.009*k,fit,bone=b); s.ball(side,-g-.026*k,.019*k,fit,b)
        elif style=='wight': s.blade(side,.058*k,L,w,.0062*k,mat,prof((0,1.25),(.06,.86),(.5,.92),(.80,1.10),(.93,.62),(1,.02)),bone=b,pat=M.knot(40)); s.guard(side,.050*k,.145*k,.010*k,fit,.050*k,bone=b); s.ball(side,-g-.030*k,.024*k,fit,b,.7)
        elif style=='choppa': s.blade(side,.060*k,L,w*1.5,.0075*k,mat,prof((0,.55),(.25,.80),(.62,1.12),(.86,1.42),(.93,1.10),(1,.45)),curve_=-.05,fuller=False,bone=b,n=1.5); s.spike('chsp',s.P(side)+V(0,.05*k,.060*k+L*.80),(0,1,.35),.016*k,.085*k,mat,b or s.B(side))
        s.wrap(side,-g-.010*k,.045*k,.0155*k,grip,bone=b)
    # --- axes: outline swept from the haft (y=0) to the edge (y=-R)
    def axehead(s,side,z,R,h0,h1,t,mat,trim=None,back=None,curve_=.25,beard=0.,px=1.3,bone=None,sg=-1,name='axeh',pat=None,edge=.80):
        o=s.P(side)+V(0,0,z); hp=prof((0,h0),(.35,h0*1.15+.15*(h1-h0)),(.75,h0+.72*(h1-h0)),(1,h1)); tp=prof((0,t),(.5,t*.62),(.85,t*.30),(1,.0008))
        def fn(u,v):
            u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); th=u*2*np.pi; c=np.cos(th); q=pw(c,.8); H=hp(v); zz=q*H-beard*H*.55*v**1.5*(q<0)*0-beard*v**1.4*h1*.5; y=sg*(R*v-curve_*R*(np.abs(q)**2.2)*v**3); y=y; x=tp(v)*pw(np.sin(th),.55); return o+np.stack([x,y,zz],-1)
        def am(c):
            r=dict(mat(c)); e=ss(c.W,edge,edge+.05); r['col']=np.clip(r['col']*(1+.35*e)[:,None],0,1); r['rough']=r['rough']-.10*e; r['h']=r['h']-.0012*np.exp(-((c.W-edge)/.015)**2); r['grime']=r.get('grime',0)*(1-e)
            if pat is not None: k=pat(c)*ss(c.W,.12,.2)*(1-ss(c.W,edge-.12,edge-.05)); r=mix(r,trim(c),k) if trim is not None else r; r['h']=r['h']+.0010*k
            return r
        s.u.plate(name,fn,12,6,am,bone or s.B(side),closed=True,t=0,px=px,ref=o+V(0,sg*R*.5,0))
        if back=='spike': s.spike(name+'b',o+V(0,-sg*t*.5,0),(0,-sg,.12),t*1.15,R*.75,mat,bone or s.B(side),px=1.)
        elif back=='hammer': s.shaftblock(side,z,sg*-1,R*.42,h0*.95,t*1.25,mat,bone=bone)
        elif back=='double': s.axehead(side,z,R,h0,h1,t,mat,trim,None,curve_,beard,px*.8,bone,-sg,name+'2',pat,edge)
        s.shaft(side,z-h0*1.25,z+h0*1.25,t*1.25,trim or mat,seg=8,px=.9,rows=1,name=name+'s',bone=bone)
    def shaftblock(s,side,z,sg,L,h,w,mat,px=1.2,bone=None,name='block',trim=None,disp=None,n=5.):
        o=s.P(side)+V(0,0,z); s.u.plate(name,loft([o,o+V(0,sg*L*.5,0),o+V(0,sg*L,0)],prof((0,w*.9),(.45,w*.9),(.55,w*1.12),(1,w*1.12)),prof((0,h*.9),(.45,h*.9),(.55,h*1.1),(1,h*1.1)),(1,0,0),n=n),12,6,mat,bone or s.B(side),closed=True,t=0,px=px,caps=('v1','v0'),disp=disp,trim=('v1',) if trim else (),tmat=trim,bw=.010)
    def axe(s,side='r',L=.70,mat=M.steel,haft=M.oak_wood,fit=M.gold,style='one',k=1.,lower=.10,grip=M.dk_leather,bone=None):
        top=L-lower; s.shaft(side,-lower*k,top*k,.0145*k,haft,bone=bone); z=(top-.07)*k
        if style=='one': s.axehead(side,z,.155*k,.030*k,.095*k,.016*k,mat,fit,'spike',bone=bone,beard=.35)
        elif style=='dwarf': s.axehead(side,z,.165*k,.036*k,.105*k,.020*k,mat,fit,'hammer',bone=bone,curve_=.12,beard=.2,pat=M.knot(30))
        elif style=='crude': s.axehead(side,z,.175*k,.030*k,.115*k,.017*k,mat,M.black_iron,'spike',bone=bone,curve_=.20,beard=.5)
        elif style=='double': s.axehead(side,z,.20*k,.034*k,.150*k,.019*k,mat,fit,'double',bone=bone,curve_=.30,pat=M.knot(24))
        elif style=='bone': s.axehead(side,z,.16*k,.026*k,.100*k,.018*k,M.bone(),M.br_leather,None,bone=bone,curve_=.2,beard=.3)
        s.wrap(side,-lower*k*.8,.05*k,.0168*k,grip,bone=bone); s.ball(side,-lower*k,.019*k,fit,bone,name='butt',seg=7,rows=3)
    def greataxe(s,**q): s.axe('r',L=q.pop('L',1.45),lower=q.pop('lower',.45),**q)
    def mace(s,side='r',L=.62,k=1.,mat=M.steel,haft=M.dark_wood,style='flanged',fit=M.gold,bone=None):
        s.shaft(side,-.10*k,(L-.10)*k,.0135*k,haft if style!='flanged' else mat,bone=bone); z=(L-.12)*k; b=bone or s.B(side)
        if style=='flanged':
            s.ball(side,z,.036*k,mat,bone,name='mh')
            for i in range(6): a=i*np.pi/3; d=V(np.cos(a),np.sin(a),0); o=s.P(side)+V(0,0,z); s.u.plate(f'fl{i}',(lambda d:lambda u,v:o+d*((.020+.050*np.sin(np.clip(np.asarray(v),0,1)*np.pi)**.6*(1-np.abs(np.asarray(u)*2-1)))*k)[...,None]+V(0,0,1)*((np.asarray(v)-.5)*.13*k)[...,None]+np.cross(d,V(0,0,1))*((np.asarray(u)-.5)*.012*k)[...,None])(d),2,4,mat,b,t=0,px=.6,ref=o,two=False)
        elif style=='spiked':
            s.ball(side,z,.052*k,mat,bone,name='mh',seg=10,rows=6); o=s.P(side)+V(0,0,z)
            for i in range(9): a=i*2.4; h=1-2*(i+.5)/9; d=V(np.sqrt(1-h*h)*np.cos(a),np.sqrt(1-h*h)*np.sin(a),h); s.spike(f'ms{i}',o+d*.045*k,d,.011*k,.050*k,mat,b,seg=5,rows=2,px=.6)
        s.wrap(side,-.09*k,.05*k,.0165*k,bone=bone); s.ball(side,-.11*k,.017*k,fit,bone,name='butt',seg=7,rows=3)
    def hammer(s,side='r',L=1.35,lower=.42,k=1.,mat=M.steel,fit=M.bronze,haft=M.oak_wood,big=1.,pat=None):
        s.shaft(side,-lower*k,(L-lower)*k,.0175*k,haft); z=(L-lower-.07)*k; d=(lambda c:.0014*pat(c)*ss(c.W,.55,.62)) if pat else None
        s.shaftblock(side,z,-1,.125*k*big,.060*k*big,.056*k*big,mat,name='hh',trim=fit,disp=d); s.shaftblock(side,z,1,.125*k*big,.060*k*big,.056*k*big,mat,name='hh2',trim=fit,disp=d); s.shaft(side,z-.075*k*big,z+.080*k*big,.026*k*big,fit,seg=8,rows=1,name='hc'); s.spike('ht',s.P(side)+V(0,0,z+.07*k*big),(0,0,1),.018*k,.085*k,mat,s.B(side)); s.wrap(side,-lower*k*.95,-lower*k*.35,.0205*k); s.wrap(side,-.07*k,.08*k,.0205*k); s.ball(side,-lower*k,.027*k,fit,name='butt',seg=8,rows=4)
    def club(s,side='r',L=1.6,k=1.,mat=M.bog_wood,studs=M.iron,r=.10):
        o=s.P(side); pr=prof((0,r*.30),(.3,r*.34),(.65,r*.80),(.88,r),(1,r*.62)); s.u.plate('club',loft([o+V(0,0,-.25*k),o+V(.0,.01,.2*k),o+V(.02,-.02,L*.6*k),o+V(0,0,L*k)],lambda v:pr(v)*(1+.07*np.sin(np.asarray(v)*23)),pr,(1,0,0)),11,11,mat,s.B(side),closed=True,t=0,px=.8,caps=('v0','v1'))
        for i in range(11): a=i*2.4; z=L*(.55+.40*i/11)*k; d=V(np.cos(a),np.sin(a),.1); s.spike(f'cs{i}',o+V(0,0,z)+d*r*.82,d,r*.16,r*.75,studs,s.B(side),seg=5,rows=2,px=.5)
        for z in(.62,.88): s.shaft(side,L*k*z-.03,L*k*z+.03,r*(1.0 if z>.7 else .86),studs,seg=11,rows=1,name=f'cb{z}',px=.7)
    # --- pole arms
    def spear(s,side='r',L=2.2,lower=.80,mat=M.steel_bright,haft=M.ash_wood,fit=M.steel,style='leaf',k=1.,pennon=None):
        top=(L-lower)*k; s.shaft(side,-lower*k,top,.0145*k,haft,rows=4,px=.6); 
        if style=='leaf': s.blade(side,top-.02,.27*k,.030*k,.0065*k,mat,prof((0,.35),(.25,1),(.6,.75),(1,.02)),fuller=False,rows=6)
        elif style=='elf': s.blade(side,top-.02,.40*k,.026*k,.0060*k,mat,prof((0,.35),(.18,.9),(.35,1),(.7,.7),(1,.02)),fuller=False,rows=7,pat=M.scrolls(50)); s.guard(side,top+.02,.060*k,.0060*k,fit,.055*k,name='sg')
        elif style=='halberd': s.blade(side,top-.02,.36*k,.017*k,.0095*k,mat,prof((0,1),(.7,.7),(1,.05)),fuller=False,rows=5); s.axehead(side,top-.13*k,.185*k,.034*k,.115*k,.015*k,mat,fit,'spike',curve_=-.10,beard=.1); 
        elif style=='glaive': s.blade(side,top-.03,.62*k,.036*k,.0062*k,mat,prof((0,.6),(.3,.85),(.7,1.12),(.9,.75),(1,.03)),curve_=.12,fuller=False,rows=8,pat=M.scrolls(44)); s.guard(side,top,.055*k,.0070*k,fit,.02,name='sg')
        elif style=='crude': s.blade(side,top-.02,.30*k,.034*k,.0080*k,mat,prof((0,.4),(.2,1.1),(.55,.7),(1,.03)),fuller=False,rows=6); s.guard(side,top+.03,.055*k,.0085*k,mat,-.05*k,name='sg')
        elif style=='lance': s.u.plate('vamp',loft([s.P(side)+V(0,0,.09*k),s.P(side)+V(0,0,.13*k),s.P(side)+V(0,0,.30*k)],prof((0,.075*k),(.2,.060*k),(1,.020*k)),prof((0,.075*k),(.2,.060*k),(1,.020*k)),(1,0,0)),12,4,mat,s.B(side),closed=True,px=.8,trim=('v0',),tmat=fit); s.blade(side,top-.02,.17*k,.022*k,.010*k,mat,prof((0,.5),(.3,1),(1,.02)),fuller=False,rows=5)
        s.shaft(side,top-.10*k,top+.02*k,.019*k,fit,seg=8,rows=1,name='sock'); s.shaft(side,-lower*k-.05*k,-lower*k+.03,.0165*k,fit,seg=7,rows=1,name='butt',taper=1.); s.wrap(side,-.09*k,.09*k,.0172*k)
        if pennon is not None:
            o=s.P(side)+V(0,0,top-.14*k); s.u.plate('pennon',lambda u,v:o+np.stack([.018*np.sin(np.asarray(u)*7)*np.asarray(u),.015+.42*k*np.asarray(u),-(.17*(1-np.asarray(v))+.0)*k*(1-.75*np.asarray(u))-.05*np.asarray(u)**2],-1),8,3,pennon,s.B(side),t=0,two=True,px=.9,ref=o+V(1,0,0))
    def staff(s,L=1.9,lower=.75,haft=M.dark_wood,head='skull',mat=M.bone(),orb=(.45,1.,.55),fit=M.gold):
        side='r'; top=L-lower; s.shaft(side,-lower,top,.0165,haft,rows=5); o=s.P(side); s.wrap(side,-.09,.09,.0195)
        if head=='skull': s.skull_orn(o+V(0,-.01,top+.10),.95,s.B(side),mat=mat,tris=700); [s.horn(f'sth{i}',[o+V(sg*.05,.03,top+.15),o+V(sg*.13,.03,top+.20),o+V(sg*.15,.0,top+.32)],.020,M.horn(),s.B(side),rows=6,seg=7) for i,sg in enumerate((1,-1))]
        else:
            s.ball(side,top+.10,.045,M.glow(orb),name='orb',seg=12,rows=8)
            for i in range(4): a=i*np.pi/2+.4; d=V(np.cos(a),np.sin(a),0); s.horn(f'stc{i}',[o+V(0,0,top-.02),o+d*.055+V(0,0,top+.04),o+d*.062+V(0,0,top+.12),o+d*.015+V(0,0,top+.21)],.012,haft if head=='wood' else fit,s.B(side),rows=6,seg=6)
    # --- ranged
    def bow(s,k=1.,mat=M.ash_wood,fit=M.dk_leather,recurve=.10,H=.78,brace=.17,arrow=True,style='long',horn_=None):
        """left hand; string and arrow follow aux/prop"""
        o=s.P('l'); s.J['aux']=o+V(0,brace*k,0); s.J['prop']=o+V(0,brace*k,0); s.r.head_pos[IX['aux']]=s.J['aux']; s.r.head_pos[IX['prop']]=s.J['prop']
        pts=[]; 
        for q in np.linspace(-1,1,15): a=abs(q); y=brace*k*(a**1.8)*1.0-recurve*k*max(0,a-.72)**1.2*3.2; pts.append(o+V(0,y,q*H*k))
        tip=pts[-1]; pr=prof((0,.0065*k),(.2,.0105*k),(.44,.0135*k),(.5,.0165*k),(.56,.0135*k),(.8,.0105*k),(1,.0065*k)); s.u.plate('bow',loft(pts,lambda v:pr(v)*1.35,pr,(1,0,0),n=2.4),7,20,mat,'wpn_l',closed=True,t=0,px=1.,caps=('v0','v1')); s.shaft('l',-.06*k,.06*k,.0185*k,M.wraps(fit,.014,.002,.3),seg=8,rows=1,name='bgrip',bone='wpn_l')
        a=s.J['aux']; 
        for i,(t) in enumerate((tip,pts[0])): s.u.plate(f'string{i}',loft([t,(t+a)/2,a],.0022*k,.0022*k,(1,0,0)),4,2,M.flat((.75,.70,.58),.8),lambda p,t=t:(lambda q:{'wpn_l':1-q,'aux':q})(np.clip(np.linalg.norm(p-t,axis=1)/np.linalg.norm(a-t),0,1)),closed=True,t=0,px=.5)
        if arrow: s.arrow(a,'prop',k)
    def arrow(s,a,bone,k=1.,L=.74):
        s.u.plate('arrow',loft([a,a+V(0,-L*.5*k,0),a+V(0,-L*k,0)],.0042*k,.0042*k,(1,0,0)),5,1,M.ash_wood,bone,closed=True,t=0,px=.5); s.u.plate('arrowh',loft([a+V(0,-L*k+.01,0),a+V(0,-L*k-.03*k,0),a+V(0,-L*k-.065*k,0)],prof((0,.004),(.3,.013*k),(1,.0005)),prof((0,.004),(.3,.004*k),(1,.0005)),(1,0,0)),4,3,M.steel,bone,closed=True,t=0,px=.6)
        for i in range(3): an=i*2.094+.5; d=V(np.cos(an),0,np.sin(an)); s.u.plate(f'fl{i}',(lambda d:lambda u,v:a+V(0,-1,0)*((.02+.13*np.asarray(v))*k)[...,None]+d*(np.asarray(u)*.020*k*np.sin(np.clip(np.asarray(v)*.8+.2,0,1)*np.pi)**.5)[...,None])(d),1,2,M.flat((.72,.68,.6),.85),bone,t=0,two=True,px=.6)
    def quiver(s,mat=M.br_leather,hip=False,k=1.,fit=M.gold):
        J=s.J; z=J['uparm_l'][2]; y=s.yc(z)+.135*s.g; 
        if hip: a,b=V(-.19*s.W,.05,s.r.leg-.36*s.k),V(-.17*s.W,.10,s.r.leg+.06); bn=('mix',{'pelvis':.75,'thigh_r':.25})
        else: a,b=V(.09*s.W,y,z-.46*s.k),V(-.12*s.W,y+.015,z+.06*s.k); bn='chest'
        ax=nrm(b-a); s.u.plate('quiver',loft([a,lerp3(a,b,.5),b],prof((0,.036*k),(1,.050*k)),prof((0,.030*k),(1,.040*k)),(1,0,0)),10,4,mat,bn,closed=True,t=.004,rim=('v1',),px=1.,trim=('v0','v1'),tmat=fit,bw=.012,caps=('v0',))
        for i in range(6): d=V(.022*np.cos(i*2.4)*(i/6)**.5,.018*np.sin(i*2.4),0)*k*1.4; p=b+d; s.u.plate(f'qa{i}',loft([p-ax*.03,p+ax*.05,p+ax*(.13+.015*(i%3))],prof((0,.003),(.45,.004),(.5,.011),(1,.009)),prof((0,.003),(.45,.004),(.5,.004),(1,.003)),nrm(V(np.cos(i),np.sin(i),.2))),5,4,M.flat((.68,.62,.52) if i%2 else (.5,.14,.10),.85),bn,closed=True,t=0,px=.5)
    def crossbow(s,k=1.,mat=M.oak_wood,fit=M.steel,trim=M.bronze):
        o=s.P('r'); b='wpn_r'; s.u.plate('stock',loft([o+V(0,.30*k,-.035*k),o+V(0,.12*k,.015*k),o+V(0,-.02,.055*k),o+V(0,-.46*k,.058*k)],prof((0,.019*k),(.35,.018*k),(1,.016*k)),prof((0,.040*k),(.25,.026*k),(.5,.024*k),(1,.018*k)),(1,0,0),n=3.2),8,7,mat,b,closed=True,t=0,px=1.,caps=('v0','v1'))
        pts=[o+V(x*.34*k,-.40*k+.13*k*abs(x)**1.7,.062*k) for x in np.linspace(-1,1,11)]; pr=prof((0,.008*k),(.5,.017*k),(1,.008*k)); s.u.plate('prod',loft(pts,lambda v:pr(v)*.6,pr,(0,1,0),n=2.6),6,12,fit,b,closed=True,t=0,px=.9,caps=('v0','v1')); n_=o+V(0,-.16*k,.080*k)
        for i,t in enumerate((pts[0],pts[-1])): s.tubez(f'xs{i}',[t,(t+n_)/2,n_],.0028*k,M.flat((.7,.66,.55),.8),b,seg=4,rows=1,px=.4)
        s.arrow(n_,'prop',k,.34); s.tubez('stir',[o+V(-.04*k,-.45*k,.055*k),o+V(-.045*k,-.53*k,.055*k),o+V(.045*k,-.53*k,.055*k),o+V(.04*k,-.45*k,.055*k)],.0065*k,fit,b,seg=5,rows=6,px=.6); s.shaft('r',-.05*k,.03*k,.015*k,mat,rows=1,name='xg'); s.J['prop']=n_; s.r.head_pos[IX['prop']]=n_
    def handgun(s,k=1.,mat=M.oak_wood,fit=M.steel_dark,trim=M.bronze):
        o=s.P('r'); b='wpn_r'; s.u.plate('stock',loft([o+V(0,.36*k,-.055*k),o+V(0,.16*k,.0),o+V(0,.0,.045*k),o+V(0,-.50*k,.050*k)],prof((0,.022*k),(.3,.020*k),(1,.018*k)),prof((0,.052*k),(.22,.030*k),(.45,.026*k),(1,.019*k)),(1,0,0),n=3.),8,7,mat,b,closed=True,t=0,px=1.,caps=('v0','v1')); 
        s.u.plate('barrel',loft([o+V(0,.04*k,.080*k),o+V(0,-.35*k,.080*k),o+V(0,-.72*k,.080*k)],prof((0,.021*k),(.88,.017*k),(.93,.025*k),(1,.027*k)),prof((0,.021*k),(.88,.017*k),(.93,.025*k),(1,.027*k)),(1,0,0),n=2.6),10,7,fit,b,closed=True,t=.012,rim=('v1',),px=1.1,trim=('v1',),tmat=trim,bw=.02)
        for y in(-.12,-.34): s.u.plate(f'gb{y}',loft([o+V(0,(y+.012)*k,.066*k),o+V(0,(y-.012)*k,.066*k)],.026*k,.038*k,(1,0,0),n=2.6),10,1,trim,b,closed=True,t=.003,px=.7)
        s.disc('lock',o+V(.020*k,.02*k,.055*k),(1,0,0),.022*k,.010*k,trim,b,seg=10,pat=True); s.shaft('r',-.05*k,.03*k,.016*k,mat,rows=1,name='xg')
    # --- shields: face normal -Y, centre at the left hand socket
    def shield(s,outline,mat,back=M.oak_wood,rim=M.steel,bulge=.05,k=1.,seg=28,rings=5,px=1.4,boss=None,bossr=.075,rimr=.011,dz=0.,curve_=0.,edge=.012,paint=None,grip=True):
        """outline(th)->(x,z) for th in 0..2pi"""
        o=s.P('l')+V(0,-.055*k,dz)
        def srf(yoff):
            def fn(u,v):
                u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); x,z=outline(u*2*np.pi); r=1-v; x,z=x*r*k,z*r*k; y=-bulge*k*(1-r**2)+curve_*(x/k)**2*k+yoff; return o+np.stack([x,y,z],-1)
            return fn
        s.u.plate('shield',srf(0.),seg,rings,mat,'wpn_l',closed=True,t=0,px=px,ref=o+V(0,1,0)); s.u.plate('shieldb',srf(edge*k),seg,3,back,'wpn_l',closed=True,t=0,px=.55,ref=o-V(0,1,0))
        f=srf(edge*.5*k)
        def rfn(u,v): p=f(v,np.zeros_like(v)); e=2e-3; T=un(f((np.asarray(v)+e)%1,np.zeros_like(v))-f((np.asarray(v)-e)%1,np.zeros_like(v))); n=np.array([0,-1.,0]); q=np.cross(T,n); th=np.asarray(u)*2*np.pi; return p+n*(rimr*k*np.cos(th))[...,None]+un(q)*(rimr*k*np.sin(th))[...,None]
        s.u.plate('shrim',rfn,5,seg,rim,'wpn_l',closed=True,t=0,px=.9); s.fixring()
        if boss is not None: s.disc('boss',o+V(0,-bulge*k-.002,0),(0,-1,0),bossr*k,bossr*.62*k,boss,'wpn_l',seg=16,rings=4,pat=True)
        if grip: s.tubez('sgrip',[o+V(-.08*k,.03*k,0),o+V(-.05*k,.055*k,0),o+V(.05*k,.055*k,0),o+V(.08*k,.03*k,0)],.011*k,M.dk_leather,'wpn_l',seg=5,rows=5,px=.5)
        return o
def ol_round(r=.40): return lambda t:(r*np.cos(t),r*np.sin(t))
def ol_poly(pts):
    p=np.array(pts,float); q=np.vstack([p,p[:1]]); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; d/=d[-1]
    return lambda t:(np.interp((np.asarray(t)/(2*np.pi))%1,d,q[:,0]),np.interp((np.asarray(t)/(2*np.pi))%1,d,q[:,1]))
def sym_outline(half,n=60,smooth=True):
    """half outline from top centre down the +x side to the bottom centre"""
    h=np.array(half,float); c=curve(np.hstack([h,np.zeros((len(h),1))]),n)[:,:2] if smooth else h; return ol_poly(np.vstack([c,c[-2:0:-1]*[-1,1]]))
OL=dict(kite=sym_outline([(0,.36),(.16,.335),(.25,.24),(.255,.08),(.18,-.20),(.08,-.45),(0,-.58)]),heater=sym_outline([(0,.30),(.13,.305),(.255,.31),(.265,.10),(.20,-.14),(.10,-.32),(0,-.42)]),tower=sym_outline([(0,.52),(.20,.50),(.275,.44),(.28,.0),(.275,-.44),(.20,-.50),(0,-.52)],smooth=False),leaf=sym_outline([(0,.60),(.07,.46),(.17,.26),(.205,.02),(.15,-.28),(.06,-.50),(0,-.62)]),coffin=sym_outline([(0,.46),(.13,.46),(.26,.22),(.20,-.20),(.13,-.50),(0,-.50)],smooth=False),hide=sym_outline([(0,.42),(.10,.46),(.22,.40),(.32,.18),(.30,-.06),(.24,-.28),(.12,-.46),(0,-.42)]),horned=sym_outline([(0,.22),(.12,.30),(.27,.44),(.33,.20),(.28,-.10),(.15,-.34),(0,-.44)]))
