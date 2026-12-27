"""beauty.py out.png file.blend unit:action:frame ... : opens a .blend, poses its units and renders them with Cycles."""
import sys,os,bpy,math
H=os.path.dirname(os.path.abspath(__file__)); out,f=sys.argv[1:3]; bpy.ops.wm.open_mainfile(filepath=os.path.join(H,'../blend',f)); S=bpy.context.scene; W=float(os.environ.get('GAP','1.25')); L=sys.argv[3:]; keep=[a.split(':')[0] for a in L]; tall=0
for o in list(bpy.data.objects):
    n=o.name.replace('_rig','')
    if o.type in('ARMATURE','MESH') and n not in keep: bpy.data.objects.remove(o)
for i,a in enumerate(L):
    n,act,fr=a.split(':'); o=bpy.data.objects[n+'_rig']; A=bpy.data.actions[act]; o.animation_data.action=A; o.animation_data.action_slot=A.slots[0]; x=(i-(len(L)-1)/2)*W; o.location=(x,abs(i-(len(L)-1)/2)*.22,0); o.rotation_euler=(0,0,math.radians(-22 if x>0 else 22 if x<0 else 12)); tall=max(tall,max(b.head_local.z for b in o.data.bones))
S.frame_set(int(L[0].split(':')[2]))
g=bpy.data.meshes.new('g'); g.from_pydata([(-60,-60,0),(60,-60,0),(60,60,0),(-60,60,0)],[],[(0,1,2,3)]); G=bpy.data.objects.new('g',g); S.collection.objects.link(G); m=bpy.data.materials.new('g'); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(.055,.048,.042,1); b.inputs['Roughness'].default_value=.85; g.materials.append(m)
bg=S.world.node_tree.nodes['Background']; bg.inputs[0].default_value=(.10,.12,.17,1); bg.inputs[1].default_value=.9
def area(p,r,e,c,s):
    l=bpy.data.lights.new('a','AREA'); l.energy=e; l.color=c; l.size=s; o=bpy.data.objects.new('a',l); o.location=p; o.rotation_euler=r; S.collection.objects.link(o)
w=len(L)*W; bpy.data.lights['Sun'].energy=1.6; area((-w*.7-1.5,-4,4.2),(.95,0,-.6),620,(1,.86,.68),2.2); area((w*.6+1.5,3.2,3.2),(-1.05,0,-.55+math.pi*.0),900,(.5,.68,1),1.6); area((0,-11,2.2),(1.45,0,0),420,(1,.95,.9),4)
c=S.camera; h=max(1.9,tall*1.34); asp=float(os.environ.get('ASP','1.9')); c.data.lens=70; fov=2*math.atan(18/70); d=max(w*.62/math.tan(fov/2),h*.60*asp/math.tan(fov/2)); c.location=(0,-d,h*.62); c.rotation_euler=(math.pi/2-.035,0,0); c.data.dof.use_dof=True; c.data.dof.focus_distance=d-.2; c.data.dof.aperture_fstop=2.8
R=S.render; R.engine='CYCLES'; S.cycles.device='CPU'; S.cycles.samples=int(os.environ.get('SPP','40')); S.cycles.use_denoising=True; S.cycles.max_bounces=5; R.resolution_x=int(os.environ.get('RX','1100')); R.resolution_y=int(R.resolution_x/asp); S.view_settings.view_transform='AgX'; S.view_settings.look='AgX - Medium High Contrast'; S.view_settings.exposure=.35; R.image_settings.file_format='JPEG'; R.image_settings.quality=90; R.filepath=os.path.abspath(out); bpy.ops.render.render(write_still=True)
