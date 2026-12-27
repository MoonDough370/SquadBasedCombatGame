"""Blender helpers: headless Cycles, meshes from numpy, ortho renders. Input arrays are Y-up (glTF); converted to Blender Z-up."""
import bpy, addon_utils, numpy as np, os, tempfile
addon_utils.enable("cycles")
TMP = os.environ.get("NATURE_TMP", tempfile.gettempdir())

def reset(samples=32, world=1.0, denoise=True, world_col=(1, 1, 1)):
    bpy.ops.wm.read_factory_settings(use_empty=True); addon_utils.enable("cycles"); s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.samples = samples
    s.cycles.use_denoising = denoise; s.render.threads_mode = "FIXED"; s.render.threads = 2; s.view_settings.view_transform = "Standard"; s.view_settings.look = "None"; s.render.film_transparent = True
    s.cycles.max_bounces = 4; s.cycles.transparent_max_bounces = 32; s.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (*world_col, 1); w.node_tree.nodes["Background"].inputs[1].default_value = world
    return s

def mesh(name, pos, idx, uv=None, col=None, nrm=None, mat=None, smooth=True):
    pos = np.asarray(pos, np.float32); idx = np.asarray(idx, np.int32).reshape(-1, 3); m = bpy.data.meshes.new(name)
    b = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], -1); m.vertices.add(len(b)); m.vertices.foreach_set("co", b.ravel()); m.loops.add(idx.size); m.loops.foreach_set("vertex_index", idx.ravel())
    m.polygons.add(len(idx)); m.polygons.foreach_set("loop_start", np.arange(0, idx.size, 3)); m.polygons.foreach_set("use_smooth", np.full(len(idx), smooth))
    if uv is not None:
        u = np.asarray(uv, np.float32)[idx.ravel()].copy(); u[:, 1] = 1 - u[:, 1]; l = m.uv_layers.new(name="uv"); l.data.foreach_set("uv", u.ravel())
    if col is not None:
        c = np.asarray(col, np.float32); c = np.concatenate([c, np.ones((len(c), 1), np.float32)], 1) if c.shape[1] == 3 else c
        a = m.color_attributes.new("col", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", c.ravel())
    m.update(calc_edges=True); m.validate()
    if nrm is not None:
        n = np.asarray(nrm, np.float32); m.normals_split_custom_set_from_vertices(np.stack([n[:, 0], -n[:, 2], n[:, 1]], -1))
    o = bpy.data.objects.new(name, m); bpy.context.scene.collection.objects.link(o)
    if mat: m.materials.append(mat)
    return o

def image(a, name="i", srgb=True):
    """a: HxWx3/4 float (display-referred if srgb) or uint8, row 0 = top"""
    a = np.asarray(a); a = a.astype(np.float32) / 255 if a.dtype == np.uint8 else a.astype(np.float32); h, w = a.shape[:2]
    if a.shape[2] == 3: a = np.concatenate([a, np.ones((h, w, 1), np.float32)], -1)
    i = bpy.data.images.new(name, w, h, alpha=True, float_buffer=False); i.colorspace_settings.name = "sRGB" if srgb else "Non-Color"; i.alpha_mode = "CHANNEL_PACKED"; i.pixels.foreach_set(a[::-1].ravel()); i.pack(); return i

def material(name, img=None, vcol=False, alpha=False, nimg=None, rough=.9, color=(.8, .8, .8), diffuse=True, translucent=0.0, emit=False):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; n = t.nodes; n.clear(); out = n.new("ShaderNodeOutputMaterial"); c = None; al = None
    if img is not None:
        x = n.new("ShaderNodeTexImage"); x.image = img; c = x.outputs[0]; al = x.outputs[1]
    if vcol:
        a = n.new("ShaderNodeVertexColor"); a.layer_name = "col"
        if c is None: c = a.outputs[0]
        else:
            mx = n.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1; t.links.new(c, mx.inputs[6]); t.links.new(a.outputs[0], mx.inputs[7]); c = mx.outputs[2]
    b = n.new("ShaderNodeEmission" if emit else "ShaderNodeBsdfDiffuse")
    if c is not None: t.links.new(c, b.inputs[0])
    else: b.inputs[0].default_value = (*color, 1)
    if nimg is not None and not emit:
        x = n.new("ShaderNodeTexImage"); x.image = nimg; nm = n.new("ShaderNodeNormalMap"); t.links.new(x.outputs[0], nm.inputs[1]); t.links.new(nm.outputs[0], b.inputs["Normal"])
    sh = b.outputs[0]
    if translucent > 0:
        tr = n.new("ShaderNodeBsdfTranslucent"); t.links.new(c, tr.inputs[0]); ms = n.new("ShaderNodeMixShader"); ms.inputs[0].default_value = translucent; t.links.new(sh, ms.inputs[1]); t.links.new(tr.outputs[0], ms.inputs[2]); sh = ms.outputs[0]
    if alpha:
        tp = n.new("ShaderNodeBsdfTransparent"); ms = n.new("ShaderNodeMixShader"); gt = n.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = .4; t.links.new(al, gt.inputs[0]); t.links.new(gt.outputs[0], ms.inputs[0]); t.links.new(tp.outputs[0], ms.inputs[1]); t.links.new(sh, ms.inputs[2]); sh = ms.outputs[0]
    t.links.new(sh, out.inputs[0]); return m

def ortho(center, width, res, direction, up=(0, 1, 0), dist=60):
    """camera looking along -direction at center (Y-up coordinates). returns nothing; sets scene camera"""
    from mathutils import Matrix, Vector
    cv = lambda v: Vector((v[0], -v[2], v[1])); s = bpy.context.scene; cam = bpy.data.cameras.new("c"); o = bpy.data.objects.new("c", cam); s.collection.objects.link(o); cam.type = "ORTHO"; cam.ortho_scale = max(width) if isinstance(width, (tuple, list)) else width
    d = cv(direction).normalized(); u = cv(up); r = u.cross(d).normalized(); u = d.cross(r); M = Matrix((r, u, d)).transposed().to_4x4(); M.translation = cv(center) + d * dist; o.matrix_world = M; cam.clip_end = 500; s.camera = o
    s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100

def render(name="r"):
    from PIL import Image
    s = bpy.context.scene; p = os.path.join(TMP, name + ".png"); s.render.filepath = p; s.render.image_settings.file_format = "PNG"; s.render.image_settings.color_mode = "RGBA"; bpy.ops.render.render(write_still=True); return np.asarray(Image.open(p).convert("RGBA"))
