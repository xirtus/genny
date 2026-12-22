# Run inside Blender (4.2 LTS):
#   blender -b human_base_meshes_bundle.blend --python export_blender_base_meshes.py -- OUT_DIR
# Blender Studio "Human Base Meshes" bundle v1.4.1 (CC0; realistic bodies by
# Dan Ulrich), from https://download.blender.org/demo/asset-bundles/human-base-meshes/
# human-base-meshes-bundle-v1.4.1.zip (sha256 811f43accbb31a88266d932f8f5563b2d13586fca0ba2693aad1f5fe582b3515).
# Writes each realistic body (multires at full level) and its eyes as .npz (v, t).
import sys

import bpy
import numpy as np

out = sys.argv[sys.argv.index("--") + 1]
dg = bpy.context.evaluated_depsgraph_get()
for sex in ("female", "male"):
    for suffix in ("", ".eye.L", ".eye.R"):
        name = f"GEO-body_{sex}_realistic{suffix}"
        o = bpy.data.objects[name]
        for m in o.modifiers:
            if m.type == "MULTIRES":
                m.levels = m.total_levels
            if m.type == "MASK":
                m.show_viewport = False
        dg.update()
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        me.calc_loop_triangles()
        v = np.array([o.matrix_world @ x.co for x in me.vertices], dtype=np.float32)
        t = np.array([tri.vertices[:] for tri in me.loop_triangles], dtype=np.int32)
        np.savez_compressed(f"{out}/{name}.npz", v=v, t=t)
        print(name, v.shape, t.shape)
        e.to_mesh_clear()
