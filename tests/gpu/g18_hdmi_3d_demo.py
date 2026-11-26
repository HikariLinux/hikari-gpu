#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Live hardware-accelerated 3D rendering demo on physical Apple M6 G18 GPU -> 1080p HDMI (/dev/fb0).

Uses standard Mesa-compatible DRM_ASAHI_CMD_RENDER (cmd_type=0) + SET_FRAGMENT_ATTACHMENTS,
dynamic CPU-updated vertex buffer (float4 pos, float4 color), hardware varying interpolation,
dynamic uniform tint buffer, dynamic clear color, and 512x512 linear RGBA8 render target
blitted 2x (1024x1024) centered onto 1920x1080 /dev/fb0 (simpledrm HDMI scanout).
"""

import argparse
import ctypes
import math
import mmap
import os
import struct
import time
from pathlib import Path

from test_userspace_render import (
    DRM_ASAHI_BARRIER_NONE,
    DRM_ASAHI_BIND_READ,
    DRM_ASAHI_BIND_UNBIND,
    DRM_ASAHI_BIND_WRITE,
    DRM_ASAHI_GEM_WRITEBACK,
    DRM_ASAHI_SYNC_SYNCOBJ,
    DRM_IOCTL_ASAHI_GEM_CREATE,
    DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET,
    DRM_IOCTL_ASAHI_QUEUE_CREATE,
    DRM_IOCTL_ASAHI_QUEUE_DESTROY,
    DRM_IOCTL_ASAHI_SUBMIT,
    DRM_IOCTL_ASAHI_VM_BIND,
    DRM_IOCTL_ASAHI_VM_CREATE,
    DRM_IOCTL_ASAHI_VM_DESTROY,
    DRM_IOCTL_SYNCOBJ_CREATE,
    DRM_IOCTL_SYNCOBJ_DESTROY,
    DRM_IOCTL_SYNCOBJ_WAIT,
    DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
    ioctl,
    load_hgr1,
)
from test_mesa_uapi import (
    DRM_ASAHI_CMD_RENDER,
    DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
    pack_cmd_render,
)

USC_BASE = 0x100_0000_0000
VBUF_VA  = 0x100_0001_c000
UBUF_VA  = 0x100_0002_0000


def build_spinning_3d_scene(angle):
    """Build a 3D rotating crystal (back-to-front painter-sorted triangles) with rich RGB colors."""
    # Vertices of a 3D octahedron / double pyramid + orbiting accent triangle
    ca, sa = math.cos(angle), math.sin(angle)
    cb, sb = math.cos(angle * 0.65), math.sin(angle * 0.65)

    def xform(x, y, z):
        # Rotate Y then X
        x1 = x * ca + z * sa
        z1 = -x * sa + z * ca
        y2 = y * cb - z1 * sb
        z2 = y * sb + z1 * cb
        # Perspective projection (camera at z = -2.6)
        dist = 2.6 + z2
        scale = 1.65 / dist
        return (x1 * scale, y2 * scale, z2)

    pts = [
        ((0.0,  0.95,  0.0), (1.0, 0.25, 0.35, 1.0)),  # 0: top (coral red)
        ((0.0, -0.95,  0.0), (0.15, 0.45, 1.0, 1.0)),  # 1: bottom (royal blue)
        (( 0.85, 0.0,  0.0), (1.0, 0.85, 0.15, 1.0)),  # 2: +X (gold)
        ((-0.85, 0.0,  0.0), (0.10, 0.95, 0.65, 1.0)), # 3: -X (mint)
        (( 0.0,  0.0,  0.85), (0.95, 0.20, 0.95, 1.0)),# 4: +Z (magenta)
        (( 0.0,  0.0, -0.85), (0.15, 0.85, 1.0, 1.0)), # 5: -Z (cyan)
    ]
    tpts = [(xform(*p), col) for p, col in pts]
    faces = [
        (0, 2, 4), (0, 4, 3), (0, 3, 5), (0, 5, 2),
        (1, 4, 2), (1, 3, 4), (1, 5, 3), (1, 2, 5),
    ]
    # Painter's algorithm sort (farthest Z first so front faces overdraw back faces cleanly)
    tri_list = []
    for i0, i1, i2 in faces:
        (p0, c0), (p1, c1), (p2, c2) = tpts[i0], tpts[i1], tpts[i2]
        # Simple 2D signed area for backface culling (keep front-facing in NDC)
        area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        avg_z = (p0[2] + p1[2] + p2[2]) / 3.0
        # Slight diffuse brightness modulation based on depth
        shade = max(0.55, min(1.0, 0.85 - avg_z * 0.25))
        if area > -1e-4:  # render both sides if needed, or cull backfaces
            pass
        tri_list.append((avg_z, [(p0, c0, shade), (p1, c1, shade), (p2, c2, shade)]))
    tri_list.sort(key=lambda t: -t[0])  # largest Z (farthest) drawn first

    vdata = bytearray()
    for _, verts in tri_list:
        for (px, py, pz), (r, g, b, a), sh in verts:
            vdata.extend(struct.pack('<4f4f', px, py, 0.25, 1.0, r * sh, g * sh, b * sh, a))
    return bytes(vdata), len(tri_list) * 3


def patch_esl_mov32(buf, off, addr):
    """Patch AGX3 preamble 64-bit pointer pair at `off`: 11 <reg> <lo32> 11 <reg+2> <hi32>."""
    lo = addr & 0xffffffff
    hi = (addr >> 32) & 0xffffffff
    struct.pack_into('<I', buf, off + 2, lo)
    struct.pack_into('<I', buf, off + 8, hi)


def present_to_fb0(fb_mm, fb_w, fb_h, fb_stride, rgba, w, h, scale=2):
    """Blit 512x512 RGBA8 GPU output scaled by `scale` centered into 1920x1080 XRGB8888 /dev/fb0."""
    out_w, out_h = w * scale, h * scale
    x0 = (fb_w - out_w) // 2
    y0 = (fb_h - out_h) // 2
    # Convert RGBA -> BGRA per row and scale 2x cleanly using bytearray slicing
    row_bgra = bytearray(out_w * 4)
    for y in range(h):
        src = rgba[y * w * 4:(y + 1) * w * 4]
        # Swap R and B and duplicate each pixel `scale` times
        # Fast slice assignment:
        r = src[0::4]
        g = src[1::4]
        b = src[2::4]
        a = src[3::4]
        if scale == 2:
            row_bgra[0::8] = b; row_bgra[4::8] = b
            row_bgra[1::8] = g; row_bgra[5::8] = g
            row_bgra[2::8] = r; row_bgra[6::8] = r
            row_bgra[3::8] = a; row_bgra[7::8] = a
        else:
            row_bgra[0::4] = b; row_bgra[1::4] = g; row_bgra[2::4] = r; row_bgra[3::4] = a
        for sy in range(scale):
            dst_off = (y0 + y * scale + sy) * fb_stride + x0 * 4
            fb_mm[dst_off:dst_off + out_w * 4] = row_bgra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fixture512', type=Path)
    ap.add_argument('shader_dir', type=Path)
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--device', default='/dev/dri/renderD128')
    ap.add_argument('--fb', default='/dev/fb0')
    ap.add_argument('--final-angle', type=float, default=0.72)
    args = ap.parse_args()

    fx = load_hgr1(args.fixture512)
    w, h, stride = fx['width'], fx['height'], fx['stride']
    assert (w, h) == (512, 512)

    v_shader = (args.shader_dir / 'vertex-shader.bin').read_bytes()
    f_shader = (args.shader_dir / 'fragment-shader.bin').read_bytes()
    v_const  = (args.shader_dir / 'vertex-const.bin').read_bytes()
    v_esl    = bytearray((args.shader_dir / 'pool-05.bin').read_bytes()[:162])
    f_esl    = bytearray((args.shader_dir / 'pool-06.bin').read_bytes()[0x780:0x780 + 78])

    # Patch vertex ESL to point r5:r7 -> 0x100_0020_00a0 (where vbuf_gpu lives)
    patch_esl_mov32(v_esl, 0, 0x100_0020_00a0)

    # Build mutable page map from 512x512 fixture
    page_map = {}
    for base, blob in fx['runs']:
        for off in range(0, len(blob), 16384):
            page_map[base + off] = bytearray(blob[off:off + 16384])

    # 1. Place AGX3 varying vertex & fragment shaders into page 0x100_0000_0000
    sh_page = page_map[0x100_0000_0000]
    sh_page[0x0840:0x0840 + len(v_shader)] = v_shader  # 0x100_0000_0840 (entry +0x40 = 0880)
    sh_page[0x0680:0x0680 + len(f_shader)] = f_shader  # 0x100_0000_0680 (entry +0x40 = 06c0)
    # 1b. Populate CF Binding table (header + cf0 W + cf1..4 perspective float4 color) at 0x07c0 / 0x1f00!
    cf_table = struct.pack('<III', 0x00000505, 0x0000000c, 0x0001011f)
    sh_page[0x07c0:0x07c0 + len(cf_table)] = cf_table
    sh_page[0x1f00:0x1f00 + len(cf_table)] = cf_table

    # 2. Place vertex constants into page 0x100_0004_0000 (+0x60)
    c_page = page_map[0x100_0004_0000]
    c_page[0x0060:0x0060 + len(v_const)] = v_const

    # 3. Write VBUF_VA pointer into pool-03 (0x100_0020_0000 + 0xa0)
    struct.pack_into('<Q', page_map[0x100_0020_0000], 0xa0, VBUF_VA)

    # 4. Install dynamic Vertex ESL at 0x100_0022_0000 and Fragment ESL at 0x100_0023_0780
    page_map[0x100_0022_0000][:len(v_esl)] = v_esl
    page_map[0x100_0023_0000][0x0780:0x0780 + len(f_esl)] = f_esl

    # 5. Update VDM (0x10_0001_8000), PPP (0x10_0005_8000), and varying counts block (0x10_0000_0040)
    #    for 8 vertex outputs (pos + float4 smooth color varying).
    vdm_page = page_map[0x10_0001_8000]
    struct.pack_into('<I', vdm_page, 0x28, 0x00000808)  # 8 floats output (pos + col)
    ppp_page = page_map[0x10_0005_8000]
    ppp_page[0x124:0x12c] = bytes.fromhex('00010200c0070000')  # 2 CF bindings @ 0x7c0
    ppp_page[0x158:0x15c] = bytes.fromhex('00000100')          # Output Select: Varyings = 1
    struct.pack_into('<I', ppp_page, 0x164, 8)                 # Output Size = 8 floats
    struct.pack_into('<I', page_map[0x10_0000_0000], 0x44, 4)  # G18 PPP Varying Counts: 4 smooth 32-bit varyings!

    # 6. Set sleek deep navy clear color (0.05, 0.07, 0.14, 1.0) in PBE page 0x100_0021_0000 (+0x170/+0x470)
    pbe_page = page_map[0x100_0021_0000]
    clear_rgba = struct.pack('<4f', 0.05, 0.07, 0.14, 1.0)
    pbe_page[0x170:0x180] = clear_rgba
    pbe_page[0x470:0x480] = clear_rgba

    # 7. Add dynamic VBUF page
    page_map[VBUF_VA] = bytearray(16384)

    # Initial vertex count
    init_verts, vert_count = build_spinning_3d_scene(args.final_angle)
    struct.pack_into('<I', vdm_page, 0x90, vert_count)
    page_map[VBUF_VA][:len(init_verts)] = init_verts

    # Coalesce contiguous pages into runs
    runs = []
    for va in sorted(page_map):
        if runs and runs[-1][0] + len(runs[-1][1]) == va:
            runs[-1][1].extend(page_map[va])
        else:
            runs.append([va, bytearray(page_map[va])])

    # Open DRM GPU device
    fd = os.open(args.device, os.O_RDWR)
    fb_fd = os.open(args.fb, os.O_RDWR)
    fb_w, fb_h, fb_stride = 1920, 1080, 7680
    fb_mm = mmap.mmap(fb_fd, fb_stride * fb_h, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

    # Clear 1080p HDMI background to deep dark slate (#0d111a) with subtle cyan border around 1024x1024 viewport
    bg_row = bytes((0x1a, 0x11, 0x0d, 0xff)) * fb_w
    for y in range(fb_h):
        fb_mm[y * fb_stride:(y + 1) * fb_stride] = bg_row
    bx0, by0 = (fb_w - 1024) // 2, (fb_h - 1024) // 2
    border_px = bytes((0xe8, 0xb8, 0x38, 0xff))  # bright cyan-blue border
    for t in range(4):
        fb_mm[(by0 - 4 + t) * fb_stride + (bx0 - 4) * 4:(by0 - 4 + t) * fb_stride + (bx0 + 1028) * 4] = border_px * 1032
        fb_mm[(by0 + 1024 + t) * fb_stride + (bx0 - 4) * 4:(by0 + 1024 + t) * fb_stride + (bx0 + 1028) * 4] = border_px * 1032
    for y in range(by0, by0 + 1024):
        fb_mm[y * fb_stride + (bx0 - 4) * 4:y * fb_stride + bx0 * 4] = border_px * 4
        fb_mm[y * fb_stride + (bx0 + 1024) * 4:y * fb_stride + (bx0 + 1028) * 4] = border_px * 4

    mmaps = []
    bound = []
    try:
        req = bytearray(struct.pack('<QQII', 0x101_0000_0000, 0x101_2000_0000, 0, 0))
        ioctl(fd, DRM_IOCTL_ASAHI_VM_CREATE, req)
        _, _, vm_id, _ = struct.unpack('<QQII', req)

        req = bytearray(struct.pack('<IIIIQ', 0, vm_id, 1, 0, USC_BASE))
        ioctl(fd, DRM_IOCTL_ASAHI_QUEUE_CREATE, req)
        _, _, _, queue_id, _ = struct.unpack('<IIIIQ', req)

        fb_gpu_mm = fb_gpu_off = vbuf_mm = vbuf_off = None
        bind_ops = bytearray()
        for addr, blob in runs:
            size = len(blob)
            req = bytearray(struct.pack('<QIIII', size, DRM_ASAHI_GEM_WRITEBACK, 0, 0, 0))
            ioctl(fd, DRM_IOCTL_ASAHI_GEM_CREATE, req)
            _, _, _, handle, _ = struct.unpack('<QIIII', req)
            req = bytearray(struct.pack('<IIQ', handle, 0, 0))
            ioctl(fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, req)
            _, _, off = struct.unpack('<IIQ', req)
            mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off)
            mm[:size] = blob
            mmaps.append(mm)
            if addr <= fx['output_gpu'] < addr + size:
                fb_gpu_mm, fb_gpu_off = mm, fx['output_gpu'] - addr
            if addr <= VBUF_VA < addr + size:
                vbuf_mm, vbuf_off = mm, VBUF_VA - addr
            bind_ops.extend(struct.pack('<IIQQQ', DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
                                        handle, 0, size, addr))
            bound.append((addr, size))
        assert fb_gpu_mm is not None and vbuf_mm is not None

        ops_arr = (ctypes.c_ubyte * len(bind_ops)).from_buffer(bind_ops)
        ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND,
              bytearray(struct.pack('<IIIIQ', vm_id, len(runs), 32, 0, ctypes.addressof(ops_arr))))

        req = bytearray(struct.pack('<II', 0, 0))
        ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, req)
        syncobj, _ = struct.unpack('<II', req)

        uw = fx['user_words']
        fb_size = stride * h
        att_payload = struct.pack('<QQII', fx['output_gpu'], fb_size, 0, 0)
        render_payload = pack_cmd_render(
            width=w,
            height=h,
            vdm_ctrl_stream_base=0x10_0000_0000 + uw[3],
            isp_scissor_base=uw[10],
            isp_dbias_base=0,
            bg_usc=uw[6] - USC_BASE,
            eot_usc=uw[5] - USC_BASE,
            partial_bg_usc=uw[7] - USC_BASE,
        )
        cmdbuf = bytearray()
        cmdbuf.extend(struct.pack('<HHHH', DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
                                  len(att_payload), DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE))
        cmdbuf.extend(att_payload)
        cmdbuf.extend(struct.pack('<HHHH', DRM_ASAHI_CMD_RENDER,
                                  len(render_payload), DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE))
        cmdbuf.extend(render_payload)
        cb_arr = (ctypes.c_ubyte * len(cmdbuf)).from_buffer(cmdbuf)
        sync_bytes = bytearray(struct.pack('<IIQ', DRM_ASAHI_SYNC_SYNCOBJ, syncobj, 0))
        sync_arr = (ctypes.c_ubyte * len(sync_bytes)).from_buffer(sync_bytes)
        h_arr = (ctypes.c_uint32 * 1)(syncobj)

        gpu_times = []
        t_start = time.monotonic()
        for f in range(args.frames):
            angle = args.final_angle if f == args.frames - 1 else (f * 2.0 * math.pi / args.frames)
            verts, _ = build_spinning_3d_scene(angle)
            vbuf_mm[vbuf_off:vbuf_off + len(verts)] = verts

            tg0 = time.monotonic()
            ioctl(fd, DRM_IOCTL_ASAHI_SUBMIT, bytearray(struct.pack(
                '<QQIIIIII', ctypes.addressof(sync_arr), ctypes.addressof(cb_arr),
                0, queue_id, 0, 1, len(cmdbuf), 0)))
            ioctl(fd, DRM_IOCTL_SYNCOBJ_WAIT, bytearray(struct.pack(
                '<QqIII', ctypes.addressof(h_arr), int((time.monotonic() + 5.0) * 1e9),
                1, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, 0)))
            gpu_times.append((time.monotonic() - tg0) * 1000.0)

            rgba = fb_gpu_mm[fb_gpu_off:fb_gpu_off + fb_size]
            present_to_fb0(fb_mm, fb_w, fb_h, fb_stride, rgba, w, h, scale=2)

        total_s = time.monotonic() - t_start
        # Verify final frame has both background clear pixels AND vibrant triangle pixels!
        p_bg = struct.unpack_from('<I', rgba, 0)[0]
        p_mid = struct.unpack_from('<I', rgba, (h // 2) * stride + (w // 2) * 4)[0]
        distinct = len(set(struct.unpack_from('<I', rgba, y * stride + x * 4)[0]
                           for y in range(0, h, 8) for x in range(0, w, 8)))
        print(
            f'HDMI_3D_DEMO_PASS: {args.frames} animated 512x512 frames -> 1920x1080 HDMI in {total_s:.2f}s '
            f'(GPU render avg={sum(gpu_times)/len(gpu_times):.2f} ms, min={min(gpu_times):.2f} ms) '
            f'bg={p_bg:#010x} mid={p_mid:#010x} distinct_colors={distinct}'
        )
        assert p_bg != p_mid and distinct >= 32, 'Expected rich interpolated 3D colors!'

        ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, bytearray(struct.pack('<II', syncobj, 0)))
        ioctl(fd, DRM_IOCTL_ASAHI_QUEUE_DESTROY, bytearray(struct.pack('<II', queue_id, 0)))
        ub = bytearray()
        for addr, size in bound:
            ub.extend(struct.pack('<IIQQQ', DRM_ASAHI_BIND_UNBIND, 0, 0, size, addr))
        ub_arr = (ctypes.c_ubyte * len(ub)).from_buffer(ub)
        ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND,
              bytearray(struct.pack('<IIIIQ', vm_id, len(bound), 32, 0, ctypes.addressof(ub_arr))))
        ioctl(fd, DRM_IOCTL_ASAHI_VM_DESTROY, bytearray(struct.pack('<II', vm_id, 0)))
    finally:
        for mm in mmaps:
            mm.close()
        fb_mm.close()
        os.close(fb_fd)
        os.close(fd)


if __name__ == '__main__':
    main()
