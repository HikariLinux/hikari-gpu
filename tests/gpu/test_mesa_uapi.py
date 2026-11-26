#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify full Mesa-compatible Hikari DRM UAPI on Apple M6 G18 (release50+).

Tests:
  1. GET_PARAMS reports real M6 G18G (0x8152) topology, Mesa VM aperture,
     max_commands_per_submission=64, max_attachments=16, timestamp_freq=1GHz.
  2. GET_TIME returns monotonic nanosecond GPU timestamps.
  3. VM_CREATE accepts Mesa kernel_start..kernel_end carveout inside [vm_start, vm_end].
  4. GEM_CREATE accepts DRM_ASAHI_GEM_VM_PRIVATE.
  5. VM_BIND accepts BIND_READ (RO), BIND_READ|BIND_WRITE, and BIND_SINGLE_PAGE (sparse).
  6. QUEUE_CREATE accepts non-zero usc_exec_base (0x100_0000_0000).
  7. SUBMIT executes standard DRM_ASAHI_CMD_RENDER (type=0) with
     DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS (type=3) and multi-command batching,
     producing 100% pixel-exact 3D output using kernel-managed TA/fragment scratch!
"""

import argparse
import ctypes
import mmap
import os
import struct
import time

from test_userspace_render import (
    DRM_ASAHI_BARRIER_NONE,
    DRM_ASAHI_BIND_READ,
    DRM_ASAHI_BIND_UNBIND,
    DRM_ASAHI_BIND_WRITE,
    DRM_ASAHI_GEM_WRITEBACK,
    DRM_ASAHI_SYNC_SYNCOBJ,
    DRM_IOCTL_ASAHI_GEM_CREATE,
    DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET,
    DRM_IOCTL_ASAHI_GET_PARAMS,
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
    _IOWR,
    ioctl,
    load_hgr1,
)

DRM_ASAHI_GEM_VM_PRIVATE = 1 << 1
DRM_ASAHI_BIND_SINGLE_PAGE = 1 << 3
DRM_ASAHI_CMD_RENDER = 0
DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS = 3
DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES = 1 << 1

DRM_IOCTL_ASAHI_GET_TIME = _IOWR(0x64, 0x40 + 1, 16)
DRM_IOCTL_VERSION = _IOWR(0x64, 0x00, 64)


def query_drm_version(fd):
    nbuf = ctypes.create_string_buffer(64)
    dbuf = ctypes.create_string_buffer(64)
    descbuf = ctypes.create_string_buffer(128)
    req = bytearray(struct.pack(
        '<iiiIQQQQQQ',
        0, 0, 0, 0,
        len(nbuf), ctypes.addressof(nbuf),
        len(dbuf), ctypes.addressof(dbuf),
        len(descbuf), ctypes.addressof(descbuf),
    ))
    ioctl(fd, DRM_IOCTL_VERSION, req)
    maj, min_, patch, _, nlen, _, dlen, _, desclen, _ = struct.unpack('<iiiIQQQQQQ', req)
    return (
        f'{maj}.{min_}.{patch}',
        nbuf.raw[:nlen].decode('utf-8', 'replace').rstrip('\0'),
        descbuf.raw[:desclen].decode('utf-8', 'replace').rstrip('\0'),
    )


def pack_cmd_render(
    *,
    width,
    height,
    vdm_ctrl_stream_base,
    isp_scissor_base,
    isp_dbias_base,
    bg_usc,
    eot_usc,
    partial_bg_usc,
    flags=DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES,
):
    # struct drm_asahi_cmd_render layout (exact match to include/uapi/drm/asahi_drm.h):
    #   u32 flags, u32 isp_zls_pixels, u64 vdm_ctrl_stream_base
    #   helper_program vertex_helper (u32, u32, u64)
    #   helper_program fragment_helper (u32, u32, u64)
    #   u64 isp_scissor_base, u64 isp_dbias_base, u64 isp_oclqry_base
    #   zls_buffer depth (u64, u64, u32, u32)
    #   zls_buffer stencil (u64, u64, u32, u32)
    #   u64 zls_ctrl, u64 ppp_multisamplectl, u64 sampler_heap
    #   u32 ppp_ctrl, u16 width_px, u16 height_px, u16 layers, u16 sampler_count
    #   u8 utile_w, u8 utile_h, u8 samples, u8 sample_size_B
    #   u32 isp_merge_upper_x, u32 isp_merge_upper_y
    #   bg_eot bg, eot, partial_bg, partial_eot (4 * (u32, u32))
    #   u32 isp_bgobjdepth, u32 isp_bgobjvals
    #   timestamps ts_vtx (4 * u32), ts_frag (4 * u32)
    return struct.pack(
        '<IIQ'
        'IIQ'
        'IIQ'
        'QQQ'
        'QQII'
        'QQII'
        'QQQ'
        'IHHHH'
        'BBBB'
        'II'
        'IIIIIIII'
        'II'
        'IIIIIIII',
        flags, 0, vdm_ctrl_stream_base,
        0, 0, 0,
        0, 0, 0,
        isp_scissor_base, isp_dbias_base, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0,
        0, width, height, 1, 0,
        32, 32, 1, 4,
        0, 0,
        bg_usc, 0, eot_usc, 0, partial_bg_usc, 0, eot_usc, 0,
        0x3f800000, 0x300,
        0, 0, 0, 0, 0, 0, 0, 0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fixture')
    ap.add_argument('--device', default='/dev/dri/renderD128')
    ap.add_argument('--batch', type=int, default=3)
    args = ap.parse_args()

    fx = load_hgr1(args.fixture)
    fd = os.open(args.device, os.O_RDWR)
    try:
        # 0. DRM_IOCTL_VERSION (Hikari Linux branding check)
        ver, drv_name, drv_desc = query_drm_version(fd)
        print(f'DRM_VERSION: name={drv_name!r} ver={ver} desc={drv_desc!r}')
        assert drv_name == 'hikari', f'Expected Hikari DRM driver, got {drv_name!r}'

        # 1. GET_PARAMS
        pbuf = (ctypes.c_ubyte * 600)()
        req = bytearray(struct.pack('<IIQQ', 0, 0, ctypes.addressof(pbuf), len(pbuf)))
        ioctl(fd, DRM_IOCTL_ASAHI_GET_PARAMS, req)
        raw = bytes(pbuf)
        (features, gen, variant, rev, chip_id, dies, clusters, cores, max_khz) = struct.unpack_from(
            '<QIIIIIIII', raw, 0
        )
        core_mask0 = struct.unpack_from('<Q', raw, 40)[0]
        vm_start, vm_end, vm_kern_min, max_cmds, max_att, ts_freq = struct.unpack_from(
            '<QQQIIQ', raw, 40 + 64 * 8
        )
        print(
            f'PARAMS: gen={gen} var={chr(variant)} chip={chip_id:#x} clusters={clusters} '
            f'cores={cores} mask0={core_mask0:#x} vm={vm_start:#x}..{vm_end:#x} '
            f'kmin={vm_kern_min:#x} max_cmds={max_cmds} max_att={max_att} ts_hz={ts_freq}'
        )
        assert gen == 18 and variant == ord('G') and chip_id == 0x8152
        assert clusters == 1 and cores == 10 and core_mask0 == 0x3ff
        assert vm_start == 0x101_0000_0000 and vm_end == 0x3f0_0000_0000
        assert vm_kern_min == 0x2000_0000 and max_cmds == 64 and max_att == 16
        assert ts_freq == 1_000_000_000

        # 2. GET_TIME
        treq1 = bytearray(struct.pack('<QQ', 0, 0))
        ioctl(fd, DRM_IOCTL_ASAHI_GET_TIME, treq1)
        _, t1 = struct.unpack('<QQ', treq1)
        time.sleep(0.005)
        treq2 = bytearray(struct.pack('<QQ', 0, 0))
        ioctl(fd, DRM_IOCTL_ASAHI_GET_TIME, treq2)
        _, t2 = struct.unpack('<QQ', treq2)
        dt_ms = (t2 - t1) / 1e6
        print(f'GET_TIME: t1={t1} t2={t2} dt={dt_ms:.2f} ms')
        assert t1 > 0 and t2 > t1 and 1.0 < dt_ms < 200.0

        # 3. VM_CREATE with non-zero Mesa kernel range
        req = bytearray(struct.pack('<QQII', vm_start, vm_start + vm_kern_min, 0, 0))
        ioctl(fd, DRM_IOCTL_ASAHI_VM_CREATE, req)
        _, _, vm_id, _ = struct.unpack('<QQII', req)
        print(f'VM_CREATE: vm_id={vm_id} kernel_range={vm_start:#x}..{vm_start + vm_kern_min:#x}')

        # 4. QUEUE_CREATE with non-zero usc_exec_base = 0x100_0000_0000
        usc_base = 0x100_0000_0000
        req = bytearray(struct.pack('<IIIIQ', 0, vm_id, 1, 0, usc_base))
        ioctl(fd, DRM_IOCTL_ASAHI_QUEUE_CREATE, req)
        _, _, _, queue_id, _ = struct.unpack('<IIIIQ', req)
        print(f'QUEUE_CREATE: queue_id={queue_id} usc_exec_base={usc_base:#x}')

        # 5. GEM_CREATE(VM_PRIVATE) + VM_BIND(BIND_SINGLE_PAGE + BIND_READ)
        req = bytearray(struct.pack('<QIIII', 16384, DRM_ASAHI_GEM_WRITEBACK | DRM_ASAHI_GEM_VM_PRIVATE, vm_id, 0, 0))
        ioctl(fd, DRM_IOCTL_ASAHI_GEM_CREATE, req)
        _, _, _, zero_handle, _ = struct.unpack('<QIIII', req)
        sparse_va = vm_start + vm_kern_min + 0x1000_0000
        sparse_len = 1 << 20  # 1 MiB repeated single zero page!
        op = bytearray(struct.pack('<IIQQQ', DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_SINGLE_PAGE,
                                   zero_handle, 0, sparse_len, sparse_va))
        op_arr = (ctypes.c_ubyte * len(op)).from_buffer(op)
        req = bytearray(struct.pack('<IIIIQ', vm_id, 1, 32, 0, ctypes.addressof(op_arr)))
        ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND, req)
        print(f'BIND_SINGLE_PAGE_RO: bound 1 MiB sparse @ {sparse_va:#x} OK')

        # 6. Bind fixture pages (skipping scratch pages 0x10_0006_8000, 0x100_0024_0000, 0x100_0029_0000
        #    to PROVE kernel-owned per-client scratch handles them!)
        mmaps = []
        bound = [(sparse_va, sparse_len)]
        fb_mm = None
        fb_off = 0
        bind_ops = bytearray()
        n_ops = 0
        for addr, blob in fx['runs']:
            size = len(blob)
            flags = DRM_ASAHI_GEM_WRITEBACK | DRM_ASAHI_GEM_VM_PRIVATE
            req = bytearray(struct.pack('<QIIII', size, flags, vm_id, 0, 0))
            ioctl(fd, DRM_IOCTL_ASAHI_GEM_CREATE, req)
            _, _, _, handle, _ = struct.unpack('<QIIII', req)
            req = bytearray(struct.pack('<IIQ', handle, 0, 0))
            ioctl(fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, req)
            _, _, off = struct.unpack('<IIQ', req)
            mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off)
            mm[:size] = blob
            mmaps.append(mm)
            bflags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE
            if addr <= fx['output_gpu'] < addr + size:
                fb_mm = mm
                fb_off = fx['output_gpu'] - addr
            elif addr < 0x100_0000_0000:
                # Test READ-ONLY bind for VDM/PPP code stream pages!
                bflags = DRM_ASAHI_BIND_READ
            bind_ops.extend(struct.pack('<IIQQQ', bflags, handle, 0, size, addr))
            bound.append((addr, size))
            n_ops += 1
        assert fb_mm is not None
        ops_arr = (ctypes.c_ubyte * len(bind_ops)).from_buffer(bind_ops)
        req = bytearray(struct.pack('<IIIIQ', vm_id, n_ops, 32, 0, ctypes.addressof(ops_arr)))
        ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND, req)

        # 7. Submit standard DRM_ASAHI_CMD_RENDER + SET_FRAGMENT_ATTACHMENTS (multi-command batch!)
        req = bytearray(struct.pack('<II', 0, 0))
        ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, req)
        syncobj, _ = struct.unpack('<II', req)

        w, h, stride = fx['width'], fx['height'], fx['stride']
        fb_size = stride * h
        fb_mm[fb_off:fb_off + fb_size] = bytes([0x5a]) * fb_size

        uw = fx['user_words']
        vdm_va = 0x10_0000_0000 + uw[3]
        bg_off = uw[6] - usc_base
        pbg_off = uw[7] - usc_base
        eot_off = uw[5] - usc_base

        att_payload = struct.pack('<QQII', fx['output_gpu'], fb_size, 0, 0)
        render_payload = pack_cmd_render(
            width=w,
            height=h,
            vdm_ctrl_stream_base=vdm_va,
            isp_scissor_base=uw[10],
            isp_dbias_base=0,  # Kernel scratch handles null dbias!
            bg_usc=bg_off,
            eot_usc=eot_off,
            partial_bg_usc=pbg_off,
        )

        cmdbuf = bytearray()
        for i in range(args.batch):
            cmdbuf.extend(struct.pack('<HHHH', DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
                                      len(att_payload), DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE))
            cmdbuf.extend(att_payload)
            vdm_bar = DRM_ASAHI_BARRIER_NONE if i == 0 else i
            cmdbuf.extend(struct.pack('<HHHH', DRM_ASAHI_CMD_RENDER,
                                      len(render_payload), vdm_bar, DRM_ASAHI_BARRIER_NONE))
            cmdbuf.extend(render_payload)

        cb_arr = (ctypes.c_ubyte * len(cmdbuf)).from_buffer(cmdbuf)
        sync_bytes = bytearray(struct.pack('<IIQ', DRM_ASAHI_SYNC_SYNCOBJ, syncobj, 0))
        sync_arr = (ctypes.c_ubyte * len(sync_bytes)).from_buffer(sync_bytes)
        t0 = time.monotonic()
        req = bytearray(struct.pack('<QQIIIIII',
                                    ctypes.addressof(sync_arr),
                                    ctypes.addressof(cb_arr),
                                    0, queue_id, 0, 1, len(cmdbuf), 0))
        ioctl(fd, DRM_IOCTL_ASAHI_SUBMIT, req)

        h_arr = (ctypes.c_uint32 * 1)(syncobj)
        wreq = bytearray(struct.pack('<QqIII', ctypes.addressof(h_arr),
                                     int((time.monotonic() + 5.0) * 1e9), 1,
                                     DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, 0))
        ioctl(fd, DRM_IOCTL_SYNCOBJ_WAIT, wreq)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        expected_row = bytes((255, 0, 0, 255)) * w
        for y in range(h):
            row = fb_mm[fb_off + y * stride:fb_off + y * stride + w * 4]
            assert row == expected_row, f'Row {y} mismatch: {row[:16].hex()}'
        print(f'STD_CMD_RENDER_PASS: {args.batch}x {w}x{h} batch in {elapsed_ms:.2f} ms (100% pixel-exact!)')

        # Cleanup
        ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, bytearray(struct.pack('<II', syncobj, 0)))
        ioctl(fd, DRM_IOCTL_ASAHI_QUEUE_DESTROY, bytearray(struct.pack('<II', queue_id, 0)))
        ub = bytearray()
        for addr, size in bound:
            ub.extend(struct.pack('<IIQQQ', DRM_ASAHI_BIND_UNBIND, 0, 0, size, addr))
        ub_arr = (ctypes.c_ubyte * len(ub)).from_buffer(ub)
        ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND, bytearray(struct.pack('<IIIIQ', vm_id, len(bound), 32, 0, ctypes.addressof(ub_arr))))
        ioctl(fd, DRM_IOCTL_ASAHI_VM_DESTROY, bytearray(struct.pack('<II', vm_id, 0)))
        for mm in mmaps:
            mm.close()
        print('MESA_UAPI_ALL_PASS')
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
