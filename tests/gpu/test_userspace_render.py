#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Userspace DRM client for testing G18 3D rendering via /dev/dri/renderD128."""

import argparse
import ctypes
import fcntl
import mmap
import os
import struct
import sys
import time
from pathlib import Path

PAGE = 16384
CODE_BASE = 0x10_0000_0000

# Linux ioctl encoding (asm-generic/ioctl.h)
_IOC_NONE, _IOC_WRITE, _IOC_READ = 0, 1, 2
def _IOC(d, t, nr, sz):
    return (d << 30) | (sz << 16) | (t << 8) | nr
def _IOW(t, nr, sz): return _IOC(_IOC_WRITE, t, nr, sz)
def _IOWR(t, nr, sz): return _IOC(_IOC_READ | _IOC_WRITE, t, nr, sz)

DRM_IOCTL_BASE = ord('d')
DRM_COMMAND_BASE = 0x40

# Generic DRM syncobj ioctls (include/uapi/drm/drm.h)
DRM_IOCTL_SYNCOBJ_CREATE = _IOWR(DRM_IOCTL_BASE, 0xBF, 8)
DRM_IOCTL_SYNCOBJ_DESTROY = _IOWR(DRM_IOCTL_BASE, 0xC0, 8)
DRM_IOCTL_SYNCOBJ_WAIT = _IOWR(DRM_IOCTL_BASE, 0xC3, 32)
DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL = 1 << 0

# Asahi DRM ioctls
DRM_IOCTL_ASAHI_GET_PARAMS      = _IOW(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 0, 24)
DRM_IOCTL_ASAHI_VM_CREATE       = _IOWR(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 2, 24)
DRM_IOCTL_ASAHI_VM_DESTROY      = _IOW(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 3, 8)
DRM_IOCTL_ASAHI_VM_BIND         = _IOW(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 4, 24)
DRM_IOCTL_ASAHI_GEM_CREATE      = _IOWR(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 5, 24)
DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET = _IOWR(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 6, 16)
DRM_IOCTL_ASAHI_QUEUE_CREATE    = _IOWR(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 8, 24)
DRM_IOCTL_ASAHI_QUEUE_DESTROY   = _IOW(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 9, 8)
DRM_IOCTL_ASAHI_SUBMIT          = _IOW(DRM_IOCTL_BASE, DRM_COMMAND_BASE + 10, 40)

DRM_ASAHI_GEM_WRITEBACK = 1 << 0
DRM_ASAHI_BIND_UNBIND = 1 << 0
DRM_ASAHI_BIND_READ = 1 << 1
DRM_ASAHI_BIND_WRITE = 1 << 2
DRM_ASAHI_CMD_G18_RENDER = 0x101
DRM_ASAHI_G18_RENDER_NO_RASTER = 1 << 0
DRM_ASAHI_BARRIER_NONE = 0xFFFF
DRM_ASAHI_SYNC_SYNCOBJ = 0


def ioctl(fd, req, buf):
    fcntl.ioctl(fd, req, buf, True)
    return buf


def user_gpu_addr(addr):
    return CODE_BASE + addr if addr < CODE_BASE else addr


def load_hgr1(path):
    data = Path(path).read_bytes()
    magic, ver, count, pgsz, w, h, stride, fmt = struct.unpack_from('<4s7I', data, 0)
    assert magic == b'HGR1' and ver == 1 and pgsz == PAGE, f'Bad HGR1 header: {magic} {ver} {pgsz}'
    output_gpu, total = struct.unpack_from('<2Q', data, 32)
    assert total == len(data)
    words = struct.unpack_from('<15Q', data, 64)
    pages = []
    for i in range(count):
        addr, off, sz = struct.unpack_from('<QII', data, 192 + i * 16)
        assert sz == PAGE
        pages.append((user_gpu_addr(addr), data[off:off + sz]))
    pages.sort(key=lambda x: x[0])
    # Coalesce contiguous GPU pages into single GEM buffers
    runs = []
    for addr, blob in pages:
        if runs and runs[-1][0] + len(runs[-1][1]) == addr:
            runs[-1][1].extend(blob)
        else:
            runs.append([addr, bytearray(blob)])
    return {
        'width': w, 'height': h, 'stride': stride,
        'output_gpu': user_gpu_addr(output_gpu),
        'user_words': words[:11],
        'runs': runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path, help='HGR1 render fixture')
    parser.add_argument('--device', default='/dev/dri/renderD128')
    parser.add_argument('--frames', type=int, default=10)
    parser.add_argument('--test-no-raster', action='store_true')
    args = parser.parse_args()

    fx = load_hgr1(args.fixture)
    w, h = fx['width'], fx['height']
    print(f'Loaded fixture {args.fixture}: {w}x{h}, {len(fx["runs"])} coalesced GEM runs, output={fx["output_gpu"]:#x}')

    fd = os.open(args.device, os.O_RDWR)
    gems = []
    mmaps = []
    bound_ranges = []
    vm_id = 0
    queue_id = 0
    syncobj = 0
    try:
        # 1. GET_PARAMS
        params_buf = (ctypes.c_ubyte * 600)()
        req = bytearray(struct.pack('<IIQQ', 0, 0, ctypes.addressof(params_buf), len(params_buf)))
        ioctl(fd, DRM_IOCTL_ASAHI_GET_PARAMS, req)
        features, gen, var, rev, chip_id = struct.unpack_from('<QIIII', bytes(params_buf), 0)
        vm_start, vm_end = struct.unpack_from('<QQ', bytes(params_buf), 552)
        print(f'GET_PARAMS: gen=G{gen} chip={chip_id:#x} features={features:#x} vm={vm_start:#x}..{vm_end:#x}')
        assert gen == 18 and chip_id == 0x8152 and (features & 1) == 1

        # 2. VM_CREATE & QUEUE_CREATE
        req = bytearray(struct.pack('<QQII', 0, 0, 0, 0))
        ioctl(fd, DRM_IOCTL_ASAHI_VM_CREATE, req)
        _, _, vm_id, _ = struct.unpack('<QQII', req)
        req = bytearray(struct.pack('<IIIIQ', 0, vm_id, 1, 0, 0))
        ioctl(fd, DRM_IOCTL_ASAHI_QUEUE_CREATE, req)
        _, _, _, queue_id, _ = struct.unpack('<IIIIQ', req)
        print(f'Created vm_id={vm_id} queue_id={queue_id}')

        # 3. Create, populate, and VM_BIND all coalesced GEM objects
        fb_mm = None
        fb_off = 0
        fb_size = fx['stride'] * h
        bind_ops = bytearray()
        for addr, blob in fx['runs']:
            size = len(blob)
            req = bytearray(struct.pack('<QIIII', size, DRM_ASAHI_GEM_WRITEBACK, 0, 0, 0))
            ioctl(fd, DRM_IOCTL_ASAHI_GEM_CREATE, req)
            _, _, _, handle, _ = struct.unpack('<QIIII', req)
            gems.append(handle)

            req = bytearray(struct.pack('<IIQ', handle, 0, 0))
            ioctl(fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, req)
            _, _, mmap_off = struct.unpack('<IIQ', req)
            mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=mmap_off)
            mm[:size] = blob
            mmaps.append(mm)

            if addr <= fx['output_gpu'] < addr + size:
                fb_mm = mm
                fb_off = fx['output_gpu'] - addr
            bind_ops.extend(struct.pack('<IIQQQ', DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
                                        handle, 0, size, addr))
            bound_ranges.append((addr, size))

        assert fb_mm is not None, 'Framebuffer GPU address not found in runs'
        ops_arr = (ctypes.c_ubyte * len(bind_ops)).from_buffer(bind_ops)
        req = bytearray(struct.pack('<IIIIQ', vm_id, len(fx['runs']), 32, 0, ctypes.addressof(ops_arr)))
        ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND, req)
        print(f'Bound {len(fx["runs"])} GEM objects into GPU VM')

        # 4. Create DRM syncobj
        req = bytearray(struct.pack('<II', 0, 0))
        ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, req)
        syncobj, _ = struct.unpack('<II', req)

        def submit_and_verify(frame_idx, flags, expected_rgba, sentinel):
            fb_mm[fb_off:fb_off + fb_size] = bytes([sentinel]) * fb_size
            payload = struct.pack('<IIII11Q', flags, w, h, 0, *fx['user_words'])
            assert len(payload) == 104
            cmd = struct.pack('<HHHH', DRM_ASAHI_CMD_G18_RENDER, len(payload),
                              DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE) + payload
            cmd_arr = (ctypes.c_ubyte * len(cmd)).from_buffer(bytearray(cmd))
            sync_bytes = bytearray(struct.pack('<IIQ', DRM_ASAHI_SYNC_SYNCOBJ, syncobj, 0))
            sync_arr = (ctypes.c_ubyte * len(sync_bytes)).from_buffer(sync_bytes)
            sub = bytearray(struct.pack('<QQIIIIII',
                                        ctypes.addressof(sync_arr), ctypes.addressof(cmd_arr),
                                        0, queue_id, 0, 1, len(cmd), 0))
            t0 = time.monotonic()
            ioctl(fd, DRM_IOCTL_ASAHI_SUBMIT, sub)

            # Wait on syncobj (5s timeout, absolute CLOCK_MONOTONIC ns)
            handles = (ctypes.c_uint32 * 1)(syncobj)
            deadline_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC) + 5_000_000_000
            wait_req = bytearray(struct.pack('<QqIIII', ctypes.addressof(handles), deadline_ns,
                                             1, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, 0, 0))
            ioctl(fd, DRM_IOCTL_SYNCOBJ_WAIT, wait_req)
            dt_ms = (time.monotonic() - t0) * 1000.0

            raw = bytes(fb_mm[fb_off:fb_off + fb_size])
            expected_row = bytes(expected_rgba) * w
            mismatches = 0
            for y in range(h):
                row = raw[y * fx['stride']:y * fx['stride'] + w * 4]
                if row != expected_row:
                    for x in range(w):
                        if row[x*4:x*4+4] != bytes(expected_rgba):
                            mismatches += 1
            print(f'  Frame {frame_idx:2d} (flags={flags:#x}, sentinel={sentinel:#04x}): '
                  f'{w*h - mismatches}/{w*h} matching pixels, {dt_ms:.2f} ms, first={raw[:4].hex()}')
            assert mismatches == 0, f'Frame {frame_idx} had {mismatches} mismatched pixels!'

        for i in range(1, args.frames + 1):
            submit_and_verify(i, 0, (255, 0, 0, 255), (0xa0 + i) & 0xff)

        if args.test_no_raster:
            submit_and_verify(args.frames + 1, DRM_ASAHI_G18_RENDER_NO_RASTER, (0, 0, 255, 255), 0x5a)

        print(f'USERSPACE_RENDER_PASS frames={args.frames + (1 if args.test_no_raster else 0)} '
              f'pixels={w*h} resolution={w}x{h}')
    finally:
        if syncobj:
            try:
                ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, bytearray(struct.pack('<II', syncobj, 0)))
            except OSError:
                pass
        if queue_id:
            try:
                ioctl(fd, DRM_IOCTL_ASAHI_QUEUE_DESTROY, bytearray(struct.pack('<II', queue_id, 0)))
            except OSError:
                pass
        if vm_id and bound_ranges:
            unbind_ops = bytearray()
            for addr, size in bound_ranges:
                unbind_ops.extend(struct.pack('<IIQQQ', DRM_ASAHI_BIND_UNBIND, 0, 0, size, addr))
            arr = (ctypes.c_ubyte * len(unbind_ops)).from_buffer(unbind_ops)
            try:
                ioctl(fd, DRM_IOCTL_ASAHI_VM_BIND,
                      bytearray(struct.pack('<IIIIQ', vm_id, len(bound_ranges), 32, 0, ctypes.addressof(arr))))
            except OSError:
                pass
        if vm_id:
            try:
                ioctl(fd, DRM_IOCTL_ASAHI_VM_DESTROY, bytearray(struct.pack('<II', vm_id, 0)))
            except OSError:
                pass
        for mm in mmaps:
            mm.close()
        os.close(fd)


if __name__ == '__main__':
    main()
