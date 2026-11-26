#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Concurrent multi-client isolated GPU VM 3D render verifier for G18 /dev/dri/renderD128.

Verifies:
  1. Unprivileged access (works without CAP_SYS_ADMIN when run as non-root user e.g. nobody).
  2. 4 simultaneous DRM clients (hardware GPU contexts 3..6, KSM queue pairs [22,23]..[28,29])
     binding overlapping GPU VAs (e.g. 0x100_0005_8000) with DIFFERENT resolutions (64x64 and
     512x512) and DIFFERENT GEM buffers, rendering concurrently across threads!
  3. 5th concurrent client cleanly receives EBUSY while all 4 hardware slots are occupied.
  4. Slot recycling: closing one client frees its hardware context slot so a 5th client can
     immediately open, bind, render, and verify pixel-exact output on the reused slot.
"""

import argparse
import ctypes
import errno
import fcntl
import mmap
import os
import struct
import sys
import threading
import time
from pathlib import Path

from test_userspace_render import (
    DRM_ASAHI_BARRIER_NONE,
    DRM_ASAHI_BIND_READ,
    DRM_ASAHI_BIND_UNBIND,
    DRM_ASAHI_BIND_WRITE,
    DRM_ASAHI_CMD_G18_RENDER,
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
    ioctl,
    load_hgr1,
)


class IsolatedClient:
    def __init__(self, device, name, fx):
        self.device = device
        self.name = name
        self.fx = fx
        self.w = fx['width']
        self.h = fx['height']
        self.stride = fx['stride']
        self.fb_size = self.stride * self.h
        self.fd = None
        self.vm_id = 0
        self.queue_id = 0
        self.syncobj = 0
        self.mmaps = []
        self.bound_ranges = []
        self.fb_mm = None
        self.fb_off = 0

    def open_and_bind(self):
        self.fd = os.open(self.device, os.O_RDWR)
        params_buf = (ctypes.c_ubyte * 600)()
        req = bytearray(struct.pack('<IIQQ', 0, 0, ctypes.addressof(params_buf), len(params_buf)))
        ioctl(self.fd, DRM_IOCTL_ASAHI_GET_PARAMS, req)
        features, gen, _, _, chip_id = struct.unpack_from('<QIIII', bytes(params_buf), 0)
        assert gen == 18 and chip_id == 0x8152 and (features & 1) == 1

        req = bytearray(struct.pack('<QQII', 0, 0, 0, 0))
        ioctl(self.fd, DRM_IOCTL_ASAHI_VM_CREATE, req)
        _, _, self.vm_id, _ = struct.unpack('<QQII', req)

        req = bytearray(struct.pack('<IIIIQ', 0, self.vm_id, 1, 0, 0))
        ioctl(self.fd, DRM_IOCTL_ASAHI_QUEUE_CREATE, req)
        _, _, _, self.queue_id, _ = struct.unpack('<IIIIQ', req)

        bind_ops = bytearray()
        for addr, blob in self.fx['runs']:
            size = len(blob)
            req = bytearray(struct.pack('<QIIII', size, DRM_ASAHI_GEM_WRITEBACK, 0, 0, 0))
            ioctl(self.fd, DRM_IOCTL_ASAHI_GEM_CREATE, req)
            _, _, _, handle, _ = struct.unpack('<QIIII', req)

            req = bytearray(struct.pack('<IIQ', handle, 0, 0))
            ioctl(self.fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, req)
            _, _, mmap_off = struct.unpack('<IIQ', req)

            mm = mmap.mmap(self.fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=mmap_off)
            mm[:size] = blob
            self.mmaps.append(mm)

            if addr <= self.fx['output_gpu'] < addr + size:
                self.fb_mm = mm
                self.fb_off = self.fx['output_gpu'] - addr
            bind_ops.extend(struct.pack('<IIQQQ', DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
                                        handle, 0, size, addr))
            self.bound_ranges.append((addr, size))

        assert self.fb_mm is not None
        ops_arr = (ctypes.c_ubyte * len(bind_ops)).from_buffer(bind_ops)
        req = bytearray(struct.pack('<IIIIQ', self.vm_id, len(self.fx['runs']), 32, 0, ctypes.addressof(ops_arr)))
        ioctl(self.fd, DRM_IOCTL_ASAHI_VM_BIND, req)

        req = bytearray(struct.pack('<II', 0, 0))
        ioctl(self.fd, DRM_IOCTL_SYNCOBJ_CREATE, req)
        self.syncobj, _ = struct.unpack('<II', req)

    def render_frames(self, count, sentinel_base):
        expected_row = bytes((255, 0, 0, 255)) * self.w
        times = []
        for i in range(1, count + 1):
            sentinel = (sentinel_base + i) & 0xff
            self.fb_mm[self.fb_off:self.fb_off + self.fb_size] = bytes([sentinel]) * self.fb_size
            payload = struct.pack('<IIII11Q', 0, self.w, self.h, 0, *self.fx['user_words'])
            cmd = struct.pack('<HHHH', DRM_ASAHI_CMD_G18_RENDER, len(payload),
                              DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE) + payload
            cmd_arr = (ctypes.c_ubyte * len(cmd)).from_buffer(bytearray(cmd))
            sync_bytes = bytearray(struct.pack('<IIQ', DRM_ASAHI_SYNC_SYNCOBJ, self.syncobj, 0))
            sync_arr = (ctypes.c_ubyte * len(sync_bytes)).from_buffer(sync_bytes)
            sub = bytearray(struct.pack('<QQIIIIII',
                                        ctypes.addressof(sync_arr), ctypes.addressof(cmd_arr),
                                        0, self.queue_id, 0, 1, len(cmd), 0))
            t0 = time.monotonic()
            ioctl(self.fd, DRM_IOCTL_ASAHI_SUBMIT, sub)

            handles = (ctypes.c_uint32 * 1)(self.syncobj)
            deadline_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC) + 5_000_000_000
            wait_req = bytearray(struct.pack('<QqIIII', ctypes.addressof(handles), deadline_ns,
                                             1, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, 0, 0))
            ioctl(self.fd, DRM_IOCTL_SYNCOBJ_WAIT, wait_req)
            times.append((time.monotonic() - t0) * 1000.0)

            raw = bytes(self.fb_mm[self.fb_off:self.fb_off + self.fb_size])
            for y in range(self.h):
                row = raw[y * self.stride:y * self.stride + self.w * 4]
                if row != expected_row:
                    raise AssertionError(
                        f'[{self.name}] frame {i} row {y} mismatch: got {row[:16].hex()}'
                    )
        return times

    def close(self):
        if self.fd is None:
            return
        if self.syncobj:
            try:
                ioctl(self.fd, DRM_IOCTL_SYNCOBJ_DESTROY, bytearray(struct.pack('<II', self.syncobj, 0)))
            except OSError:
                pass
        if self.queue_id:
            try:
                ioctl(self.fd, DRM_IOCTL_ASAHI_QUEUE_DESTROY, bytearray(struct.pack('<II', self.queue_id, 0)))
            except OSError:
                pass
        if self.vm_id and self.bound_ranges:
            unbind_ops = bytearray()
            for addr, size in self.bound_ranges:
                unbind_ops.extend(struct.pack('<IIQQQ', DRM_ASAHI_BIND_UNBIND, 0, 0, size, addr))
            arr = (ctypes.c_ubyte * len(unbind_ops)).from_buffer(unbind_ops)
            try:
                ioctl(self.fd, DRM_IOCTL_ASAHI_VM_BIND,
                      bytearray(struct.pack('<IIIIQ', self.vm_id, len(self.bound_ranges), 32, 0, ctypes.addressof(arr))))
            except OSError:
                pass
        if self.vm_id:
            try:
                ioctl(self.fd, DRM_IOCTL_ASAHI_VM_DESTROY, bytearray(struct.pack('<II', self.vm_id, 0)))
            except OSError:
                pass
        for mm in self.mmaps:
            mm.close()
        os.close(self.fd)
        self.fd = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fx64', type=Path, help='64x64 HGR1 fixture')
    parser.add_argument('fx512', type=Path, help='512x512 HGR1 fixture')
    parser.add_argument('--device', default='/dev/dri/renderD128')
    parser.add_argument('--frames64', type=int, default=20)
    parser.add_argument('--frames512', type=int, default=10)
    args = parser.parse_args()

    print(f'Running as uid={os.getuid()} euid={os.geteuid()} gid={os.getgid()}')
    fx64 = load_hgr1(args.fx64)
    fx512 = load_hgr1(args.fx512)
    print(f'Overlapping output VA check: fx64={fx64["output_gpu"]:#x}, fx512={fx512["output_gpu"]:#x}')
    assert fx64['output_gpu'] == fx512['output_gpu'], 'Expected identical overlapping output VA'

    # 1. Open and bind 4 isolated clients simultaneously (overlapping GPU VAs!)
    specs = [
        ('C0-64x64', fx64, args.frames64, 0x10),
        ('C1-512x512', fx512, args.frames512, 0x40),
        ('C2-64x64', fx64, args.frames64, 0x70),
        ('C3-512x512', fx512, args.frames512, 0xa0),
    ]
    clients = [IsolatedClient(args.device, name, fx) for name, fx, _, _ in specs]
    try:
        for c in clients:
            c.open_and_bind()
            print(f'  [{c.name}] opened & bound isolated VM ({c.w}x{c.h} @ {c.fx["output_gpu"]:#x})')

        # 2. Verify 5th concurrent client cleanly gets EBUSY
        try:
            fd5 = os.open(args.device, os.O_RDWR)
            os.close(fd5)
            raise AssertionError('Expected 5th concurrent open to fail with EBUSY, but it succeeded!')
        except OSError as e:
            assert e.errno == errno.EBUSY, f'Expected EBUSY on 5th open, got {e}'
            print(f'  [C4-overflow] correctly rejected with EBUSY (all 4 isolated hardware contexts busy)')

        # 3. Render concurrently across all 4 isolated clients simultaneously!
        barrier = threading.Barrier(len(clients))
        results = {}
        errors = []

        def worker(idx, client, nframes, sbase):
            try:
                barrier.wait()
                times = client.render_frames(nframes, sbase)
                results[client.name] = times
            except BaseException as exc:
                errors.append((client.name, exc))

        t_start = time.monotonic()
        threads = [
            threading.Thread(target=worker, args=(i, clients[i], specs[i][2], specs[i][3]))
            for i in range(len(clients))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall_ms = (time.monotonic() - t_start) * 1000.0
        if errors:
            raise AssertionError(f'Concurrent client errors: {errors}')

        total_frames = 0
        for name, _, nframes, _ in specs:
            ts = results[name]
            total_frames += len(ts)
            print(f'  [{name}] {len(ts)}/{nframes} frames PASS '
                  f'(min={min(ts):.2f} ms, avg={sum(ts)/len(ts):.2f} ms, max={max(ts):.2f} ms)')
        print(f'  Concurrent phase: {total_frames} total frames across 4 isolated contexts in {wall_ms:.1f} ms')

        # 4. Verify slot recycling: close client 1 (512x512), open new client C4 (64x64) on freed slot
        clients[1].close()
        print('  [C1-512x512] closed (hardware context slot freed)')
        c4 = IsolatedClient(args.device, 'C4-recycled-64x64', fx64)
        clients[1] = c4
        c4.open_and_bind()
        ts4 = c4.render_frames(10, 0xd0)
        print(f'  [{c4.name}] 10/10 frames PASS on recycled slot (avg={sum(ts4)/len(ts4):.2f} ms)')

        print(f'MULTICLIENT_ISOLATED_PASS uid={os.getuid()} total_frames={total_frames + 10}')
    finally:
        for c in clients:
            c.close()


if __name__ == '__main__':
    main()
