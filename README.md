# hikari-gpu

Hikari Linux Rust DRM GPU driver (`hikari`) for Apple Silicon, currently bringing up Apple M6 (T8152 / G18G A0).

## Highlights

- **Clean-room MIT / `GPL-2.0-only OR MIT` Rust DRM driver** under `linux/drivers/gpu/drm/hikari/` with Mesa 26.1.6-compatible UAPI in `linux/include/uapi/drm/asahi_drm.h`.
- **Per-client isolated 4-level UAT page tables** with O(1) `GPTBAT` `ttb0` switching and ASID-scoped TLBI, dynamically multiplexing unlimited DRM clients over hardware slots.
- **Decoupled Compute (CDM) queue** on ASID 7 / queue 30 for native compute and Vulkan/Metal workloads alongside 3D TBDR render (VDM/FDM) up to 4096×4096 with ZLS depth/stencil support.
- **Dynamic GPU DVFS (`P1..=P13`, `502..=1735 MHz`)** using factory-fused M6 operating points and power budget (`36445 mW`), live `/sys/kernel/debug/hikari-g18/dvfs` telemetry/cap control, and automatic draining of all four firmware KTrace/Stats telemetry rings.

## Layout

- `linux/drivers/gpu/drm/hikari/` — Kernel Rust DRM driver (`hikari.ko`)
- `linux/include/uapi/drm/asahi_drm.h` — Userspace DRM ioctl interface
- `tests/gpu/` — Standalone userspace DRM render, multi-client isolation, Mesa UAPI, and HDMI 3D verifiers

## License

New standalone files and tests are licensed under the MIT License (see `LICENSE`). Kernel driver source files carry per-file SPDX headers (`MIT` or `GPL-2.0-only OR MIT`).
