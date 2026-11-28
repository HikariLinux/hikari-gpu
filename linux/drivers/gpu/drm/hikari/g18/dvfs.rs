// SPDX-License-Identifier: MIT

//! Dynamic voltage and frequency scaling (DVFS) policy and live telemetry for G18.
//!
//! Hardware voltage and clock stepping are executed autonomously by the GPU's
//! `GFX1` firmware and DFender VCM controller against the factory-fused P-state
//! table embedded in the staged firmware image (`S0` and `obj7860`).
//!
//! The host configures the runtime power budget and performance-state ceiling in
//! the shared `objE80` control block before coprocessor boot (and optionally at
//! runtime through debugfs), and reads back live frequency, power, and die
//! temperature telemetry from `obj7860`.

use core::sync::atomic::{AtomicU32, Ordering};

use kernel::prelude::*;

use super::memory::FirmwareImage;

const HEADER_SIGNATURE: u64 = 0x0c8b_6339_83a0_04c0;
const HEADER_BYTES: usize = 0xc8;
const HEADER_OBJ4C0_OFFSET: usize = 0x18;
const HEADER_OBJE80_OFFSET: usize = 0x20;
const HEADER_ROLE_OFFSET: usize = 0x28;
const ROLE_GFX1: u32 = 1;

const OBJ4C0_BYTES: usize = 0x4c0;
const OBJ4C0_S0_OFFSET: usize = 0x000;
const OBJ4C0_EVENT_STATE_OFFSET: usize = 0x1c0;
const OBJ4C0_KTRACE_STATE_OFFSET: usize = 0x1e0;
const OBJ4C0_STATS_STATE_OFFSET: usize = 0x1f0;
const OBJ4C0_PP_OFFSET: usize = 0x481;

const KTRACE_RING_ENTRIES: u32 = 512;
const STATS_RING_ENTRIES: u32 = 256;

const S0_BYTES: usize = 0x2700;
const S0_MAX_PERF_STATE: usize = 0x10e0;
const S0_PERF_FREQS_MHZ: usize = 0x10e4;

const OBJE80_BYTES: usize = 0xe80;
const E80_MAX_POWER_MW: usize = 0x88;
const E80_IF1_MAX_PSTATE_SCALED: usize = 0x8c;
const E80_PPM_MAX_PSTATE_SCALED: usize = 0x90;
const E80_RING_MAX_PSTATE_SCALED: usize = 0x9c;

const PP_BYTES: usize = 0x7860;
const PP_CURRENT_PSTATE: usize = 0x38;
const PP_DEMANDED_SCALED: usize = 0x40;
const PP_CEILING_REASON: usize = 0x44;
const PP_CEILING_SCALED: usize = 0x48;
const PP_EFFECTIVE_SCALED: usize = 0x50;
const PP_TARGET_FREQ_MHZ_F32: usize = 0xac;
const PP_MAX_POWER_MW: usize = 0xacc;
const PP_LIVE_POWER_MW: usize = 0xad0;
const PP_PI_DEMANDED_SCALED: usize = 0xbd0;
const PP_MEASURED_FREQ_MHZ: usize = 0x292c;
const PP_TEMP_C_F32: usize = 0x3d30;

const PSTATE_SCALE: u32 = 100;
const MAX_PSTATES: usize = 16;
const INIT_MSG_VA_MASK: u64 = 0x00ff_ffff_ffff;

/// Live DVFS telemetry snapshot read from the `obj7860` power/performance block.
#[derive(Debug, Copy, Clone)]
pub(crate) struct Telemetry {
    pub(crate) current_pstate: u32,
    pub(crate) max_pstate: u32,
    pub(crate) cap_pstate: u32,
    pub(crate) demanded_scaled: u32,
    pub(crate) pi_demanded_scaled: u32,
    pub(crate) ceiling_scaled: u32,
    pub(crate) ceiling_reason: u32,
    pub(crate) effective_scaled: u32,
    pub(crate) measured_freq_mhz: u32,
    pub(crate) target_freq_tenths_mhz: u32,
    pub(crate) max_freq_mhz: u32,
    pub(crate) min_freq_mhz: u32,
    pub(crate) power_mw: u32,
    pub(crate) max_power_mw: u32,
    pub(crate) temp_tenths_c: i32,
}

/// Discovered G18 DVFS control and telemetry state within the firmware image.
pub(crate) struct Dvfs {
    e80_off: usize,
    pp_off: usize,
    max_pstate: u32,
    max_power_mw: u32,
    freqs_mhz: [u32; MAX_PSTATES],
    cap_pstate: AtomicU32,
}

/// Converts positive/signed IEEE-754 binary32 bits to signed integer tenths using
/// integer arithmetic only (no floating-point registers in kernel context).
fn f32_bits_to_tenths(bits: u32) -> i32 {
    let sign = (bits >> 31) != 0;
    let exp_raw = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp_raw == 0 || exp_raw == 0xff {
        return 0;
    }
    let exp = exp_raw - 127;
    let mant = u64::from(frac | 0x0080_0000);
    let scaled = mant * 10;
    let shift = 23 - exp;
    let mag = if shift >= 64 {
        0
    } else if shift >= 0 {
        scaled >> (shift as u32)
    } else if (-shift) < 30 {
        scaled << ((-shift) as u32)
    } else {
        i32::MAX as u64
    };
    let mag = mag.min(i32::MAX as u64) as i32;
    if sign {
        -mag
    } else {
        mag
    }
}

impl Dvfs {
    /// Discovers `objE80`, `S0`, and `obj7860` inside the staged firmware image from
    /// the `GFX1` boot header and reads the factory-fused P-state frequency table
    /// and power budget.
    pub(crate) fn discover(image: &FirmwareImage, init_messages: [u64; 2]) -> Result<Self> {
        let gfx1_header = init_messages[1]
            .checked_sub(init_messages[0])
            .ok_or(EINVAL)?;
        let gfx1_header = image.slice(gfx1_header, HEADER_BYTES, 8)?;
        if image.read64(gfx1_header)? != HEADER_SIGNATURE
            || image.read32(gfx1_header + HEADER_ROLE_OFFSET)? != ROLE_GFX1
        {
            return Err(EINVAL);
        }

        let obj4c0_va = image.read64(gfx1_header + HEADER_OBJ4C0_OFFSET)?;
        let e80_va = image.read64(gfx1_header + HEADER_OBJE80_OFFSET)?;
        let fw_base = (obj4c0_va & !INIT_MSG_VA_MASK) | (init_messages[0] & INIT_MSG_VA_MASK);

        let obj4c0_off = image.slice(obj4c0_va.checked_sub(fw_base).ok_or(EINVAL)?, OBJ4C0_BYTES, 8)?;
        let e80_off = image.slice(e80_va.checked_sub(fw_base).ok_or(EINVAL)?, OBJE80_BYTES, 8)?;

        let s0_va = image.read64(obj4c0_off + OBJ4C0_S0_OFFSET)?;
        let pp_va = image.read64_unaligned(obj4c0_off + OBJ4C0_PP_OFFSET)?;
        let s0_off = image.slice(s0_va.checked_sub(fw_base).ok_or(EINVAL)?, S0_BYTES, 8)?;
        let pp_off = image.slice(pp_va.checked_sub(fw_base).ok_or(EINVAL)?, PP_BYTES, 8)?;

        let max_pstate = image.read32(s0_off + S0_MAX_PERF_STATE)?;
        if max_pstate == 0 || max_pstate as usize >= MAX_PSTATES {
            return Err(EINVAL);
        }

        let mut freqs_mhz = [0u32; MAX_PSTATES];
        for (i, slot) in freqs_mhz.iter_mut().enumerate().take(max_pstate as usize + 1) {
            *slot = image.read32(s0_off + S0_PERF_FREQS_MHZ + i * 4)?;
        }
        if freqs_mhz[1] == 0 || freqs_mhz[max_pstate as usize] < freqs_mhz[1] {
            return Err(EINVAL);
        }

        let max_power_mw = image.read32(pp_off + PP_MAX_POWER_MW)?;
        if max_power_mw == 0 {
            return Err(EINVAL);
        }

        Ok(Self {
            e80_off,
            pp_off,
            max_pstate,
            max_power_mw,
            freqs_mhz,
            cap_pstate: AtomicU32::new(1),
        })
    }

    /// Programs the initial power budget and P-state ceiling in `objE80`.
    ///
    /// Called before powering on the GPU cluster so `GFX1` initializes its DVFS
    /// arbitration ring with the configured ceiling instead of zero.
    pub(crate) fn configure_initial(&self, image: &FirmwareImage, requested_max: u32) -> Result<u32> {
        let cap = if requested_max == 0 {
            self.max_pstate
        } else {
            requested_max.clamp(1, self.max_pstate)
        };
        image.write32_ordered(self.e80_off + E80_MAX_POWER_MW, self.max_power_mw)?;
        self.set_cap_pstate(image, cap)?;
        Ok(cap)
    }

    /// Updates the maximum allowed GPU P-state (`1..=max_pstate`) in `objE80`.
    pub(crate) fn set_cap_pstate(&self, image: &FirmwareImage, pstate: u32) -> Result<u32> {
        if pstate == 0 || pstate > self.max_pstate {
            return Err(EINVAL);
        }
        let scaled = pstate * PSTATE_SCALE;
        image.write32_ordered(self.e80_off + E80_IF1_MAX_PSTATE_SCALED, scaled)?;
        image.write32_ordered(self.e80_off + E80_RING_MAX_PSTATE_SCALED, scaled)?;
        image.write32_ordered(self.e80_off + E80_PPM_MAX_PSTATE_SCALED, scaled)?;
        self.cap_pstate.store(pstate, Ordering::Release);
        Ok(pstate)
    }

    /// Discovers the coprocessor KTrace and statistics telemetry rings (`(state_offset, entries)`)
    /// from the staged GFX0 and GFX1 `obj4c0` control blocks so the host keeps them drained and
    /// prevents ring-full doorbell storms during active DVFS operation.
    pub(crate) fn discover_telemetry_rings(
        image: &FirmwareImage,
        init_messages: [u64; 2],
        event_state_offset: u32,
    ) -> KVec<(u32, u32)> {
        let mut out = KVec::new();
        let Ok(gfx1_header) = init_messages[1]
            .checked_sub(init_messages[0])
            .ok_or(EINVAL)
            .and_then(|off| image.slice(off, HEADER_BYTES, 8))
        else {
            return out;
        };
        let Ok(gfx0_header) = image.slice(0, HEADER_BYTES, 8) else {
            return out;
        };
        let (Ok(sig0), Ok(sig1)) = (image.read64(gfx0_header), image.read64(gfx1_header)) else {
            return out;
        };
        if sig0 != HEADER_SIGNATURE || sig1 != HEADER_SIGNATURE {
            return out;
        }
        let (Ok(obj0_va), Ok(obj1_va)) = (
            image.read64(gfx0_header + HEADER_OBJ4C0_OFFSET),
            image.read64(gfx1_header + HEADER_OBJ4C0_OFFSET),
        ) else {
            return out;
        };
        let fw_base = (obj0_va & !INIT_MSG_VA_MASK) | (init_messages[0] & INIT_MSG_VA_MASK);
        let (Ok(obj0_off), Ok(obj1_off)) = (
            obj0_va
                .checked_sub(fw_base)
                .ok_or(EINVAL)
                .and_then(|o| image.slice(o, OBJ4C0_BYTES, 8)),
            obj1_va
                .checked_sub(fw_base)
                .ok_or(EINVAL)
                .and_then(|o| image.slice(o, OBJ4C0_BYTES, 8)),
        ) else {
            return out;
        };
        let Ok(ev0_va) = image.read64(obj0_off + OBJ4C0_EVENT_STATE_OFFSET) else {
            return out;
        };
        let Some(ev0_rel) = ev0_va.checked_sub(fw_base) else {
            return out;
        };
        let Some(va_delta) = ev0_rel.checked_sub(u64::from(event_state_offset)) else {
            return out;
        };

        for obj_off in [obj0_off, obj1_off] {
            for (field, entries) in [
                (OBJ4C0_KTRACE_STATE_OFFSET, KTRACE_RING_ENTRIES),
                (OBJ4C0_STATS_STATE_OFFSET, STATS_RING_ENTRIES),
            ] {
                let Ok(ring_va) = image.read64(obj_off + field) else {
                    continue;
                };
                let Some(img_off) = ring_va
                    .checked_sub(fw_base)
                    .and_then(|rel| rel.checked_sub(va_delta))
                    .and_then(|o| u32::try_from(o).ok())
                else {
                    continue;
                };
                if let Ok(reader) = image.telemetry_ring(img_off, entries) {
                    if reader.is_unused(image).unwrap_or(false) {
                        let _ = out.push((img_off, entries), GFP_KERNEL);
                    }
                }
            }
        }
        out
    }

    /// Maximum hardware frequency reported to DRM userspace, in kHz.
    pub(crate) fn max_frequency_khz(&self) -> u32 {
        self.freqs_mhz[self.max_pstate as usize].saturating_mul(1000)
    }

    /// Frequency of a specific P-state in MHz, or `0` if out of range.
    pub(crate) fn freq_mhz(&self, pstate: u32) -> u32 {
        self.freqs_mhz.get(pstate as usize).copied().unwrap_or(0)
    }

    pub(crate) fn max_pstate(&self) -> u32 {
        self.max_pstate
    }

    pub(crate) fn max_power_mw(&self) -> u32 {
        self.max_power_mw
    }

    /// Reads a live DVFS telemetry snapshot from `obj7860`.
    pub(crate) fn telemetry(&self, image: &FirmwareImage) -> Result<Telemetry> {
        let target_bits = image.read32(self.pp_off + PP_TARGET_FREQ_MHZ_F32)?;
        let temp_bits = image.read32(self.pp_off + PP_TEMP_C_F32)?;
        Ok(Telemetry {
            current_pstate: image.read32(self.pp_off + PP_CURRENT_PSTATE)?,
            max_pstate: self.max_pstate,
            cap_pstate: self.cap_pstate.load(Ordering::Acquire),
            demanded_scaled: image.read32(self.pp_off + PP_DEMANDED_SCALED)?,
            pi_demanded_scaled: image.read32(self.pp_off + PP_PI_DEMANDED_SCALED)?,
            ceiling_scaled: image.read32(self.pp_off + PP_CEILING_SCALED)?,
            ceiling_reason: image.read32(self.pp_off + PP_CEILING_REASON)?,
            effective_scaled: image.read32(self.pp_off + PP_EFFECTIVE_SCALED)?,
            measured_freq_mhz: image.read32(self.pp_off + PP_MEASURED_FREQ_MHZ)?,
            target_freq_tenths_mhz: f32_bits_to_tenths(target_bits).max(0) as u32,
            max_freq_mhz: self.freqs_mhz[self.max_pstate as usize],
            min_freq_mhz: self.freqs_mhz[1],
            power_mw: image.read32(self.pp_off + PP_LIVE_POWER_MW)?,
            max_power_mw: self.max_power_mw,
            temp_tenths_c: f32_bits_to_tenths(temp_bits),
        })
    }
}
