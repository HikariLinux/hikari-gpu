// SPDX-License-Identifier: MIT

use kernel::{
    device::{Bound, Device},
    firmware::Firmware,
    prelude::*,
};

use super::{
    frame::{User, Zls},
    layout::PAGE,
    render_layout::{user_gpu_address, CODE_BASE},
};

const HEADER: usize = 192;
const RECORD: usize = 16;
const MAX_PAGES: usize = 128;

pub(super) struct Input {
    firmware: Firmware,
    count: usize,
    pub(super) output: u64,
    pub(super) user: User,
}

fn u32_at(data: &[u8], offset: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        data.get(offset..offset + 4)
            .ok_or(EINVAL)?
            .try_into()
            .map_err(|_| EINVAL)?,
    ))
}

fn u64_at(data: &[u8], offset: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        data.get(offset..offset + 8)
            .ok_or(EINVAL)?
            .try_into()
            .map_err(|_| EINVAL)?,
    ))
}

impl Input {
    pub(super) fn load(dev: &Device<Bound>) -> Result<Self> {
        let firmware = Firmware::request(c"hikari/g18-render.bin", dev)?;
        let data = firmware.data();
        if data.len() < PAGE as usize
            || data.get(..4) != Some(b"HGR1")
            || u32_at(data, 4)? != 1
            || u32_at(data, 12)? != PAGE as u32
            || u32_at(data, 16)? != 64
            || u32_at(data, 20)? != 64
            || u32_at(data, 24)? != 256
            || u32_at(data, 28)? != 1
            || u64_at(data, 40)? != data.len() as u64
        {
            return Err(EINVAL);
        }
        let count = u32_at(data, 8)? as usize;
        if count == 0 || count > MAX_PAGES || data.len() != (count + 1) * PAGE as usize {
            return Err(EINVAL);
        }
        let word = |index: usize| u64_at(data, 64 + index * 8);
        let user = User {
            ta_10110: word(0)?,
            ta_10118: word(1)?,
            ta_1c950: word(2)?,
            ta_1c880: [word(3)?, word(4)?],
            fragment_15380: word(5)?,
            fragment_15370: [word(6)?, word(7)?],
            fragment_16460: word(8)?,
            fragment_7456: word(9)?,
            fragment_7472: word(10)?,
            zls: Zls::DEFAULT,
            fragment_varyings_mode: 0,
        };
        let input = Self {
            count,
            output: u64_at(data, 32)?,
            user,
            firmware,
        };
        let mut previous = 0;
        let mut outputs = 0;
        for index in 0..count {
            let (address, bytes) = input.page(index)?;
            if address < previous
                || address % PAGE != 0
                || address.checked_add(PAGE).is_none_or(|end| end > 1 << 42)
            {
                return Err(EINVAL);
            }
            previous = address + PAGE;
            if address == input.output {
                outputs += 1;
                if bytes.iter().any(|&byte| byte != 0xa5) {
                    return Err(EINVAL);
                }
            }
        }
        if outputs != 1 {
            return Err(EINVAL);
        }
        for address in [
            user.ta_10110,
            user.ta_10118,
            user.ta_1c950 & 0xffff_ffffff,
            user.ta_1c880[0],
            user.ta_1c880[1],
            user.fragment_15380,
            user.fragment_15370[0],
            user.fragment_15370[1],
            user.fragment_16460,
            user.fragment_7456,
            user.fragment_7472,
        ] {
            let mut found = false;
            for index in 0..count {
                let (base, _) = input.page(index)?;
                found |= base <= address && address - base < PAGE;
            }
            if !found {
                return Err(EINVAL);
            }
        }
        Ok(input)
    }

    pub(super) fn len(&self) -> usize {
        self.count
    }

    pub(super) fn code_end(&self) -> Result<u64> {
        let mut end = CODE_BASE;
        for index in 0..self.count {
            let address = self.page(index)?.0;
            if address < CODE_BASE {
                end = end.max(user_gpu_address(address) + PAGE);
            }
        }
        Ok(end)
    }

    pub(super) fn page(&self, index: usize) -> Result<(u64, &[u8])> {
        if index >= self.count {
            return Err(EINVAL);
        }
        let data = self.firmware.data();
        let record = HEADER + index * RECORD;
        let offset = u32_at(data, record + 8)? as usize;
        if offset != (index + 1) * PAGE as usize || u32_at(data, record + 12)? != PAGE as u32 {
            return Err(EINVAL);
        }
        Ok((
            u64_at(data, record)?,
            data.get(offset..offset + PAGE as usize).ok_or(EINVAL)?,
        ))
    }
}
