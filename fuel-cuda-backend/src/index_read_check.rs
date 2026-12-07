// SPDX-License-Identifier: MIT OR Apache-2.0
//! The typed decline for out-of-range CUDA index READS (`index_select`, `gather`; GAP-415).
//!
//! The copy kernels skip an out-of-range index and cannot raise. The CUDA `index_select` and
//! `gather` dispatch wrappers call [`check_launched`] after each launch: it enqueues a
//! device-side count, drains the stream and reports the first offending index.
//!
//! Inside a graph capture a sync is not allowed, so a captured replay is not checked.

use std::ffi::c_void;

use baracuda_driver::DeviceBuffer;
use baracuda_kernels_sys as sys;
use fuel_ir::{Error, Result};

use crate::CudaDevice;
use crate::baracuda::status::check as status_check;
use crate::byte_storage::CudaStorageBytes;
use crate::error::WrapErr;

/// Check one index read that has just been launched: the first `numel` U32 values of `index`
/// against `bound`. Does nothing while this thread is capturing a run.
pub fn check_launched(
    op: &'static str,
    index: &CudaStorageBytes,
    numel: usize,
    bound: usize,
) -> Result<()> {
    if crate::capture::thread_is_capturing() {
        return Ok(());
    }
    let mut reads = IndexReadChecks::default();
    reads.note(op, index, numel, bound)?;
    reads.check()
}

struct Noted {
    op: &'static str,
    index: CudaStorageBytes,
    numel: usize,
    bound: usize,
}

struct PerDevice {
    device: CudaDevice,
    flag: DeviceBuffer<u32>,
    noted: Vec<Noted>,
}

/// Index reads that have been counted on the device and not checked yet.
#[derive(Default)]
pub struct IndexReadChecks {
    devices: Vec<PerDevice>,
}

impl IndexReadChecks {
    /// Enqueue a bounds count over the first `numel` U32 values of `index` against `bound`.
    pub fn note(
        &mut self,
        op: &'static str,
        index: &CudaStorageBytes,
        numel: usize,
        bound: usize,
    ) -> Result<()> {
        if numel == 0 {
            return Ok(());
        }
        if index.len_bytes() < numel * 4 {
            return Err(Error::Msg(format!(
                "{op}: index buffer holds {} bytes, {numel} indices need {}",
                index.len_bytes(),
                numel * 4
            ))
            .bt());
        }
        let device = index.device().clone();
        let at = self
            .devices
            .iter()
            .position(|d| d.device.location() == device.location());
        let (at, clear) = match at {
            Some(at) => (at, 0),
            None => {
                let flag = device.alloc_zeros::<u32>(1)?;
                self.devices.push(PerDevice {
                    device: device.clone(),
                    flag,
                    noted: Vec::new(),
                });
                (self.devices.len() - 1, 1)
            }
        };
        let slot = &mut self.devices[at];
        // U32 indices are read as i32 here, as the copy kernels read them: a value past
        // i32::MAX is negative to both and counts as out of range.
        // SAFETY: `index` holds at least `numel` 4-byte values (checked above), `flag` holds
        // one u32, and both live on `device`, whose stream the launch is enqueued on.
        let status = unsafe {
            sys::baracuda_kernels_index_bounds_i32_run(
                numel as i64,
                bound as i64,
                index.buffer().as_raw().0 as *const c_void,
                slot.flag.as_raw().0 as *mut c_void,
                clear,
                device.stream().as_raw(),
            )
        };
        status_check(status, "index_bounds")?;
        slot.noted.push(Noted {
            op,
            index: index.clone_handle(),
            numel,
            bound,
        });
        Ok(())
    }

    /// Drain each noted device and return [`Error::InvalidIndex`] for the first noted index
    /// that is out of range. Clears what was checked.
    pub fn check(&mut self) -> Result<()> {
        for d in std::mem::take(&mut self.devices) {
            d.device.synchronize()?;
            let mut count = [0_u32; 1];
            d.flag.copy_to_host(&mut count).w()?;
            if count[0] == 0 {
                continue;
            }
            for n in &d.noted {
                let bytes = n.index.to_cpu_bytes()?;
                for raw in bytes.as_chunks::<4>().0.iter().take(n.numel) {
                    let index = u32::from_le_bytes(*raw) as usize;
                    if index >= n.bound {
                        return Err(Error::InvalidIndex {
                            op: n.op,
                            index,
                            size: n.bound,
                        }
                        .bt());
                    }
                }
            }
            return Err(Error::Msg(format!(
                "index_bounds counted {} out-of-range indices that a host read does not find",
                count[0]
            ))
            .bt());
        }
        Ok(())
    }
}
