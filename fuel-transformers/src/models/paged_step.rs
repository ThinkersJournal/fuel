// SPDX-License-Identifier: MIT OR Apache-2.0
//! The host side of a paged decode step, shared by the models that decode on a
//! [`DeviceKvPool`]: reserve each session's next KV slot (rejecting everything
//! that can be rejected before any session is advanced) and bind a layer's pool
//! buffers.

use std::sync::Arc;

use fuel_ir::error::{Error, Result};
use fuel_kv_pool::{PhysBlockId, SessionHandle};
use fuel_tensor::kv_block_pool_device::{DeviceKvPool, PageTableHost};
use fuel_tensor::lazy::Tensor;

/// Bind layer `li`'s pool K/V buffers to the two placeholders, returning their
/// node ids. A layer with no pool buffer is a typed `Err`.
pub(crate) fn bind_pool_layer(
    who: &str,
    pool: &DeviceKvPool,
    li: usize,
    k_ph: &Tensor,
    v_ph: &Tensor,
    cache: &mut fuel_dispatch::pipelined::StorageCache,
) -> Result<(fuel_graph::NodeId, fuel_graph::NodeId)> {
    let (Some(k_arc), Some(v_arc)) = (pool.k_pool(li), pool.v_pool(li)) else {
        return Err(Error::Msg(format!("{who}: no K/V pool buffer for layer {li}")).bt());
    };
    let (k_id, v_id) = (k_ph.graph_tensor().id(), v_ph.graph_tensor().id());
    cache.insert(k_id, Arc::clone(k_arc));
    cache.insert(v_id, Arc::clone(v_arc));
    Ok((k_id, v_id))
}

/// What [`reserve_paged_slot_padded`] reserved for one plan-once step.
pub(crate) struct PagedAdvance {
    /// The absolute position the new token lands at.
    pub(crate) tok_pos: usize,
    /// `phys * block_size + slot`: the flattened KV-write offset.
    pub(crate) linear: usize,
    /// The capacity-padded page table.
    pub(crate) pt: PageTableHost,
}

/// What [`reserve_paged_slots`] reserved for one step.
pub(crate) struct PagedReservation {
    pub(crate) positions: Vec<usize>,
    pub(crate) writes: Vec<(PhysBlockId, usize)>,
    pub(crate) pt: PageTableHost,
}

/// Reserve this step's KV slots: each session's position, the (block, slot)
/// it will write, and the materialized page table. Capacity is verified
/// BEFORE any session is mutated.
pub(crate) fn reserve_paged_slots(
    who: &str,
    pool: &mut DeviceKvPool,
    sessions: &[SessionHandle],
) -> Result<PagedReservation> {
    let positions = paged_positions(who, pool, sessions)?;
    let needed = paged_blocks_needed(who, pool, sessions, &positions)?;
    check_paged_capacity(who, pool, needed)?;
    let writes = claim_paged_writes(who, pool, sessions, &positions)?;
    let pt = pool
        .materialize_block_table(sessions)
        .map_err(|e| Error::Msg(format!("{who}: block-table materialize failed: {e:?}")).bt())?;
    Ok(PagedReservation {
        positions,
        writes,
        pt,
    })
}

/// Reserve one plan-once step's KV slot for ONE session: the position, the
/// flattened write offset and the capacity-padded page table. Same discipline as
/// [`reserve_paged_slots`]: every rejection (unknown session, a cap too small to
/// hold the token's block, a pool without the blocks it needs) happens BEFORE the
/// session is advanced, so a failed step leaves the session where it was.
pub(crate) fn reserve_paged_slot_padded(
    who: &str,
    pool: &mut DeviceKvPool,
    session: SessionHandle,
    max_blocks_cap: usize,
) -> Result<PagedAdvance> {
    let sessions = [session];
    let positions = paged_positions(who, pool, &sessions)?;
    let tok_pos = positions[0];
    let block_size = pool.geometry().block_size;
    let blocks_after = (tok_pos + 1).div_ceil(block_size);
    if blocks_after > max_blocks_cap {
        return Err(Error::Msg(format!(
            "{who}: the session needs {blocks_after} blocks after this token but max_blocks_cap is {max_blocks_cap}"
        ))
        .bt());
    }
    let needed = paged_blocks_needed(who, pool, &sessions, &positions)?;
    check_paged_capacity(who, pool, needed)?;
    let writes = claim_paged_writes(who, pool, &sessions, &positions)?;
    let (phys, slot) = writes[0];
    let linear = phys as usize * block_size + slot;
    let pt = pool
        .materialize_block_table_padded(&sessions, max_blocks_cap)
        .map_err(|e| {
            Error::Msg(format!(
                "{who}: padded block-table materialize failed: {e:?}"
            ))
            .bt()
        })?;
    Ok(PagedAdvance {
        tok_pos,
        linear,
        pt,
    })
}

/// Each session's current length (= the position the new token lands at).
pub(crate) fn paged_positions(
    who: &str,
    pool: &DeviceKvPool,
    sessions: &[SessionHandle],
) -> Result<Vec<usize>> {
    sessions
        .iter()
        .map(|&s| {
            pool.core()
                .filled_tokens(s)
                .ok_or_else(|| Error::Msg(format!("{who}: unknown session")).bt())
        })
        .collect()
}

/// Typed error unless the pool has `needed` free blocks.
pub(crate) fn check_paged_capacity(who: &str, pool: &DeviceKvPool, needed: usize) -> Result<()> {
    let free = pool.core().free_blocks();
    if needed > free {
        return Err(Error::Msg(format!("{who}: batch needs {needed} blocks, {free} free")).bt());
    }
    Ok(())
}

/// Append one token to every session and return each row's write target.
/// Mutates the pool: call only after the capacity check.
pub(crate) fn claim_paged_writes(
    who: &str,
    pool: &mut DeviceKvPool,
    sessions: &[SessionHandle],
    positions: &[usize],
) -> Result<Vec<(PhysBlockId, usize)>> {
    let block_size = pool.geometry().block_size;
    let mut writes = Vec::with_capacity(sessions.len());
    for (&s, &pos_b) in sessions.iter().zip(positions) {
        pool.core_mut()
            .append(s, 1)
            .map_err(|e| Error::Msg(format!("{who}: block append failed: {e:?}")).bt())?;
        let phys = pool.ensure_writable_block(s, pos_b / block_size)?;
        writes.push((phys, pos_b % block_size));
    }
    Ok(writes)
}

/// Blocks the step must allocate: one per session at a block boundary, plus
/// one per shared (refcount > 1) frontier block that copy-on-write will split.
pub(crate) fn paged_blocks_needed(
    who: &str,
    pool: &DeviceKvPool,
    sessions: &[SessionHandle],
    positions: &[usize],
) -> Result<usize> {
    let block_size = pool.geometry().block_size;
    let mut needed = 0usize;
    for (&s, &pos_b) in sessions.iter().zip(positions) {
        if pos_b % block_size == 0 {
            needed += 1;
            continue;
        }
        let frontier = pool
            .core()
            .resident_block(s, pos_b / block_size)
            .ok_or_else(|| Error::Msg(format!("{who}: frontier block not resident")).bt())?;
        if pool.core().block_refcount(frontier) > 1 {
            needed += 1;
        }
    }
    Ok(needed)
}
