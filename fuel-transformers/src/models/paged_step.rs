// SPDX-License-Identifier: MIT OR Apache-2.0
//! The host side of a paged decode step, shared by the models that decode on a
//! [`DeviceKvPool`]: reserve each session's next KV slot (rejecting everything
//! that can be rejected before any session is advanced), bind a layer's pool
//! buffers, and turn a freshly built plan-once step into a held session.

use std::sync::Arc;

use fuel_ir::error::{Error, Result};
use fuel_kv_pool::{PhysBlockId, SessionHandle};
use fuel_tensor::inference_context::{PagedDecodeSession, PagedDecodeTokenData};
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

/// The symbol a held paged graph uses for its flattened KV-write offset where
/// the offset rides a `SymEnv`.
pub(crate) const PAGED_WRITE_SYM: fuel_ir::SymId = fuel_ir::SymId(0);

/// Upload one plan-once step's per-token data. The bytes change per token; the
/// held graph's placeholders do not.
pub(crate) fn upload_paged_token_data(
    dev: &fuel_tensor::Device,
    token: u32,
    (cos, sin): (Vec<f32>, Vec<f32>),
    adv: &PagedAdvance,
    use_device_offset: bool,
) -> Result<PagedDecodeTokenData> {
    let upload = fuel_tensor::pipelined_bridge::upload_host_buffer_to_device;
    Ok(PagedDecodeTokenData {
        token_ids: upload(dev, fuel_ir::HostBuffer::U32(vec![token]))?,
        rope_cos: upload(dev, fuel_ir::HostBuffer::F32(cos))?,
        rope_sin: upload(dev, fuel_ir::HostBuffer::F32(sin))?,
        block_table: upload(dev, fuel_ir::HostBuffer::U32(adv.pt.block_table.clone()))?,
        context_lens: upload(dev, fuel_ir::HostBuffer::U32(adv.pt.context_lens.clone()))?,
        offset: if use_device_offset {
            Some(upload(
                dev,
                fuel_ir::HostBuffer::I64(vec![adv.linear as i64]),
            )?)
        } else {
            None
        },
    })
}

/// A held paged decode graph before its first token is bound.
pub(crate) struct HeldPagedGraph {
    pub(crate) graph: Arc<std::sync::RwLock<fuel_graph::Graph>>,
    pub(crate) logits_node: fuel_graph::NodeId,
    /// `[token_ids, rope_cos, rope_sin, block_table, context_lens]`.
    pub(crate) data_nodes: [fuel_graph::NodeId; 5],
    /// The device write-offset carrier (`None` where the offset rides a SymEnv).
    pub(crate) offset_node: Option<fuel_graph::NodeId>,
    /// Each layer's `(k, v)` pool placeholders.
    pub(crate) kv_nodes: Vec<(fuel_graph::NodeId, fuel_graph::NodeId)>,
    /// The pool buffers, already bound to `kv_nodes`.
    pub(crate) cache: fuel_dispatch::pipelined::StorageCache,
}

impl HeldPagedGraph {
    /// Bind the first token's data, optimize and realize ONCE, and hold the
    /// result. `shape_key` is the model's decode shape key.
    pub(crate) fn realize_into_session(
        self,
        pool: &DeviceKvPool,
        data: &PagedDecodeTokenData,
        linear: usize,
        shape_key: u64,
        max_blocks_cap: usize,
    ) -> Result<(PagedDecodeSession, Vec<f32>)> {
        let [token_ids, rope_cos, rope_sin, block_table, context_lens] = self.data_nodes;
        let mut cache = self.cache;
        cache.insert(token_ids, Arc::clone(&data.token_ids));
        cache.insert(rope_cos, Arc::clone(&data.rope_cos));
        cache.insert(rope_sin, Arc::clone(&data.rope_sin));
        cache.insert(block_table, Arc::clone(&data.block_table));
        cache.insert(context_lens, Arc::clone(&data.context_lens));
        if let (Some(node), Some(off)) = (self.offset_node, data.offset.as_ref()) {
            cache.insert(node, Arc::clone(off));
        }
        let mut sym_env = fuel_ir::SymEnv::new();
        sym_env.bind(PAGED_WRITE_SYM, linear)?;
        let cache = fuel_tensor::inference_context::seed_resident_weights(
            pool.device(),
            &self.graph,
            cache,
        )?;
        let (effective_target, optimized, base_cache, logits) =
            fuel_tensor::pipelined_bridge::prebuild_optimized_env_capturing_cache::<f32>(
                &self.graph,
                self.logits_node,
                &pool.device().clone(),
                cache,
                &sym_env,
            )?;
        let g = pool.geometry();
        let session = PagedDecodeSession::new(
            self.graph,
            optimized,
            effective_target,
            self.logits_node,
            token_ids,
            rope_cos,
            rope_sin,
            block_table,
            context_lens,
            self.kv_nodes,
            self.offset_node,
            PAGED_WRITE_SYM,
            base_cache,
            max_blocks_cap,
            g.n_layers,
            g.block_size,
            pool.dtype(),
            shape_key,
            // Which POOL's block buffers the held cache bakes in: the rebind never
            // re-binds them, so a same-geometry pool swap must invalidate the plan.
            pool.alloc_id(),
        );
        Ok((session, logits))
    }
}
