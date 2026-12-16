// SPDX-License-Identifier: MIT OR Apache-2.0
//! Paged-storage decode for [`LagunaModel`]: K/V live in a shared
//! [`DeviceKvPool`], attention is `Op::PagedAttn`, and sliding layers bound it
//! by the model's window. The pool keeps every token for every layer.
//!
//! [`LagunaModel::forward_paged_step_persistent`] builds and optimizes one
//! graph per session and re-binds only each token's data. Expert routing is part
//! of the graph, so each realization selects experts again. Rows of a batched
//! step build their own graphs and run one after another: routing is built for
//! one row at a time.

use std::ops::Range;
use std::sync::{Arc, RwLock};

use fuel_dispatch::pipelined::StorageCache;
use fuel_ir::error::{Error, Result};
use fuel_ir::{DType, Shape};
use fuel_kv_pool::{PhysBlockId, SessionHandle};
use fuel_tensor::Device;
use fuel_tensor::inference_context::{PagedDecodePlan, PagedDecodeSession};
use fuel_tensor::kv_block_pool_device::DeviceKvPool;
use fuel_tensor::lazy::Tensor;
use fuel_tensor::persistent_decode::DecodeBackbone;

/// The logits, each layer's `(k, v)` pool placeholders, and the node ids each layer made.
type PagedLogits = (
    Tensor,
    Vec<(fuel_graph::NodeId, fuel_graph::NodeId)>,
    Vec<Range<usize>>,
);

use crate::models::lazy_laguna::{LagunaAttentionKind, LagunaModel, LagunaRope};
use crate::models::paged_step::{
    HeldPagedGraph, PAGED_WRITE_SYM, PagedAdvance, bind_pool_layer, reserve_paged_slot_padded,
    reserve_paged_slots, upload_paged_token_data,
};

const WHO: &str = "LagunaModel paged step";

/// One row of a paged step: its token, where it lands, and its page table.
struct Row<'a> {
    token: u32,
    position: usize,
    write: (PhysBlockId, usize),
    block_table: &'a [u32],
    context_len: u32,
}

/// The tensors one rotary setting contributes to a step.
struct Rotary {
    cos: Tensor,
    sin: Tensor,
    dim: usize,
}

/// Where a step writes its new key and value.
enum KvWrite {
    /// A concrete (block, slot), for a graph used once.
    Slot((PhysBlockId, usize)),
    /// A flattened offset bound per token, for a held graph: a device tensor,
    /// or `None` where it rides the `SymEnv`.
    Offset(Option<Tensor>),
}

/// What every layer of one row's step reads.
struct StepInputs<'a> {
    pool: &'a DeviceKvPool,
    block_table: Tensor,
    context_lens: Tensor,
    write: KvWrite,
    full: Rotary,
    sliding: Rotary,
    /// Where each layer's output is pinned (row 181), or `None` to leave
    /// placement to the planner.
    layer_devices: Option<&'a [Device]>,
}

/// The ops a layer map pins: the matmuls, which carry the layer's weights and
/// have a kernel on every GPU backend. Pinning an op that has none on the
/// device would run its CPU kernel on a device input with no copy between;
/// the rest of the layer follows its inputs and the planner's fallback.
fn is_weight_matmul(op: &fuel_graph::Op) -> bool {
    use fuel_graph::registry::FusedOpParams as P;
    matches!(op, fuel_graph::Op::MatMul)
        || matches!(
            op,
            fuel_graph::Op::Fused(_, P::IndexedMatMul { .. } | P::IndexedBf16MatMul { .. })
        )
}

impl LagunaModel {
    /// Feed one token to `session` and return its logits.
    pub fn forward_paged_step(
        &self,
        token: u32,
        pool: &mut DeviceKvPool,
        session: SessionHandle,
    ) -> Result<Vec<f32>> {
        let mut rows = self.forward_paged_step_batched(&[token], pool, &[session])?;
        rows.pop()
            .ok_or_else(|| Error::Msg("LagunaModel: paged step returned no row".into()))
    }

    /// One token for each of `sessions`; one logits row per session, in order.
    /// Everything that can be rejected is rejected before any session moves.
    pub fn forward_paged_step_batched(
        &self,
        tokens: &[u32],
        pool: &mut DeviceKvPool,
        sessions: &[SessionHandle],
    ) -> Result<Vec<Vec<f32>>> {
        self.paged_batched_placed(tokens, pool, sessions, None)
    }

    /// [`Self::forward_paged_step`] with each layer pinned to a device:
    /// `layer_devices[i]` is where layer `i`'s output lives, so a stretch of
    /// layers on one device runs there and the planner inserts the copy where
    /// two neighbours differ. One entry per layer, or the step is refused
    /// before any session moves.
    pub fn forward_paged_step_placed(
        &self,
        token: u32,
        pool: &mut DeviceKvPool,
        session: SessionHandle,
        layer_devices: &[Device],
    ) -> Result<Vec<f32>> {
        let n = self.config.num_hidden_layers;
        if layer_devices.len() != n {
            return Err(Error::Msg(format!(
                "LagunaModel::forward_paged_step_placed: {} layer devices for {n} layers (need one per layer)",
                layer_devices.len(),
            )));
        }
        let mut rows =
            self.paged_batched_placed(&[token], pool, &[session], Some(layer_devices))?;
        rows.pop()
            .ok_or_else(|| Error::Msg("LagunaModel: paged step returned no row".into()))
    }

    fn paged_batched_placed(
        &self,
        tokens: &[u32],
        pool: &mut DeviceKvPool,
        sessions: &[SessionHandle],
        layer_devices: Option<&[Device]>,
    ) -> Result<Vec<Vec<f32>>> {
        const WHO: &str = "LagunaModel::forward_paged_step_batched";
        if tokens.is_empty() || tokens.len() != sessions.len() {
            return Err(Error::Msg(format!(
                "{WHO}: {} tokens for {} sessions (need equal, >= 1)",
                tokens.len(),
                sessions.len(),
            )));
        }
        self.check_paged_step(tokens, pool)?;
        let reserved = reserve_paged_slots(WHO, pool, sessions)?;
        let width = reserved.pt.max_blocks;
        tokens
            .iter()
            .enumerate()
            .map(|(i, &token)| {
                self.run_paged_row(
                    pool,
                    layer_devices,
                    &Row {
                        token,
                        position: reserved.positions[i],
                        write: reserved.writes[i],
                        block_table: &reserved.pt.block_table[i * width..(i + 1) * width],
                        context_len: reserved.pt.context_lens[i],
                    },
                )
            })
            .collect()
    }

    /// The paged scheduler's per-token entry. `PlanOnce` builds and optimizes
    /// the step's graph on the first token and holds it in `decode_session`;
    /// later tokens re-bind the token, rotary rows, page table, length and write
    /// offset. `Replan` drops any held graph and builds the step afresh.
    ///
    /// `max_blocks_cap` fixes the held graph's page-table width and must cover
    /// every block the session will use; a smaller one is an error that leaves
    /// the session where it was.
    pub fn forward_paged_step_persistent(
        &self,
        token: u32,
        pool: &mut DeviceKvPool,
        session: SessionHandle,
        max_blocks_cap: usize,
        plan: PagedDecodePlan,
        decode_session: &mut Option<PagedDecodeSession>,
    ) -> Result<Vec<f32>> {
        if matches!(plan, PagedDecodePlan::Replan) {
            *decode_session = None;
            return self.forward_paged_step(token, pool, session);
        }
        self.check_paged_step(&[token], pool)?;
        let g = pool.geometry();
        let (n_layers, block_size) = (g.n_layers, g.block_size);
        if let Some(held) = decode_session.as_ref()
            && !held.is_valid_for(
                max_blocks_cap,
                n_layers,
                block_size,
                pool.dtype(),
                self.decode_shape_key(),
                pool.alloc_id(),
            )
        {
            *decode_session = None;
        }
        let adv = reserve_paged_slot_padded(WHO, pool, session, max_blocks_cap)?;
        if let Some(held) = decode_session.as_ref() {
            // What the graph was built with decides the offset carrier.
            let data = self.paged_token_data(pool, token, &adv, held.offset_node().is_some())?;
            let sym_env = held.per_token_sym_env(adv.linear)?;
            match held.realize_token(&pool.device().clone(), data, &sym_env) {
                // The session is already advanced: rebuild for the same token.
                Err(e) if matches!(e.root_cause(), Error::TopologyChanged { .. }) => {
                    *decode_session = None
                }
                other => return other,
            }
        }
        let use_device_offset = pool.device().is_cpu() || pool.device().is_cuda();
        let held = self.build_held_graph(pool, max_blocks_cap, use_device_offset)?;
        let data = self.paged_token_data(pool, token, &adv, use_device_offset)?;
        let (held, logits) = held.realize_into_session(
            pool,
            &data,
            adv.linear,
            self.decode_shape_key(),
            max_blocks_cap,
        )?;
        *decode_session = Some(held);
        Ok(logits)
    }

    /// One token's data for the held graph. Both rotary settings share a row:
    /// the full-attention one first, the sliding one after it.
    fn paged_token_data(
        &self,
        pool: &DeviceKvPool,
        token: u32,
        adv: &PagedAdvance,
        use_device_offset: bool,
    ) -> Result<fuel_tensor::inference_context::PagedDecodeTokenData> {
        let cfg = &self.config;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for rope in [&cfg.full_rope, &cfg.sliding_rope] {
            let dim = rope.rotary_dim(cfg.head_dim)?;
            let (c, s) = rope.frequencies(dim)?.tables(adv.tok_pos, 1);
            cos.extend(c);
            sin.extend(s);
        }
        upload_paged_token_data(pool.device(), token, (cos, sin), adv, use_device_offset)
    }

    /// The one-token step over placeholders, its pool buffers bound.
    fn build_held_graph(
        &self,
        pool: &DeviceKvPool,
        max_blocks_cap: usize,
        use_device_offset: bool,
    ) -> Result<HeldPagedGraph> {
        let cfg = &self.config;
        let embed = Tensor::from_f32(
            self.weights.token_embedding.clone(),
            Shape::from_dims(&[cfg.vocab_size, cfg.hidden_size]),
            pool.device(),
        )?;
        let token_ids = embed.const_placeholder_like(Shape::from_dims(&[1]), DType::U32);
        let h = embed
            .index_select(0, &token_ids)?
            .reshape(Shape::from_dims(&[1, 1, cfg.hidden_size]))?;
        let full_dim = cfg.full_rope.rotary_dim(cfg.head_dim)?;
        let sliding_dim = cfg.sliding_rope.rotary_dim(cfg.head_dim)?;
        let rope_shape = Shape::from_dims(&[1, full_dim + sliding_dim]);
        let cos = h.const_placeholder_like(rope_shape.clone(), DType::F32);
        let sin = h.const_placeholder_like(rope_shape, DType::F32);
        let rotary = |start: usize, dim: usize| -> Result<Rotary> {
            Ok(Rotary {
                cos: cos.slice(1_usize, start, dim)?,
                sin: sin.slice(1_usize, start, dim)?,
                dim,
            })
        };
        let step = StepInputs {
            pool,
            block_table: h
                .const_placeholder_like(Shape::from_dims(&[1, max_blocks_cap.max(1)]), DType::U32),
            context_lens: h.const_placeholder_like(Shape::from_dims(&[1]), DType::U32),
            write: KvWrite::Offset(
                use_device_offset
                    .then(|| h.const_placeholder_like(Shape::from_dims(&[]), DType::I64)),
            ),
            full: rotary(0, full_dim)?,
            sliding: rotary(full_dim, sliding_dim)?,
            layer_devices: None,
        };
        let mut cache = StorageCache::new();
        let (logits, kv_nodes, _) = self.paged_logits(h, &step, &mut cache)?;
        let offset_node = match &step.write {
            KvWrite::Offset(off) => off.as_ref().map(|t| t.graph_tensor().id()),
            KvWrite::Slot(_) => None,
        };
        Ok(HeldPagedGraph {
            logits_node: logits.graph_tensor().id(),
            graph: logits.graph_tensor().graph().clone(),
            data_nodes: [
                token_ids.graph_tensor().id(),
                cos.graph_tensor().id(),
                sin.graph_tensor().id(),
                step.block_table.graph_tensor().id(),
                step.context_lens.graph_tensor().id(),
            ],
            offset_node,
            kv_nodes,
            cache,
        })
    }

    /// Every layer, the final norm and the head: `[vocab_size]` f32 logits and
    /// each layer's `(k, v)` pool placeholders, which `cache` binds.
    fn paged_logits(
        &self,
        mut h: Tensor,
        step: &StepInputs<'_>,
        cache: &mut StorageCache,
    ) -> Result<PagedLogits> {
        let cfg = &self.config;
        let pool = step.pool;
        // The offset write addresses the pool with blocks and slots collapsed.
        let shape = match step.write {
            KvWrite::Slot(_) => pool.pool_shape().clone(),
            KvWrite::Offset(_) => pool.pool_shape_flat(),
        };
        let mut kv_nodes = Vec::with_capacity(cfg.num_hidden_layers);
        // The node ids each layer made: its weight Consts are among them.
        let mut layer_nodes: Vec<Range<usize>> = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let k_ph = h.const_placeholder_like(shape.clone(), pool.dtype());
            let v_ph = h.const_placeholder_like(shape.clone(), pool.dtype());
            kv_nodes.push(bind_pool_layer(WHO, pool, i, &k_ph, &v_ph, cache)?);
            let first_node = h.graph_tensor().graph().read().unwrap().len();
            h = self.apply_paged_layer(i, &h, (&k_ph, &v_ph), step)?;
            layer_nodes.push(first_node..h.graph_tensor().graph().read().unwrap().len());
            if let Some(devices) = step.layer_devices {
                // Pin every node the layer made, not just its output: a hint on
                // the output alone leaves the planner free to run the layer's
                // matmuls wherever it costs least.
                let loc = devices[i].location();
                let pool_loc = pool.layer_device(i).unwrap_or(pool.device()).location();
                let graph = h.graph_tensor().graph();
                let mut g = graph.write().unwrap();
                for n in first_node..g.len() {
                    let id = fuel_graph::NodeId(n);
                    // A Const stays placeless: its consumer's device makes the
                    // copy. Tagged to a device, it would be read as already
                    // there while its bytes still sit on the host.
                    let op = &g.node(id).op;
                    // The write into the KV pool runs where the layer's pool lives;
                    // attention is left to the planner, which reads the pool where it is
                    // and falls back to the CPU kernel with a copy where the device has none.
                    let at_pool = matches!(op, fuel_graph::Op::WriteSlice { .. });
                    if at_pool {
                        g.set_placement(id, pool_loc);
                    } else if is_weight_matmul(op) {
                        g.set_placement(id, loc);
                    }
                }
            }
        }
        let normed =
            h.rms_norm_affine(Arc::clone(&self.weights.final_norm_gain), cfg.rms_norm_eps)?;
        let logits = self
            .weights
            .output
            .apply_linear(&normed, cfg.hidden_size, cfg.vocab_size)?
            .reshape(Shape::from_dims(&[cfg.vocab_size]))?
            .to_dtype(DType::F32)?;
        Ok((logits, kv_nodes, layer_nodes))
    }

    fn check_paged_step(&self, tokens: &[u32], pool: &DeviceKvPool) -> Result<()> {
        let cfg = &self.config;
        cfg.validate()?;
        let err = |m: String| Err(Error::Msg(format!("LagunaModel paged step: {m}")));
        if self.weights.layers.len() != cfg.num_hidden_layers {
            return err(format!(
                "config has {} layers, weights have {}",
                cfg.num_hidden_layers,
                self.weights.layers.len(),
            ));
        }
        for rope in [&cfg.full_rope, &cfg.sliding_rope] {
            rope.frequencies(rope.rotary_dim(cfg.head_dim)?)?;
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= cfg.vocab_size) {
            return err(format!("token {t} out of range for {}", cfg.vocab_size));
        }
        if !matches!(pool.dtype(), DType::F32 | DType::BF16 | DType::F16) {
            return err(format!("unsupported pool dtype {:?}", pool.dtype()));
        }
        let g = pool.geometry();
        let want = (cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim);
        if (g.n_layers, g.n_kv_heads, g.head_dim) != want {
            return err(format!(
                "pool geometry (layers, kv heads, head_dim) is {:?}, the model needs {want:?}",
                (g.n_layers, g.n_kv_heads, g.head_dim),
            ));
        }
        Ok(())
    }

    fn run_paged_row(
        &self,
        pool: &DeviceKvPool,
        layer_devices: Option<&[Device]>,
        row: &Row<'_>,
    ) -> Result<Vec<f32>> {
        let device = pool.device().clone();
        let (logits, cache, _) = self.seeded_row(pool, layer_devices, row)?;
        // A layer map that names other devices is a mixed graph: the realize
        // needs those devices' handles, which an ordinal cannot rebuild.
        let extra: Vec<&Device> = layer_devices
            .unwrap_or(&[])
            .iter()
            .filter(|d| d.location() != device.location())
            .collect();
        if !extra.is_empty() {
            return fuel_tensor::pipelined_bridge::realize_one_as_multi_device_with_initial::<f32>(
                logits.graph_tensor().graph(),
                logits.graph_tensor().id(),
                &device,
                &extra,
                cache,
            );
        }
        fuel_tensor::pipelined_bridge::realize_one_as_with_initial::<f32>(
            logits.graph_tensor().graph(),
            logits.graph_tensor().id(),
            &device,
            cache,
        )
    }

    /// One row's graph with its weights seeded where each layer runs, ready to
    /// realize; the third value is the node range each layer made.
    fn seeded_row(
        &self,
        pool: &DeviceKvPool,
        layer_devices: Option<&[Device]>,
        row: &Row<'_>,
    ) -> Result<(Tensor, StorageCache, Vec<Range<usize>>)> {
        let cfg = &self.config;
        let device = pool.device().clone();
        let h = Tensor::embed_tokens(
            self.weights.token_embedding.clone(),
            cfg.vocab_size,
            cfg.hidden_size,
            &[row.token],
            &device,
        )?;
        let rotary = |rope: &LagunaRope| -> Result<Rotary> {
            let dim = rope.rotary_dim(cfg.head_dim)?;
            let (cos, sin) = rope.frequencies(dim)?.tables(row.position, 1);
            let shape = Shape::from_dims(&[1, dim]);
            Ok(Rotary {
                cos: h.const_f32_like(cos, shape.clone())?,
                sin: h.const_f32_like(sin, shape)?,
                dim,
            })
        };
        let step = StepInputs {
            pool,
            block_table: h.const_u32_like(
                row.block_table.to_vec(),
                Shape::from_dims(&[1, row.block_table.len()]),
            )?,
            context_lens: h.const_u32_like(vec![row.context_len], Shape::from_dims(&[1]))?,
            write: KvWrite::Slot(row.write),
            full: rotary(&cfg.full_rope)?,
            sliding: rotary(&cfg.sliding_rope)?,
            layer_devices,
        };
        let mut cache = StorageCache::new();
        let (logits, _, layer_nodes) = self.paged_logits(h, &step, &mut cache)?;
        let cache = self.seed_weights_per_layer(
            &device,
            layer_devices,
            &layer_nodes,
            logits.graph_tensor().graph(),
            cache,
        )?;
        Ok((logits, cache, layer_nodes))
    }

    /// Seeds each layer's weights on that layer's own device, and every other weight
    /// (embedding, final norm, head) on the pool device. Without a layer map this is
    /// the single-device seeding.
    fn seed_weights_per_layer(
        &self,
        pool_device: &Device,
        layer_devices: Option<&[Device]>,
        layer_nodes: &[Range<usize>],
        graph: &Arc<RwLock<fuel_graph::Graph>>,
        mut cache: StorageCache,
    ) -> Result<StorageCache> {
        use fuel_tensor::inference_context::{seed_resident_weights, seed_resident_weights_where};
        let Some(devices) = layer_devices else {
            return seed_resident_weights(pool_device, graph, cache);
        };
        for (i, dev) in devices.iter().enumerate() {
            if dev.location() == pool_device.location() {
                continue;
            }
            let range = layer_nodes.get(i).cloned().unwrap_or(0..0);
            cache = seed_resident_weights_where(dev, graph, cache, |id| range.contains(&id.0))?;
        }
        seed_resident_weights(pool_device, graph, cache)
    }

    fn apply_paged_layer(
        &self,
        i: usize,
        x: &Tensor,
        (k_ph, v_ph): (&Tensor, &Tensor),
        step: &StepInputs<'_>,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let layer = &self.weights.layers[i];
        let heads = cfg.attention_heads[i];
        let (hidden, d, kv) = (cfg.hidden_size, cfg.head_dim, cfg.num_key_value_heads);
        let (rope, window) = match cfg.attention_kinds[i] {
            LagunaAttentionKind::Full => (&step.full, None),
            LagunaAttentionKind::Sliding => (&step.sliding, cfg.sliding_window),
        };
        // The pool may hold f16 or bf16; rotation and the FFN stay in f32.
        let stored = step.pool.dtype();
        let normed = x.rms_norm_affine(layer.attn_norm_gain.clone(), cfg.rms_norm_eps)?;
        let q = layer
            .attn_q
            .apply_linear(&normed, hidden, heads * d)?
            .split_heads(heads, d)?
            .rms_norm_affine(layer.q_norm_gain.clone(), cfg.rms_norm_eps)?
            .rope_partial(&rope.cos, &rope.sin, rope.dim)?
            .to_dtype(stored)?;
        let k = layer
            .attn_k
            .apply_linear(&normed, hidden, kv * d)?
            .split_heads(kv, d)?
            .rms_norm_affine(layer.k_norm_gain.clone(), cfg.rms_norm_eps)?
            .rope_partial(&rope.cos, &rope.sin, rope.dim)?
            .to_dtype(stored)?;
        let v = layer
            .attn_v
            .apply_linear(&normed, hidden, kv * d)?
            .split_heads(kv, d)?
            .to_dtype(stored)?;
        let scale = (1.0 / (d as f64).sqrt()) as f32;
        let attended = match &step.write {
            KvWrite::Slot(slot) => step.pool.build_decode_attn_windowed(
                k_ph,
                v_ph,
                &q,
                &k,
                &v,
                &step.block_table,
                &step.context_lens,
                &[*slot],
                scale,
                window,
            )?,
            KvWrite::Offset(offset) => step.pool.build_decode_attn_off_windowed(
                k_ph,
                v_ph,
                &q,
                &k,
                &v,
                &step.block_table,
                &step.context_lens,
                offset.as_ref(),
                PAGED_WRITE_SYM,
                scale,
                window,
            )?,
        }
        .to_dtype(x.dtype())?;
        let h = x.add(&self.gate_and_project(&normed, layer, heads, attended)?)?;

        let normed = h.rms_norm_affine(layer.ffn_norm_gain.clone(), cfg.rms_norm_eps)?;
        h.add(&self.feed_forward(i, &normed)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::lazy_laguna::LagunaConfig;
    use crate::models::lazy_laguna::tests::{
        PER_HEAD, TOKENS, TOL, model, quantized_pair, tiny_json, worst,
    };
    use fuel_tensor::Device;

    fn tiny() -> LagunaModel {
        model(
            LagunaConfig::from_hf_json_str(&tiny_json(PER_HEAD)).unwrap(),
            0.0,
        )
    }

    /// Blocks of two tokens, so the window (3) and the prompt both cross
    /// block boundaries.
    fn pool(m: &LagunaModel) -> DeviceKvPool {
        pool_on(m, &Device::cpu())
    }

    fn pool_on(m: &LagunaModel, device: &Device) -> DeviceKvPool {
        let cfg = &m.config;
        let geometry = fuel_kv_pool::KvGeometry {
            n_layers: cfg.num_hidden_layers,
            num_blocks: 16,
            block_size: 2,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            elem_size: 4,
        };
        DeviceKvPool::new(geometry, DType::F32, device).unwrap()
    }

    /// The worst difference between `rows[i]`, the logits after `TOKENS[i]`,
    /// and the full forward pass of `m`.
    fn against_forward(m: &LagunaModel, rows: &[Vec<f32>]) -> f32 {
        let all = m.forward(&TOKENS).unwrap().realize_f32();
        let vocab = m.config.vocab_size;
        assert_eq!(rows.len(), TOKENS.len());
        rows.iter()
            .enumerate()
            .map(|(i, row)| worst(row, &all[i * vocab..(i + 1) * vocab]))
            .fold(0.0, f32::max)
    }

    fn decode(m: &LagunaModel) -> Vec<Vec<f32>> {
        decode_on(m, &Device::cpu())
    }

    fn decode_on(m: &LagunaModel, device: &Device) -> Vec<Vec<f32>> {
        let mut pool = pool_on(m, device);
        let session = pool.core_mut().open();
        TOKENS
            .iter()
            .map(|&t| m.forward_paged_step(t, &mut pool, session).unwrap())
            .collect()
    }

    /// Every paged route takes its weights from the device's weight registry, so two
    /// held plans share one device copy. The registry pins the source array: that pin
    /// is what shows the route went through it.
    #[test]
    fn paged_routes_share_resident_weights() {
        use fuel_tensor::inference_context::PagedDecodePlan;
        for route in ["step", "persistent"] {
            let m = tiny();
            let pins = || {
                let fuel_tensor::lazy::WeightStorage::F32(q) = &m.weights.layers[0].attn_q else {
                    panic!("the tiny model's weights are f32");
                };
                [
                    Arc::strong_count(&m.weights.token_embedding),
                    Arc::strong_count(q),
                ]
            };
            let unpinned = pins();
            let mut pool = pool(&m);
            let s = pool.core_mut().open();
            match route {
                "step" => {
                    m.forward_paged_step(1, &mut pool, s).unwrap();
                }
                _ => {
                    let mut ds = None;
                    m.forward_paged_step_persistent(
                        1,
                        &mut pool,
                        s,
                        4,
                        PagedDecodePlan::PlanOnce,
                        &mut ds,
                    )
                    .unwrap();
                }
            }
            assert!(
                pins()
                    .iter()
                    .zip(unpinned)
                    .all(|(now, before)| *now > before),
                "{route}: weights were uploaded outside the registry"
            );
        }
    }

    #[test]
    fn paged_decode_matches_the_full_forward() {
        let m = tiny();
        let d = against_forward(&m, &decode(&m));
        println!("paged decode: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    #[test]
    fn paged_decode_matches_with_stacked_experts() {
        let (_, stacked) = quantized_pair();
        let d = against_forward(&stacked, &decode(&stacked));
        println!("paged decode, stacked experts: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// The paged path with its pool on CUDA against the CPU full forward, with
    /// f32 experts and with Q4_K / Q6_K stacks. Where each op runs is the
    /// planner's choice; at this size it keeps the expert matmuls on the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    fn paged_decode_on_cuda_matches_the_cpu_forward() {
        fuel_test_support::require_gpu_run_lock();
        let device = fuel_tensor::cuda_backend::new_device(0).unwrap();
        let (_, stacked) = quantized_pair();
        for (name, m) in [("f32 experts", tiny()), ("stacked experts", stacked)] {
            let d = against_forward(&m, &decode_on(&m, &device));
            println!("cuda paged decode, {name}: worst difference {d:e}");
            assert!(d < TOL, "{name}: worst difference {d:e}");
        }
    }

    /// The paged path, rebuilt each step and held, with its pool on a Vulkan
    /// device against the CPU full forward. Where each op runs is the planner's
    /// choice; the test checks that `MatMul` ran on Vulkan, and with stacked
    /// experts that `IndexedMatMul` did too.
    #[cfg(feature = "vulkan")]
    #[test]
    fn paged_decode_on_vulkan_matches_the_cpu_forward() {
        fuel_test_support::require_gpu_run_lock();
        let device = fuel_tensor::vulkan_backend::new_device_from_env().unwrap();
        let (_, stacked) = quantized_pair();
        for (name, m) in [("f32 experts", tiny()), ("stacked experts", stacked)] {
            fuel_dispatch::compiled::op_profile::set_enabled(true);
            let _ = fuel_dispatch::compiled::op_profile::take();
            let held = decode_held_on(&m, &device).0;
            for (route, rows) in [("rebuilt", decode_on(&m, &device)), ("held", held)] {
                let d = against_forward(&m, &rows);
                println!("vulkan paged decode, {name}, {route}: worst difference {d:e}");
                assert!(d < TOL, "{name}, {route}: worst difference {d:e}");
            }
            let launches = fuel_dispatch::compiled::op_profile::take();
            fuel_dispatch::compiled::op_profile::set_enabled(false);
            assert!(
                launches.iter().any(|r| r.0 == "MatMul" && r.1 == "Vulkan"),
                "{name}: no MatMul ran on Vulkan: {launches:?}"
            );
            assert!(
                name == "f32 experts"
                    || launches
                        .iter()
                        .any(|r| r.0 == "IndexedMatMul" && r.1 == "Vulkan"),
                "{name}: no IndexedMatMul ran on Vulkan: {launches:?}"
            );
        }
    }

    /// A layer map of the wrong length is refused before any session moves.
    #[test]
    fn a_layer_map_of_the_wrong_length_is_an_error_not_a_panic() {
        let m = tiny();
        let mut pool = pool(&m);
        let session = pool.core_mut().open();
        let short = vec![Device::cpu(); m.config.num_hidden_layers - 1];
        let err = m
            .forward_paged_step_placed(TOKENS[0], &mut pool, session, &short)
            .expect_err("must decline");
        assert!(err.to_string().contains("one per layer"), "{err}");
        // The refused step moved nothing: the same session still decodes.
        let all_cpu = vec![Device::cpu(); m.config.num_hidden_layers];
        m.forward_paged_step_placed(TOKENS[0], &mut pool, session, &all_cpu)
            .unwrap();
    }

    /// Pinning every layer to the CPU is the unplaced decode.
    #[test]
    fn an_all_cpu_layer_map_matches_the_unplaced_decode() {
        let m = tiny();
        let map = vec![Device::cpu(); m.config.num_hidden_layers];
        let mut pool = pool(&m);
        let session = pool.core_mut().open();
        let rows: Vec<Vec<f32>> = TOKENS
            .iter()
            .map(|&t| {
                m.forward_paged_step_placed(t, &mut pool, session, &map)
                    .unwrap()
            })
            .collect();
        let d = against_forward(&m, &rows);
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// The first half of the layers on the CPU and the rest on Vulkan, with
    /// the pool on the CPU, matches the CPU forward; the Vulkan half really
    /// ran there.
    #[cfg(feature = "vulkan")]
    #[test]
    fn a_layer_split_over_cpu_and_vulkan_matches_the_cpu_forward() {
        fuel_test_support::require_gpu_run_lock();
        let vk = fuel_tensor::vulkan_backend::new_device_from_env().unwrap();
        let m = tiny();
        let n = m.config.num_hidden_layers;
        let map: Vec<Device> = (0..n)
            .map(|i| if i < n / 2 { Device::cpu() } else { vk.clone() })
            .collect();
        fuel_dispatch::compiled::op_profile::set_enabled(true);
        let _ = fuel_dispatch::compiled::op_profile::take();
        let mut pool = pool(&m);
        let session = pool.core_mut().open();
        let rows: Vec<Vec<f32>> = TOKENS
            .iter()
            .map(|&t| {
                m.forward_paged_step_placed(t, &mut pool, session, &map)
                    .unwrap()
            })
            .collect();
        let launches = fuel_dispatch::compiled::op_profile::take();
        fuel_dispatch::compiled::op_profile::set_enabled(false);
        let d = against_forward(&m, &rows);
        assert!(d < TOL, "worst difference {d:e}");
        assert!(
            launches.iter().any(|r| r.0 == "MatMul" && r.1 == "Vulkan"),
            "no MatMul ran on Vulkan: {launches:?}"
        );
        assert!(
            launches.iter().any(|r| r.0 == "MatMul" && r.1 == "Cpu"),
            "no MatMul ran on the CPU: {launches:?}"
        );
    }

    /// Read back, not inferred: after seeding, every weight Const a layer made
    /// is resident on that layer's device. A layer deliberately on the CPU
    /// reports the CPU (the positive control), a layer on Vulkan reports Vulkan.
    #[cfg(feature = "vulkan")]
    #[test]
    fn seeded_layer_weights_sit_on_the_layers_device() {
        fuel_test_support::require_gpu_run_lock();
        let vk = fuel_tensor::vulkan_backend::new_device_from_env().unwrap();
        let m = tiny();
        let n = m.config.num_hidden_layers;
        let map: Vec<Device> = (0..n)
            .map(|i| if i < n / 2 { Device::cpu() } else { vk.clone() })
            .collect();
        let mut pool = pool(&m);
        let session = pool.core_mut().open();
        let reserved = reserve_paged_slots("test", &mut pool, &[session]).unwrap();
        let width = reserved.pt.max_blocks;
        let row = Row {
            token: TOKENS[0],
            position: reserved.positions[0],
            write: reserved.writes[0],
            block_table: &reserved.pt.block_table[..width],
            context_len: reserved.pt.context_lens[0],
        };
        let (logits, cache, layer_nodes) = m.seeded_row(&pool, Some(&map), &row).unwrap();
        let graph = logits.graph_tensor().graph();
        let g = graph.read().unwrap();
        let (mut on_cpu, mut on_vk) = (0, 0);
        for (i, range) in layer_nodes.iter().enumerate() {
            for (id, _) in g.const_origins().filter(|(id, _)| range.contains(&id.0)) {
                // A weight the residency cap or the host copy leaves out is read
                // from the graph where it runs, so only seeded ones carry a claim.
                let Some(storage) = cache.get(&id) else {
                    continue;
                };
                let loc = storage.read().unwrap().inner.location();
                assert_eq!(
                    loc,
                    Some(map[i].location()),
                    "layer {i} weight {id:?} sits on {loc:?}, layer is on {:?}",
                    map[i].location()
                );
                if map[i].location() == fuel_ir::DeviceLocation::Cpu {
                    on_cpu += 1;
                } else {
                    on_vk += 1;
                }
            }
        }
        assert!(
            on_cpu > 0 && on_vk > 0,
            "cpu {on_cpu} vulkan {on_vk}: a side had no weights"
        );
    }

    fn pool_placed(m: &LagunaModel, devices: &[Device]) -> DeviceKvPool {
        let cfg = &m.config;
        let geometry = fuel_kv_pool::KvGeometry {
            n_layers: cfg.num_hidden_layers,
            num_blocks: 16,
            block_size: 2,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            elem_size: 4,
        };
        DeviceKvPool::new_placed(geometry, DType::F32, devices).unwrap()
    }

    /// A pool whose layers are all on the CPU decodes like the single-device pool.
    #[test]
    fn a_placed_pool_on_the_cpu_matches_the_unplaced_decode() {
        let m = tiny();
        let map = vec![Device::cpu(); m.config.num_hidden_layers];
        let mut pool = pool_placed(&m, &map);
        assert!(pool.layer_device(0).is_some());
        assert!(pool.layer_device(map.len()).is_none());
        let session = pool.core_mut().open();
        let rows: Vec<Vec<f32>> = TOKENS
            .iter()
            .map(|&t| {
                m.forward_paged_step_placed(t, &mut pool, session, &map)
                    .unwrap()
            })
            .collect();
        let d = against_forward(&m, &rows);
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// One device short is an error, not a pool.
    #[test]
    fn a_placed_pool_needs_one_device_per_layer() {
        let m = tiny();
        let cfg = &m.config;
        let geometry = fuel_kv_pool::KvGeometry {
            n_layers: cfg.num_hidden_layers,
            num_blocks: 4,
            block_size: 2,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            elem_size: 4,
        };
        let short = vec![Device::cpu(); cfg.num_hidden_layers - 1];
        let err = DeviceKvPool::new_placed(geometry, DType::F32, &short)
            .err()
            .expect("must decline");
        assert!(err.to_string().contains("one per layer"), "{err}");
    }

    /// Each layer's cache beside its layer: the first half on the CPU, the rest on Vulkan.
    #[cfg(feature = "vulkan")]
    #[test]
    fn a_layer_split_with_per_device_pools_matches_the_cpu_forward() {
        fuel_test_support::require_gpu_run_lock();
        let vk = fuel_tensor::vulkan_backend::new_device_from_env().unwrap();
        let m = tiny();
        let n = m.config.num_hidden_layers;
        let map: Vec<Device> = (0..n)
            .map(|i| if i < n / 2 { Device::cpu() } else { vk.clone() })
            .collect();
        let mut pool = pool_placed(&m, &map);
        let session = pool.core_mut().open();
        let rows: Vec<Vec<f32>> = TOKENS
            .iter()
            .map(|&t| {
                m.forward_paged_step_placed(t, &mut pool, session, &map)
                    .unwrap()
            })
            .collect();
        let d = against_forward(&m, &rows);
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// The comparison can see the window and the two rotary settings.
    #[test]
    fn paged_comparison_notices_the_window_and_the_two_ropes() {
        type Mutation = fn(&mut LagunaConfig);
        let cases: [(&str, Mutation); 2] = [
            ("window off by one", |c| c.sliding_window = Some(4)),
            ("one rope for both kinds", |c| {
                c.sliding_rope = c.full_rope.clone();
            }),
        ];
        let right = tiny();
        for (name, mutate) in cases {
            let mut wrong = right.clone();
            mutate(&mut wrong.config);
            let held = decode_held(&wrong).0;
            for (path, rows) in [("rebuilt", decode(&wrong)), ("held", held)] {
                let d = against_forward(&right, &rows);
                println!("{name}, {path}: worst difference {d:e}");
                assert!(d > 10.0 * TOL, "{name}, {path}: moved by only {d:e}");
            }
        }
    }

    fn decode_held(m: &LagunaModel) -> (Vec<Vec<f32>>, Option<PagedDecodeSession>) {
        decode_held_on(m, &Device::cpu())
    }

    fn decode_held_on(
        m: &LagunaModel,
        device: &Device,
    ) -> (Vec<Vec<f32>>, Option<PagedDecodeSession>) {
        let mut pool = pool_on(m, device);
        let session = pool.core_mut().open();
        let mut held = None;
        let rows = TOKENS
            .iter()
            .map(|&t| {
                m.forward_paged_step_persistent(
                    t,
                    &mut pool,
                    session,
                    8,
                    PagedDecodePlan::PlanOnce,
                    &mut held,
                )
                .unwrap()
            })
            .collect();
        (rows, held)
    }

    /// One graph serves every token after the first, and the expert choice,
    /// which is data-dependent, is made again each time.
    /// (The tiny model's picks differ from position to position, so a frozen
    /// choice would not match the full forward pass.)
    #[test]
    fn held_paged_decode_reuses_one_graph() {
        let (_, stacked) = quantized_pair();
        for m in [tiny(), stacked] {
            let (rows, held) = decode_held(&m);
            let d = against_forward(&m, &rows);
            println!("held paged decode: worst difference {d:e}");
            assert!(d < TOL, "worst difference {d:e}");
            let held = held.expect("PlanOnce holds a session");
            assert_eq!(held.realize_count(), TOKENS.len() - 1);
        }
    }

    /// Two sessions at different positions in one call each get their own
    /// history.
    #[test]
    fn batched_paged_rows_keep_to_their_own_sessions() {
        let m = tiny();
        let mut pool = pool(&m);
        let (a, b) = (pool.core_mut().open(), pool.core_mut().open());
        for &t in &TOKENS[..3] {
            m.forward_paged_step(t, &mut pool, a).unwrap();
        }
        let rows = m
            .forward_paged_step_batched(&[TOKENS[3], TOKENS[0]], &mut pool, &[a, b])
            .unwrap();
        let all = m.forward(&TOKENS).unwrap().realize_f32();
        let vocab = m.config.vocab_size;
        assert!(worst(&rows[0], &all[3 * vocab..4 * vocab]) < TOL);
        assert!(worst(&rows[1], &all[..vocab]) < TOL);
    }

    #[test]
    fn a_refused_paged_step_leaves_the_session_where_it_was() {
        let m = tiny();
        let mut pool = pool(&m);
        let session = pool.core_mut().open();
        m.forward_paged_step(TOKENS[0], &mut pool, session).unwrap();
        let out_of_range = m.config.vocab_size as u32;
        assert!(
            m.forward_paged_step(out_of_range, &mut pool, session)
                .is_err()
        );
        assert_eq!(pool.core().filled_tokens(session), Some(1));
    }
}
