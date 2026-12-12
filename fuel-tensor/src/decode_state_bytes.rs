// SPDX-License-Identifier: MIT OR Apache-2.0
//! The byte form of a session's decode state (ROADMAP row 132): what a consumer writes to a
//! checkpoint and reads back into a fresh session.
//!
//! Only the state a model carries between steps is held: per layer, the attention keys and values
//! or a fixed recurrent state, plus the position. Token history, sampler state and compiled plans
//! are not here; the consumer keeps the first two and a plan is rebuilt on the first step.
//!
//! **Layout** (version 1, all integers little-endian):
//! `"FUELSTAT"`, `u32` version, `u32` tag length, tag (UTF-8), `u64` position, `u32` layer count,
//! then per layer one kind byte followed by its tensors (0 for [`StateLayer::Empty`], 2 for the
//! key/value and recurrent kinds, and for [`StateLayer::Latent`] kind 3 then a `u8` slot count), each as `u8` dtype (1 = f32, 2 = bf16), `u8` rank, `u64` per dim, then the elements.
//! A trailing `u64` FNV-1a of everything before it detects damage; it is not a defence against a
//! deliberately forged file.
//!
//! **The model tag** is the caller's name for the weights (a file hash, a repo revision). Fuel
//! cannot derive it, and two checkpoints of one architecture have identical shapes, so a restore
//! compares it exactly.

use std::sync::Arc;

use fuel_dispatch::pipelined::StorageCache;
use fuel_ir::{DType, Error, Result, Shape};

use crate::Device;
use crate::inference_context::{KvCache, KvSlot, LatentKvCache, kv_cache_const_from_bytes};
use crate::kv_block_pool_device::{BlockKind, DeviceKvPool};
use fuel_kv_pool::SessionHandle;

const MAGIC: &[u8; 8] = b"FUELSTAT";
const VERSION: u32 = 1;

/// One tensor of decode state: row-major little-endian elements.
#[derive(Debug, Clone, PartialEq)]
pub struct StateTensor {
    /// `F32` or `BF16`.
    pub dtype: DType,
    pub dims: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// What one layer carries.
#[derive(Debug, Clone, PartialEq)]
pub enum StateLayer {
    /// Nothing seen yet.
    Empty,
    /// Attention keys and values, `[n_kv_heads, position, head_dim]` each.
    KeyValue { k: StateTensor, v: StateTensor },
    /// A fixed-size recurrent state and its convolution window.
    Recurrent {
        state: StateTensor,
        window: StateTensor,
    },
    /// A latent-attention layer (MLA): one tensor per slot, `[position, ...slot_trailing]`
    /// (capacity axis first, as in [`LatentKvCache`]). Slots may differ in shape.
    Latent { slots: Vec<StateTensor> },
}

/// A session's decode state.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeState {
    /// The caller's name for the model's weights.
    pub model_tag: String,
    /// Tokens consumed (the position of the next token).
    pub position: usize,
    /// One entry per model layer, in order.
    pub layers: Vec<StateLayer>,
}

fn bad(text: impl std::fmt::Display) -> Error {
    Error::Msg(format!("decode state: {text}")).bt()
}

fn elem_bytes(dtype: DType) -> Result<(u8, usize)> {
    match dtype {
        DType::F32 => Ok((1, 4)),
        DType::BF16 => Ok((2, 2)),
        other => Err(bad(format!("dtype {other:?} is not supported (F32/BF16)"))),
    }
}

fn byte_len(dtype: DType, dims: &[usize]) -> Result<usize> {
    let (_, width) = elem_bytes(dtype)?;
    dims.iter()
        .try_fold(width, |n, &d| n.checked_mul(d))
        .ok_or_else(|| bad(format!("shape {dims:?} overflows")))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

impl StateTensor {
    fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        let (code, _) = elem_bytes(self.dtype)?;
        let want = byte_len(self.dtype, &self.dims)?;
        if want != self.bytes.len() {
            return Err(bad(format!(
                "tensor {:?} {:?} holds {} bytes, expected {want}",
                self.dtype,
                self.dims,
                self.bytes.len()
            )));
        }
        let rank = u8::try_from(self.dims.len()).map_err(|_| bad("tensor rank above 255"))?;
        out.extend([code, rank]);
        for &d in &self.dims {
            out.extend((d as u64).to_le_bytes());
        }
        out.extend(&self.bytes);
        Ok(())
    }

    fn read(r: &mut Reader<'_>) -> Result<Self> {
        let dtype = match r.u8()? {
            1 => DType::F32,
            2 => DType::BF16,
            other => return Err(bad(format!("unknown dtype code {other}"))),
        };
        let rank = r.u8()?;
        let dims = (0..rank).map(|_| r.size()).collect::<Result<Vec<_>>>()?;
        let bytes = r.take(byte_len(dtype, &dims)?)?.to_vec();
        Ok(Self { dtype, dims, bytes })
    }
}

/// Bounds-checked reads over the input.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n).ok_or_else(|| bad("truncated"))?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| bad("truncated"))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn size(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.array()?))
            .map_err(|_| bad("a size does not fit this platform"))
    }
}

impl StateLayer {
    fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        if let Self::Latent { slots } = self {
            let n = u8::try_from(slots.len()).map_err(|_| bad("more than 255 latent slots"))?;
            out.extend([3, n]);
            for t in slots {
                t.write(out)?;
            }
            return Ok(());
        }
        let (kind, pair) = match self {
            Self::Latent { .. } => (0, None),
            Self::Empty => (0, None),
            Self::KeyValue { k, v } => (1, Some((k, v))),
            Self::Recurrent { state, window } => (2, Some((state, window))),
        };
        out.push(kind);
        if let Some((a, b)) = pair {
            a.write(out)?;
            b.write(out)?;
        }
        Ok(())
    }

    fn read(r: &mut Reader<'_>) -> Result<Self> {
        Ok(match r.u8()? {
            0 => Self::Empty,
            1 => Self::KeyValue {
                k: StateTensor::read(r)?,
                v: StateTensor::read(r)?,
            },
            2 => Self::Recurrent {
                state: StateTensor::read(r)?,
                window: StateTensor::read(r)?,
            },
            3 => {
                let n = r.u8()?;
                Self::Latent {
                    slots: (0..n)
                        .map(|_| StateTensor::read(r))
                        .collect::<Result<Vec<_>>>()?,
                }
            }
            other => return Err(bad(format!("unknown layer kind {other}"))),
        })
    }
}

impl DecodeState {
    /// Encode in the current format version.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = MAGIC.to_vec();
        out.extend(VERSION.to_le_bytes());
        let tag_len = u32::try_from(self.model_tag.len()).map_err(|_| bad("model tag too long"))?;
        out.extend(tag_len.to_le_bytes());
        out.extend(self.model_tag.as_bytes());
        out.extend((self.position as u64).to_le_bytes());
        let n = u32::try_from(self.layers.len()).map_err(|_| bad("too many layers"))?;
        out.extend(n.to_le_bytes());
        for layer in &self.layers {
            layer.write(&mut out)?;
        }
        let sum = fnv1a(&out);
        out.extend(sum.to_le_bytes());
        Ok(out)
    }

    /// Decode, refusing bytes that are not a decode state, are of another format version, or are
    /// truncated, extended or altered.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut head = Reader(bytes);
        if head.take(MAGIC.len())? != MAGIC {
            return Err(bad("not a Fuel decode state"));
        }
        let version = head.u32()?;
        if version != VERSION {
            return Err(bad(format!(
                "format version {version}, this build reads {VERSION}"
            )));
        }
        let (body, sum) = bytes
            .split_last_chunk::<8>()
            .ok_or_else(|| bad("truncated"))?;
        if fnv1a(body) != u64::from_le_bytes(*sum) {
            return Err(bad("checksum mismatch (truncated or altered)"));
        }
        let mut r = Reader(
            body.get(MAGIC.len() + 4..)
                .ok_or_else(|| bad("truncated"))?,
        );
        let tag_len = r.u32()? as usize;
        let model_tag = String::from_utf8(r.take(tag_len)?.to_vec())
            .map_err(|_| bad("model tag is not UTF-8"))?;
        let position = r.size()?;
        let n_layers = r.u32()?;
        let layers = (0..n_layers)
            .map(|_| StateLayer::read(&mut r))
            .collect::<Result<Vec<_>>>()?;
        if !r.0.is_empty() {
            return Err(bad("trailing bytes after the last layer"));
        }
        Ok(Self {
            model_tag,
            position,
            layers,
        })
    }

    /// Refuse a state saved for other weights or another layer count.
    pub fn expect_model(&self, model_tag: &str, n_layers: usize) -> Result<()> {
        if self.model_tag != model_tag {
            return Err(bad(format!(
                "saved for model {:?}, restoring into {model_tag:?}",
                self.model_tag
            )));
        }
        if self.layers.len() != n_layers {
            return Err(bad(format!(
                "saved with {} layers, the target has {n_layers}",
                self.layers.len()
            )));
        }
        Ok(())
    }
}

/// Copy positions `[0, len)` out of a `[heads, capacity, dim]` buffer.
fn leading_positions(full: &[u8], heads: usize, len_bytes: usize, head_bytes: usize) -> Vec<u8> {
    full.chunks_exact(head_bytes)
        .take(heads)
        .flat_map(|head| head[..len_bytes].iter().copied())
        .collect()
}

impl KvCache {
    fn fixed_geometry(&self) -> Result<(DType, usize)> {
        match (self.dtype, self.max_seq_len) {
            (Some(d), Some(m)) => Ok((d, m)),
            _ => Err(bad(
                "this KvCache has no fixed dtype and capacity (not built via with_capacity)",
            )),
        }
    }

    fn read_slot(&self, layer: usize, slot: KvSlot, device: &Device) -> Result<StateTensor> {
        let (dtype, max_seq_len) = self.fixed_geometry()?;
        let buf: Arc<_> = self
            .slot_storage(layer, slot)
            .ok_or_else(|| bad(format!("layer {layer} is unpopulated")))?;
        let full_shape = Shape::from_dims(&[1, self.n_kv_heads, max_seq_len, self.head_dim]);
        let anchor = crate::lazy::Tensor::from_f32(vec![0.0f32], Shape::from_dims(&[1]), device)?;
        let dest = anchor.const_placeholder_like(full_shape, dtype);
        let mut storage = StorageCache::new();
        storage.insert(dest.node_id(), buf);
        let full = crate::pipelined_bridge::realize_one_bytes_with_initial(
            dest.graph_handle(),
            dest.node_id(),
            device,
            storage,
        )?;
        let dims = vec![self.n_kv_heads, self.cached_len, self.head_dim];
        let head_bytes = byte_len(dtype, &[max_seq_len, self.head_dim])?;
        let live_bytes = byte_len(dtype, &[self.cached_len, self.head_dim])?;
        if full.len() != head_bytes * self.n_kv_heads {
            return Err(bad(format!(
                "layer {layer} read back {} bytes, expected {}",
                full.len(),
                head_bytes * self.n_kv_heads
            )));
        }
        Ok(StateTensor {
            dtype,
            dims,
            bytes: leading_positions(&full, self.n_kv_heads, live_bytes, head_bytes),
        })
    }

    /// The first `cached_len` positions of every layer, named with `model_tag`. `device` is the
    /// one the cache was allocated on.
    pub fn export_state(&self, model_tag: &str, device: &Device) -> Result<DecodeState> {
        self.fixed_geometry()?;
        let layers = (0..self.n_layers())
            .map(|i| {
                if self.cached_len == 0 {
                    return Ok(StateLayer::Empty);
                }
                Ok(StateLayer::KeyValue {
                    k: self.read_slot(i, KvSlot::K, device)?,
                    v: self.read_slot(i, KvSlot::V, device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DecodeState {
            model_tag: model_tag.to_string(),
            position: self.cached_len,
            layers,
        })
    }

    /// Check that `state` fits this cache, without writing anything.
    fn check_state(&self, state: &DecodeState, model_tag: &str) -> Result<()> {
        let (dtype, max_seq_len) = self.fixed_geometry()?;
        state.expect_model(model_tag, self.n_layers())?;
        if state.position > max_seq_len {
            return Err(bad(format!(
                "{} cached positions do not fit a capacity of {max_seq_len}",
                state.position
            )));
        }
        let dims = [self.n_kv_heads, state.position, self.head_dim];
        let want_bytes = byte_len(dtype, &dims)?;
        let fits =
            |t: &StateTensor| t.dtype == dtype && t.dims == dims && t.bytes.len() == want_bytes;
        for (i, layer) in state.layers.iter().enumerate() {
            if self.layer(i).is_none() {
                return Err(bad(format!("layer {i} of the target cache is unpopulated")));
            }
            let ok = match layer {
                StateLayer::Empty => state.position == 0,
                StateLayer::KeyValue { k, v } => state.position > 0 && fits(k) && fits(v),
                StateLayer::Recurrent { .. } | StateLayer::Latent { .. } => false,
            };
            if !ok {
                return Err(bad(format!(
                    "layer {i} does not match the target cache ({dtype:?} {dims:?} keys and values)"
                )));
            }
        }
        Ok(())
    }

    /// Load `state` into this cache (built with [`KvCache::with_capacity`] on `device`) and set
    /// `cached_len` to the saved position. The next forward step continues from there.
    ///
    /// Refuses a different model tag, layer count, KV-head count, head size or dtype, and a state
    /// longer than the capacity; a refused restore leaves the cache as it was. If a device write
    /// itself fails, the cache is left empty (`cached_len == 0`).
    pub fn restore_state(
        &mut self,
        state: &DecodeState,
        model_tag: &str,
        device: &Device,
    ) -> Result<()> {
        self.check_state(state, model_tag)?;
        self.cached_len = 0;
        for (i, layer) in state.layers.iter().enumerate() {
            if let StateLayer::KeyValue { k, v } = layer {
                self.write_bytes(i, KvSlot::K, 0, state.position, &k.bytes, device)?;
                self.write_bytes(i, KvSlot::V, 0, state.position, &v.bytes, device)?;
            }
        }
        self.cached_len = state.position;
        Ok(())
    }
}

impl LatentKvCache {
    fn read_slot(&self, layer: usize, slot: usize, device: &Device) -> Result<StateTensor> {
        let buf = self
            .slot_storage(layer, slot)
            .ok_or_else(|| bad(format!("layer {layer} slot {slot} is unpopulated")))?;
        let trailing = &self.slot_trailing[slot];
        let mut full_dims = vec![self.max_seq_len];
        full_dims.extend_from_slice(trailing);
        let anchor = crate::lazy::Tensor::from_f32(vec![0.0f32], Shape::from_dims(&[1]), device)?;
        let dest = anchor.const_placeholder_like(Shape::from_dims(&full_dims), self.dtype);
        let mut storage = StorageCache::new();
        storage.insert(dest.node_id(), buf);
        let full = crate::pipelined_bridge::realize_one_bytes_with_initial(
            dest.graph_handle(),
            dest.node_id(),
            device,
            storage,
        )?;
        let mut dims = vec![self.cached_len];
        dims.extend_from_slice(trailing);
        let live = byte_len(self.dtype, &dims)?;
        let want = byte_len(self.dtype, &full_dims)?;
        if full.len() != want {
            return Err(bad(format!(
                "layer {layer} slot {slot} read back {} bytes, expected {want}",
                full.len()
            )));
        }
        Ok(StateTensor {
            dtype: self.dtype,
            dims,
            bytes: full[..live].to_vec(),
        })
    }

    fn write_slot(
        &self,
        layer: usize,
        slot: usize,
        n: usize,
        bytes: &[u8],
        device: &Device,
    ) -> Result<()> {
        let buf = self
            .slot_storage(layer, slot)
            .ok_or_else(|| bad(format!("layer {layer} slot {slot} is unpopulated")))?;
        let trailing = &self.slot_trailing[slot];
        let mut full_dims = vec![self.max_seq_len];
        full_dims.extend_from_slice(trailing);
        let mut src_dims = vec![n];
        src_dims.extend_from_slice(trailing);
        let src =
            kv_cache_const_from_bytes(self.dtype, bytes, Shape::from_dims(&src_dims), device)?;
        let dest = src.const_placeholder_like(Shape::from_dims(&full_dims), self.dtype);
        let mut ranges = vec![(0, n)];
        ranges.extend(trailing.iter().map(|&t| (0, t)));
        let post = dest.write_slice(&src, ranges)?;
        let mut storage = StorageCache::new();
        storage.insert(dest.node_id(), buf);
        crate::pipelined_bridge::realize_one_bytes_with_initial(
            post.graph_handle(),
            post.node_id(),
            device,
            storage,
        )?;
        Ok(())
    }

    /// The first `cached_len` positions of every slot of every layer, named with `model_tag`.
    pub fn export_state(&self, model_tag: &str, device: &Device) -> Result<DecodeState> {
        elem_bytes(self.dtype)?;
        let layers = (0..self.n_layers())
            .map(|i| {
                if self.cached_len == 0 {
                    return Ok(StateLayer::Empty);
                }
                Ok(StateLayer::Latent {
                    slots: (0..self.n_slots())
                        .map(|s| self.read_slot(i, s, device))
                        .collect::<Result<Vec<_>>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DecodeState {
            model_tag: model_tag.to_string(),
            position: self.cached_len,
            layers,
        })
    }

    fn check_state(&self, state: &DecodeState, model_tag: &str) -> Result<()> {
        elem_bytes(self.dtype)?;
        state.expect_model(model_tag, self.n_layers())?;
        if state.position > self.max_seq_len {
            return Err(bad(format!(
                "{} cached positions do not fit a capacity of {}",
                state.position, self.max_seq_len
            )));
        }
        for (i, layer) in state.layers.iter().enumerate() {
            if self.layers[i].is_none() {
                return Err(bad(format!("layer {i} of the target cache is unpopulated")));
            }
            let ok = match layer {
                StateLayer::Empty => state.position == 0,
                StateLayer::Latent { slots } => {
                    state.position > 0
                        && slots.len() == self.n_slots()
                        && slots.iter().zip(&self.slot_trailing).all(|(t, trailing)| {
                            let mut dims = vec![state.position];
                            dims.extend_from_slice(trailing);
                            t.dtype == self.dtype
                                && t.dims == dims
                                && byte_len(self.dtype, &dims).is_ok_and(|n| n == t.bytes.len())
                        })
                }
                _ => false,
            };
            if !ok {
                return Err(bad(format!(
                    "layer {i} does not match the target latent cache ({:?}, slots {:?})",
                    self.dtype, self.slot_trailing
                )));
            }
        }
        Ok(())
    }

    /// Load `state` into this cache (built with [`LatentKvCache::with_capacity`] on `device`)
    /// and set `cached_len`. Refuses another model tag, layer count, slot layout or dtype and a
    /// state longer than the capacity; a refused restore leaves the cache as it was. If a device
    /// write fails the cache is left empty.
    pub fn restore_state(
        &mut self,
        state: &DecodeState,
        model_tag: &str,
        device: &Device,
    ) -> Result<()> {
        self.check_state(state, model_tag)?;
        self.cached_len = 0;
        for (i, layer) in state.layers.iter().enumerate() {
            if let StateLayer::Latent { slots } = layer {
                for (s, t) in slots.iter().enumerate() {
                    self.write_slot(i, s, state.position, &t.bytes, device)?;
                }
            }
        }
        self.cached_len = state.position;
        Ok(())
    }
}

impl DeviceKvPool {
    /// A resident session's keys and values as a [`DecodeState`], in the same head-major
    /// `[n_kv_heads, position, head_dim]` form as [`KvCache::export_state`] (the pool stores a
    /// block position-major, so this transposes). The result restores into a [`KvCache`] as well
    /// as into a pool.
    pub fn export_session_state(
        &self,
        session: SessionHandle,
        model_tag: &str,
    ) -> Result<DecodeState> {
        let g = self.geometry();
        let dtype = self.dtype();
        let (_, width) = elem_bytes(dtype)?;
        let position = self
            .core()
            .filled_tokens(session)
            .ok_or_else(|| bad("unknown session"))?;
        let table = self
            .core()
            .session_block_table(session)
            .map_err(|e| bad(format!("session is not resident: {e:?}")))?;
        let row = g.head_dim * width;
        let dims = vec![g.n_kv_heads, position, g.head_dim];
        let read = |layer: usize, kind: BlockKind| -> Result<StateTensor> {
            let mut bytes = vec![0u8; byte_len(dtype, &dims)?];
            for (b, &phys) in table.iter().enumerate() {
                let block = self.read_block_bytes(layer, kind, phys)?;
                let first = b * g.block_size;
                for p in first..position.min(first + g.block_size) {
                    for h in 0..g.n_kv_heads {
                        let src = ((p - first) * g.n_kv_heads + h) * row;
                        let dst = (h * position + p) * row;
                        bytes[dst..dst + row].copy_from_slice(&block[src..src + row]);
                    }
                }
            }
            Ok(StateTensor {
                dtype,
                dims: dims.clone(),
                bytes,
            })
        };
        let layers = (0..g.n_layers)
            .map(|l| {
                if position == 0 {
                    return Ok(StateLayer::Empty);
                }
                Ok(StateLayer::KeyValue {
                    k: read(l, BlockKind::K)?,
                    v: read(l, BlockKind::V)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DecodeState {
            model_tag: model_tag.to_string(),
            position,
            layers,
        })
    }

    /// Open a new session holding `state`, ready for the next token. Refuses a different model
    /// tag, layer count, KV-head count, head size or dtype, and a pool without enough free
    /// blocks; a refused or failed restore leaves no session behind.
    pub fn restore_session_state(
        &mut self,
        state: &DecodeState,
        model_tag: &str,
    ) -> Result<SessionHandle> {
        let g = self.geometry();
        let dtype = self.dtype();
        let (_, width) = elem_bytes(dtype)?;
        state.expect_model(model_tag, g.n_layers)?;
        let dims = [g.n_kv_heads, state.position, g.head_dim];
        let want = byte_len(dtype, &dims)?;
        let fits = |t: &StateTensor| t.dtype == dtype && t.dims == dims && t.bytes.len() == want;
        for (i, layer) in state.layers.iter().enumerate() {
            let ok = match layer {
                StateLayer::Empty => state.position == 0,
                StateLayer::KeyValue { k, v } => state.position > 0 && fits(k) && fits(v),
                StateLayer::Recurrent { .. } | StateLayer::Latent { .. } => false,
            };
            if !ok {
                return Err(bad(format!(
                    "layer {i} does not match the pool ({dtype:?} {dims:?} keys and values)"
                )));
            }
        }
        let need = self.core().blocks_required(0, state.position);
        if need > self.core().free_blocks() {
            return Err(bad(format!(
                "{need} blocks needed, {} free",
                self.core().free_blocks()
            )));
        }
        let session = self.core_mut().open();
        match self.fill_session(session, state, width) {
            Ok(()) => Ok(session),
            Err(e) => {
                self.core_mut().discard(session);
                Err(e)
            }
        }
    }

    fn fill_session(
        &mut self,
        session: SessionHandle,
        state: &DecodeState,
        width: usize,
    ) -> Result<()> {
        let g = self.geometry();
        if state.position == 0 {
            return Ok(());
        }
        self.core_mut()
            .append(session, state.position)
            .map_err(|e| bad(format!("{e:?}")))?;
        let table = self
            .core()
            .session_block_table(session)
            .map_err(|e| bad(format!("{e:?}")))?;
        let row = g.head_dim * width;
        for (layer, saved) in state.layers.iter().enumerate() {
            let StateLayer::KeyValue { k, v } = saved else {
                continue;
            };
            for (kind, tensor) in [(BlockKind::K, k), (BlockKind::V, v)] {
                for (b, &phys) in table.iter().enumerate() {
                    let first = b * g.block_size;
                    // A partial last block keeps zeros past the filled tokens.
                    let mut block = vec![0u8; g.block_size * g.n_kv_heads * row];
                    for p in first..state.position.min(first + g.block_size) {
                        for h in 0..g.n_kv_heads {
                            let dst = ((p - first) * g.n_kv_heads + h) * row;
                            let src = (h * state.position + p) * row;
                            block[dst..dst + row].copy_from_slice(&tensor.bytes[src..src + row]);
                        }
                    }
                    self.write_block_bytes(layer, kind, phys, &block)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(dtype: DType, dims: &[usize], seed: u8) -> StateTensor {
        let n = byte_len(dtype, dims).unwrap();
        StateTensor {
            dtype,
            dims: dims.to_vec(),
            bytes: (0..n).map(|i| seed.wrapping_add(i as u8)).collect(),
        }
    }

    fn sample() -> DecodeState {
        DecodeState {
            model_tag: "weights-a".into(),
            position: 3,
            layers: vec![
                StateLayer::KeyValue {
                    k: tensor(DType::BF16, &[2, 3, 4], 1),
                    v: tensor(DType::BF16, &[2, 3, 4], 90),
                },
                StateLayer::Recurrent {
                    state: tensor(DType::F32, &[2, 2, 2], 7),
                    window: tensor(DType::F32, &[1, 6, 3], 11),
                },
                StateLayer::Empty,
            ],
        }
    }

    #[test]
    fn bytes_round_trip() {
        let s = sample();
        assert_eq!(DecodeState::from_bytes(&s.to_bytes().unwrap()).unwrap(), s);
    }

    fn refusal(bytes: &[u8]) -> String {
        DecodeState::from_bytes(bytes).unwrap_err().to_string()
    }

    #[test]
    fn damaged_input_is_refused() {
        let good = sample().to_bytes().unwrap();
        for cut in 0..good.len() {
            assert!(
                DecodeState::from_bytes(&good[..cut]).is_err(),
                "prefix of {cut} bytes was accepted"
            );
        }
        let mut flipped = good.clone();
        flipped[good.len() / 2] ^= 1;
        assert!(refusal(&flipped).contains("checksum"));
        let mut longer = good.clone();
        longer.push(0);
        assert!(refusal(&longer).contains("checksum"));
        assert!(refusal(b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00").contains("not a Fuel"));
        let mut newer = good;
        newer[8] = 2;
        assert!(refusal(&newer).contains("version 2"));
    }

    fn filled_cache(len: usize, device: &Device) -> KvCache {
        let mut cache = KvCache::with_capacity(2, 2, 3, 6, DType::F32, device).unwrap();
        for layer in 0..2 {
            for (slot, base) in [(KvSlot::K, 100.0), (KvSlot::V, 200.0)] {
                let values: Vec<f32> = (0..2 * len * 3)
                    .map(|i| base + (layer * 1000 + i) as f32)
                    .collect();
                cache
                    .write_bytes(layer, slot, 0, len, bytemuck::cast_slice(&values), device)
                    .unwrap();
            }
        }
        cache.cached_len = len;
        cache
    }

    /// A state restored into a cache of ANOTHER capacity exports identically: the head-major
    /// slicing does not depend on the capacity.
    #[test]
    fn a_kv_cache_state_survives_a_different_capacity() {
        let device = Device::cpu();
        let saved = filled_cache(4, &device).export_state("m", &device).unwrap();
        let mut other = KvCache::with_capacity(2, 2, 3, 9, DType::F32, &device).unwrap();
        other.restore_state(&saved, "m", &device).unwrap();
        assert_eq!(other.cached_len, 4);
        assert_eq!(other.export_state("m", &device).unwrap(), saved);
    }

    #[test]
    fn a_mismatched_target_is_refused_and_left_alone() {
        let device = Device::cpu();
        let saved = filled_cache(4, &device).export_state("m", &device).unwrap();
        let cases = [
            ((2, 2, 3, 6, DType::F32), "other", "saved for model"),
            ((3, 2, 3, 6, DType::F32), "m", "layers"),
            ((2, 1, 3, 6, DType::F32), "m", "does not match"),
            ((2, 2, 4, 6, DType::F32), "m", "does not match"),
            ((2, 2, 3, 6, DType::BF16), "m", "does not match"),
            ((2, 2, 3, 3, DType::F32), "m", "do not fit"),
        ];
        for ((layers, heads, dim, cap, dtype), tag, why) in cases {
            let mut target =
                KvCache::with_capacity(layers, heads, dim, cap, dtype, &device).unwrap();
            let err = target
                .restore_state(&saved, tag, &device)
                .unwrap_err()
                .to_string();
            assert!(err.contains(why), "expected {why:?}, got: {err}");
            assert_eq!(target.cached_len, 0);
        }
    }

    fn filled_latent(len: usize, cap: usize, device: &Device) -> LatentKvCache {
        let mut c =
            LatentKvCache::with_capacity(2, cap, vec![vec![4], vec![2]], DType::F32, device)
                .unwrap();
        for layer in 0..2 {
            for (slot, width) in [4usize, 2].into_iter().enumerate() {
                let vals: Vec<f32> = (0..len * width)
                    .map(|i| 10.0 * (slot + 1) as f32 + (layer * 1000 + i) as f32)
                    .collect();
                c.write_slot(layer, slot, len, bytemuck::cast_slice(&vals), device)
                    .unwrap();
            }
        }
        c.cached_len = len;
        c
    }

    /// Latent slots of different widths round-trip through bytes and into a cache of another
    /// capacity; a wrong slot layout, tag or capacity is refused and leaves the target empty.
    #[test]
    fn a_latent_cache_state_round_trips_and_refuses_a_mismatch() {
        let device = Device::cpu();
        let saved = filled_latent(3, 6, &device)
            .export_state("m", &device)
            .unwrap();
        assert!(
            matches!(&saved.layers[0], StateLayer::Latent { slots } if slots.len() == 2
            && slots[0].dims == [3, 4] && slots[1].dims == [3, 2])
        );
        let saved = DecodeState::from_bytes(&saved.to_bytes().unwrap()).unwrap();
        let mut other =
            LatentKvCache::with_capacity(2, 9, vec![vec![4], vec![2]], DType::F32, &device)
                .unwrap();
        other.restore_state(&saved, "m", &device).unwrap();
        assert_eq!(other.cached_len, 3);
        assert_eq!(other.export_state("m", &device).unwrap(), saved);
        let cases = [
            (2, 6, vec![vec![4], vec![3]], "m", "does not match"),
            (2, 6, vec![vec![4]], "m", "does not match"),
            (2, 6, vec![vec![4], vec![2]], "x", "saved for model"),
            (2, 2, vec![vec![4], vec![2]], "m", "do not fit"),
            (1, 6, vec![vec![4], vec![2]], "m", "layers"),
        ];
        for (layers, cap, slots, tag, why) in cases {
            let mut t =
                LatentKvCache::with_capacity(layers, cap, slots, DType::F32, &device).unwrap();
            let err = t
                .restore_state(&saved, tag, &device)
                .unwrap_err()
                .to_string();
            assert!(err.contains(why), "expected {why:?}, got {err}");
            assert_eq!(t.cached_len, 0);
        }
        // A KV cache refuses a latent state, and vice versa.
        let mut kv = KvCache::with_capacity(2, 2, 3, 6, DType::F32, &device).unwrap();
        assert!(kv.restore_state(&saved, "m", &device).is_err());
        let kvs = filled_cache(2, &device).export_state("m", &device).unwrap();
        assert!(other.restore_state(&kvs, "m", &device).is_err());
    }

    /// Exact BF16 bytes, distinct per layer and slot.
    fn bf16_bytes(n: usize, base: usize) -> Vec<u8> {
        let values: Vec<half::bf16> = (0..n)
            .map(|i| half::bf16::from_f32((base + i) as f32))
            .collect();
        bytemuck::cast_slice(&values).to_vec()
    }

    /// BF16 caches export the bytes that were written, and restore them into another capacity.
    #[test]
    fn bf16_cache_states_survive_a_different_capacity() {
        let device = Device::cpu();

        let mut kv = KvCache::with_capacity(1, 2, 3, 6, DType::BF16, &device).unwrap();
        let (k, v) = (bf16_bytes(2 * 4 * 3, 1), bf16_bytes(2 * 4 * 3, 101));
        kv.write_bytes(0, KvSlot::K, 0, 4, &k, &device).unwrap();
        kv.write_bytes(0, KvSlot::V, 0, 4, &v, &device).unwrap();
        kv.cached_len = 4;
        let saved = kv.export_state("m", &device).unwrap();
        assert!(
            matches!(&saved.layers[0], StateLayer::KeyValue { k: sk, v: sv }
            if sk.dtype == DType::BF16 && sk.bytes == k && sv.bytes == v)
        );
        let mut other = KvCache::with_capacity(1, 2, 3, 9, DType::BF16, &device).unwrap();
        other.restore_state(&saved, "m", &device).unwrap();
        assert_eq!(other.export_state("m", &device).unwrap(), saved);

        let slots = vec![vec![4], vec![2]];
        let mut latent =
            LatentKvCache::with_capacity(1, 6, slots.clone(), DType::BF16, &device).unwrap();
        let written = [bf16_bytes(3 * 4, 1), bf16_bytes(3 * 2, 101)];
        for (slot, bytes) in written.iter().enumerate() {
            latent.write_slot(0, slot, 3, bytes, &device).unwrap();
        }
        latent.cached_len = 3;
        let saved = latent.export_state("m", &device).unwrap();
        assert!(matches!(&saved.layers[0], StateLayer::Latent { slots }
            if slots.iter().zip(&written).all(|(t, w)| t.dtype == DType::BF16 && &t.bytes == w)));
        let mut other = LatentKvCache::with_capacity(1, 9, slots, DType::BF16, &device).unwrap();
        other.restore_state(&saved, "m", &device).unwrap();
        assert_eq!(other.export_state("m", &device).unwrap(), saved);
    }

    fn pool(num_blocks: usize, device: &Device) -> DeviceKvPool {
        let geom = fuel_kv_pool::KvGeometry {
            n_layers: 2,
            num_blocks,
            block_size: 4,
            n_kv_heads: 2,
            head_dim: 3,
            elem_size: 4,
        };
        DeviceKvPool::new(geom, DType::F32, device).unwrap()
    }

    /// A session of 6 tokens (one full block, one partial) holding distinctive values.
    fn filled_session(pool: &mut DeviceKvPool, len: usize) -> SessionHandle {
        let s = pool.core_mut().open();
        pool.core_mut().append(s, len).unwrap();
        let table = pool.core().session_block_table(s).unwrap();
        for (b, &phys) in table.iter().enumerate() {
            for layer in 0..2 {
                for (kind, base) in [(BlockKind::K, 100.0), (BlockKind::V, 5000.0)] {
                    let vals: Vec<f32> = (0..4 * 2 * 3)
                        .map(|i| base + (layer * 1000 + b * 100 + i) as f32)
                        .collect();
                    pool.write_block_bytes(layer, kind, phys, bytemuck::cast_slice(&vals))
                        .unwrap();
                }
            }
        }
        s
    }

    /// Pool state is head-major, so it round-trips through a pool with other block numbers and
    /// through a contiguous cache, and a failed restore leaves no session.
    #[test]
    fn a_paged_session_state_moves_between_pools_and_caches() {
        let device = Device::cpu();
        let mut a = pool(8, &device);
        let sa = filled_session(&mut a, 6);
        let saved = a.export_session_state(sa, "m").unwrap();
        assert_eq!(saved.position, 6);

        // Another pool whose first blocks are taken, so the physical ids differ.
        let mut b = pool(12, &device);
        let _other = filled_session(&mut b, 8);
        let sb = b.restore_session_state(&saved, "m").unwrap();
        assert_eq!(b.export_session_state(sb, "m").unwrap(), saved);

        // The same state restores into a KvCache and exports unchanged.
        let mut cache = KvCache::with_capacity(2, 2, 3, 9, DType::F32, &device).unwrap();
        cache.restore_state(&saved, "m", &device).unwrap();
        assert_eq!(cache.export_state("m", &device).unwrap(), saved);
        // And back into a pool.
        let mut c = pool(8, &device);
        let sc = c
            .restore_session_state(&cache.export_state("m", &device).unwrap(), "m")
            .unwrap();
        assert_eq!(c.export_session_state(sc, "m").unwrap(), saved);

        // Refusals: tag, geometry, and a pool too small (it must be left untouched).
        let mut small = pool(1, &device);
        let free = small.core().free_blocks();
        for (pool, tag, why) in [
            (&mut pool(8, &device), "x", "saved for model"),
            (&mut small, "m", "blocks needed"),
        ] {
            let err = pool
                .restore_session_state(&saved, tag)
                .unwrap_err()
                .to_string();
            assert!(err.contains(why), "expected {why:?}, got {err}");
        }
        assert_eq!(small.core().free_blocks(), free);
        let mut wrong = saved.clone();
        wrong.layers.pop();
        assert!(pool(8, &device).restore_session_state(&wrong, "m").is_err());
    }
}
