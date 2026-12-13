// SPDX-License-Identifier: MIT OR Apache-2.0
//! IndexedMatMul: a matmul that picks its weight per row from a stack,
//! `out[r] = a[r] @ w[ids[r]]` (ROADMAP row 180; design:
//! `docs/design-notes/2026-12-10-row180-sparse-expert-dispatch.md`).
//!
//! Inputs: `a [R, K]`, `ids [R]` (`U32`), `w [E, K, N]`. Output `[R, N]`.
//!
//! The stack may instead be quantized block bytes ([`QuantizedStack`]): `w` is
//! then a flat `U32` tensor holding `E` weights of `[N, K]` blocks one after
//! another.
//!
//! A BF16 stack is the same flat `U32` form, each weight `[N, K]`
//! (`FusedOpParams::IndexedBf16MatMul`, ROADMAP row 181).
//!
//! Recipe (dense stack): `Reshape(MatMul(Reshape(a, [R, 1, K]), IndexSelect(w, 0, ids)), [R, N])`.
//! A quantized stack has no recipe yet, as the K-quant formats of `QMatMul` have
//! none, and neither has a BF16 stack (no `U32`-to-`BF16` view op): `decompose` returns the node unchanged.

use crate::registry::{
    BackwardKind, FusedOpEntry, FusedOpFamily, FusedOpParams, FusedOps, PatternMatch,
    SubgraphPattern,
};
use crate::{Graph, Node, NodeId, Op, QuantType};
use fuel_ir::{DType, Shape};

/// A quantized stack of weights: `stack` weights of logical shape `[n, k]`, each
/// `n * k / block_elements` blocks, contiguous in id order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantizedStack {
    pub quant_type: QuantType,
    pub stack: usize,
    pub k: usize,
    pub n: usize,
}

impl QuantizedStack {
    /// The formats with an indexed kernel.
    pub const FORMATS: [QuantType; 2] = [QuantType::Q4_K_M, QuantType::Q6K];

    /// Length of the `U32` weight tensor (the byte count rounded up), or `None`
    /// when `k` is not a whole number of blocks or the size overflows.
    pub fn u32_len(&self) -> Option<usize> {
        let block = self.quant_type.elements_per_block();
        if !self.k.is_multiple_of(block) {
            return None;
        }
        (self.k / block)
            .checked_mul(self.n)?
            .checked_mul(self.quant_type.bytes_per_block())?
            .checked_mul(self.stack)
            .map(|bytes| bytes.div_ceil(4))
    }
}

/// Length of the `U32` tensor holding `stack` BF16 weights of `[n, k]` (the
/// byte count rounded up), or `None` when the size overflows.
pub fn bf16_u32_len(stack: usize, k: usize, n: usize) -> Option<usize> {
    stack
        .checked_mul(k)?
        .checked_mul(n)?
        .checked_mul(2)
        .map(|bytes| bytes.div_ceil(4))
}

/// Metadata-side registry entry for IndexedMatMul.
pub fn entry() -> FusedOpEntry {
    FusedOpEntry {
        destructive_input: None,
        id: FusedOps::INDEXED_MATMUL,
        name: "IndexedMatMul",
        family: FusedOpFamily::Forward,
        pattern: SubgraphPattern::Callable(canonical_pattern),
        decompose,
        backward: BackwardKind::NotDifferentiable,
        shape_rule,
        dtype_rule,
        output_views: None,
    }
}

fn shape_rule(input_shapes: &[Shape], params: &FusedOpParams) -> Shape {
    debug_assert_eq!(input_shapes.len(), 3, "IndexedMatMul takes (a, ids, w)");
    let a = input_shapes[0].dims();
    let n = match params {
        FusedOpParams::IndexedMatMul { quantized: Some(q) } => q.n,
        FusedOpParams::IndexedBf16MatMul { n, .. } => *n,
        _ => input_shapes[2].dims()[2],
    };
    Shape::from_dims(&[a[0], n])
}

fn dtype_rule(input_dtypes: &[DType], _params: &FusedOpParams) -> DType {
    debug_assert_eq!(input_dtypes.len(), 3, "IndexedMatMul takes 3 inputs");
    input_dtypes[0]
}

/// `(R, K, E, N)` when the three operand shapes fit the op.
pub fn operand_extents(
    a: &[usize],
    ids: &[usize],
    w: &[usize],
) -> Option<(usize, usize, usize, usize)> {
    match (a, ids, w) {
        (&[r, k], &[r_ids], &[e, k_w, n]) if r == r_ids && k == k_w => Some((r, k, e, n)),
        _ => None,
    }
}

/// Lower to the primitive recipe. A node that does not have the op's shapes is
/// returned unchanged (never a panic).
pub fn decompose(graph: &mut Graph, id: NodeId, params: &FusedOpParams) -> NodeId {
    if !matches!(params, FusedOpParams::IndexedMatMul { quantized: None }) {
        return id;
    }
    let node = graph.node(id);
    let &[a, ids, w] = node.inputs.as_slice() else {
        return id;
    };
    let dtype = node.dtype;
    let Some((r, k, _, n)) = operand_extents(
        graph.node(a).shape.dims(),
        graph.node(ids).shape.dims(),
        graph.node(w).shape.dims(),
    ) else {
        return id;
    };
    let mut push = |op: Op, inputs: Vec<NodeId>, dims: &[usize]| {
        graph.push(Node {
            op,
            inputs,
            shape: Shape::from_dims(dims),
            dtype,
        })
    };
    let rows = push(
        Op::Reshape(Shape::from_dims(&[r, 1, k])),
        vec![a],
        &[r, 1, k],
    );
    let picked = push(Op::IndexSelect { dim: 0 }, vec![w, ids], &[r, k, n]);
    let product = push(Op::MatMul, vec![rows, picked], &[r, 1, n]);
    push(
        Op::Reshape(Shape::from_dims(&[r, n])),
        vec![product],
        &[r, n],
    )
}

/// Match the recipe's own emission. The intermediate nodes must have no other
/// consumer.
pub fn canonical_pattern(graph: &Graph, out_id: NodeId) -> Option<PatternMatch> {
    let out = graph.node(out_id);
    let (Op::Reshape(_), &[mm_id]) = (&out.op, out.inputs.as_slice()) else {
        return None;
    };
    let mm = graph.node(mm_id);
    let (Op::MatMul, &[rows_id, picked_id]) = (&mm.op, mm.inputs.as_slice()) else {
        return None;
    };
    let rows = graph.node(rows_id);
    let (Op::Reshape(_), &[a]) = (&rows.op, rows.inputs.as_slice()) else {
        return None;
    };
    let picked = graph.node(picked_id);
    let (Op::IndexSelect { dim: 0 }, &[w, ids]) = (&picked.op, picked.inputs.as_slice()) else {
        return None;
    };
    let (r, k, _, n) = operand_extents(
        graph.node(a).shape.dims(),
        graph.node(ids).shape.dims(),
        graph.node(w).shape.dims(),
    )?;
    if rows.shape.dims() != [r, 1, k] || out.shape.dims() != [r, n] {
        return None;
    }
    let consumers = |id: NodeId| {
        (0..graph.len())
            .flat_map(|i| graph.node(NodeId(i)).inputs.iter())
            .filter(|&&input| input == id)
            .count()
    };
    if [mm_id, rows_id, picked_id]
        .iter()
        .any(|&inner| consumers(inner) != 1)
    {
        return None;
    }
    Some(PatternMatch {
        bindings: vec![(0, a), (1, ids), (2, w)],
        params: FusedOpParams::IndexedMatMul { quantized: None },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(
        graph: &mut Graph,
        op: Op,
        inputs: Vec<NodeId>,
        dims: &[usize],
        dtype: DType,
    ) -> NodeId {
        graph.push(Node {
            op,
            inputs,
            shape: Shape::from_dims(dims),
            dtype,
        })
    }

    fn fused(graph: &mut Graph) -> (NodeId, [NodeId; 3]) {
        let a = node(graph, Op::Const, vec![], &[5, 4], DType::F32);
        let ids = node(graph, Op::Const, vec![], &[5], DType::U32);
        let w = node(graph, Op::Const, vec![], &[3, 4, 2], DType::F32);
        let params = FusedOpParams::IndexedMatMul { quantized: None };
        let op = Op::Fused(FusedOps::INDEXED_MATMUL, params);
        let id = node(graph, op, vec![a, ids, w], &[5, 2], DType::F32);
        (id, [a, ids, w])
    }

    #[test]
    fn decompose_then_pattern_round_trips() {
        let mut g = Graph::new();
        let (id, [a, ids, w]) = fused(&mut g);
        let root = decompose(
            &mut g,
            id,
            &FusedOpParams::IndexedMatMul { quantized: None },
        );
        assert_ne!(root, id, "the recipe decompose fires");
        assert_eq!(g.node(root).shape.dims(), [5, 2]);
        let m = canonical_pattern(&g, root).expect("the recipe emission re-fuses");
        assert_eq!(m.bindings, vec![(0, a), (1, ids), (2, w)]);
        assert!(matches!(
            m.params,
            FusedOpParams::IndexedMatMul { quantized: None }
        ));
    }

    #[test]
    fn a_quantized_stack_has_no_recipe_and_is_left_in_place() {
        let mut g = Graph::new();
        let (id, _) = fused(&mut g);
        let quantized = Some(QuantizedStack {
            quant_type: QuantType::Q4_K_M,
            stack: 3,
            k: 256,
            n: 2,
        });
        let before = g.len();
        let root = decompose(&mut g, id, &FusedOpParams::IndexedMatMul { quantized });
        assert_eq!((root, g.len()), (id, before));
    }

    #[test]
    fn declines_when_an_inner_node_has_another_consumer() {
        let mut g = Graph::new();
        let (id, _) = fused(&mut g);
        let root = decompose(
            &mut g,
            id,
            &FusedOpParams::IndexedMatMul { quantized: None },
        );
        let mm = g.node(root).inputs[0];
        node(&mut g, Op::Relu, vec![mm], &[5, 1, 2], DType::F32);
        assert!(canonical_pattern(&g, root).is_none());
    }
}
