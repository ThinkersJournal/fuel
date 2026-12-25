// SPDX-License-Identifier: MIT OR Apache-2.0
//! MatMulKSplit: `a @ b` summed over `k_slices` slices of the contracted axis, as ONE fused
//! node (ROADMAP row 172 item 4; design:
//! `docs/design-notes/2026-12-22-row172-item4-plan-level-k-split.md`).
//!
//! Inputs `(a [.., M, K], b [.., K, N])` with equal batch dims. Slice `i` of `s = k_slices`
//! covers `[i*K/s, (i+1)*K/s)` of `K`; the partial products are added in ascending slice
//! order. `K` must be a multiple of `s`. The number is the planner's (or a caller's); nothing
//! here picks or adjusts it. `s = 1` is the plain matmul. For `s > 1` the sum is
//! re-associated, so the bits may differ from the unsplit matmul.
//!
//! The node is offered by the planner, never recognised from a primitive subgraph, so
//! `canonical_pattern` never matches. `decompose` is the `Slice` / `MatMul` / `Add` form and
//! is the correctness reference.

use crate::registry::{
    BackwardKind, FusedOpEntry, FusedOpFamily, FusedOpParams, FusedOps, PatternMatch,
    SubgraphPattern,
};
use crate::{Graph, Node, NodeId, Op};
use fuel_ir::{DType, Shape};

/// Metadata-side registry entry for MatMulKSplit.
pub fn entry() -> FusedOpEntry {
    FusedOpEntry {
        destructive_input: None,
        id: FusedOps::MATMUL_K_SPLIT,
        name: "MatMulKSplit",
        family: FusedOpFamily::Forward,
        pattern: SubgraphPattern::Callable(canonical_pattern),
        decompose,
        backward: BackwardKind::NotDifferentiable,
        shape_rule,
        dtype_rule,
        output_views: None,
    }
}

/// Build-time validation of the slice count against the contracted length: `s >= 1` and
/// `K % s == 0`. A typed error, never a panic.
pub fn validate_k_slices(k_slices: usize, k: usize) -> Result<(), String> {
    if k_slices == 0 || !k.is_multiple_of(k_slices) {
        return Err(format!(
            "MatMulKSplit: k_slices={k_slices} must be >= 1 and divide K={k}"
        ));
    }
    Ok(())
}

/// The matmul output: `a`'s leading dims and `M`, then `b`'s `N`.
pub fn shape_rule(input_shapes: &[Shape], _params: &FusedOpParams) -> Shape {
    let (Some(a), Some(b)) = (input_shapes.first(), input_shapes.get(1)) else {
        return Shape::from_dims(&[]);
    };
    let (ad, bd) = (a.dims(), b.dims());
    let (Some((_, lead)), Some(&n)) = (ad.split_last(), bd.last()) else {
        return a.clone();
    };
    let mut dims = lead.to_vec();
    dims.push(n);
    Shape::from_dims(&dims)
}

/// The output dtype is `a`'s.
pub fn dtype_rule(input_dtypes: &[DType], _params: &FusedOpParams) -> DType {
    input_dtypes.first().copied().unwrap_or(DType::F32)
}

/// Lower to the `Slice` / `MatMul` / `Add` form, partials added in ascending slice order.
/// Returns `id` unchanged on any malformed input (G2; never a panic).
pub fn decompose(graph: &mut Graph, id: NodeId, params: &FusedOpParams) -> NodeId {
    let FusedOpParams::MatMulKSplit { k_slices } = params else {
        return id;
    };
    let s = *k_slices;
    let (a, b, dtype, out_shape) = {
        let n = graph.node(id);
        if n.inputs.len() != 2 {
            return id;
        }
        (n.inputs[0], n.inputs[1], n.dtype, n.shape.clone())
    };
    let (a_shape, b_shape) = (graph.node(a).shape.clone(), graph.node(b).shape.clone());
    let (ad, bd) = (a_shape.dims(), b_shape.dims());
    if ad.len() < 2 || ad.len() != bd.len() || ad[..ad.len() - 2] != bd[..bd.len() - 2] {
        return id;
    }
    let (k, k_b) = (ad[ad.len() - 1], bd[bd.len() - 2]);
    if k != k_b || validate_k_slices(s, k).is_err() {
        return id;
    }
    if s == 1 {
        return graph.push(Node {
            op: Op::MatMul,
            inputs: vec![a, b],
            shape: out_shape,
            dtype,
        });
    }
    let len = k / s;
    let (a_axis, b_axis) = (ad.len() - 1, bd.len() - 2);
    let mut acc: Option<NodeId> = None;
    for i in 0..s {
        let mut a_dims = ad.to_vec();
        a_dims[a_axis] = len;
        let a_i = graph.push(Node {
            op: Op::Slice {
                dim: a_axis,
                start: i * len,
                len,
            },
            inputs: vec![a],
            shape: Shape::from_dims(&a_dims),
            dtype: graph.node(a).dtype,
        });
        let mut b_dims = bd.to_vec();
        b_dims[b_axis] = len;
        let b_i = graph.push(Node {
            op: Op::Slice {
                dim: b_axis,
                start: i * len,
                len,
            },
            inputs: vec![b],
            shape: Shape::from_dims(&b_dims),
            dtype: graph.node(b).dtype,
        });
        let part = graph.push(Node {
            op: Op::MatMul,
            inputs: vec![a_i, b_i],
            shape: out_shape.clone(),
            dtype,
        });
        acc = Some(match acc {
            None => part,
            Some(sum) => graph.push(Node {
                op: Op::Add,
                inputs: vec![sum, part],
                shape: out_shape.clone(),
                dtype,
            }),
        });
    }
    acc.unwrap_or(id)
}

/// MatMulKSplit is offered by the planner, never recognised from a primitive subgraph.
pub fn canonical_pattern(_graph: &Graph, _root: NodeId) -> Option<PatternMatch> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(g: &mut Graph, dims: &[usize]) -> NodeId {
        g.push(Node {
            op: Op::Const,
            inputs: vec![],
            shape: Shape::from_dims(dims),
            dtype: DType::F32,
        })
    }

    /// `MatMulKSplit` over `a [2, 4, 12]` and `b [2, 12, 5]` with `s` slices.
    fn fused(g: &mut Graph, s: usize) -> (NodeId, NodeId, NodeId) {
        let a = leaf(g, &[2, 4, 12]);
        let b = leaf(g, &[2, 12, 5]);
        let f = g.push(Node {
            op: Op::Fused(
                FusedOps::MATMUL_K_SPLIT,
                FusedOpParams::MatMulKSplit { k_slices: s },
            ),
            inputs: vec![a, b],
            shape: Shape::from_dims(&[2, 4, 5]),
            dtype: DType::F32,
        });
        (f, a, b)
    }

    fn params(s: usize) -> FusedOpParams {
        FusedOpParams::MatMulKSplit { k_slices: s }
    }

    #[test]
    fn a_slice_count_that_does_not_divide_k_is_a_typed_error() {
        assert!(validate_k_slices(3, 12).is_ok());
        assert!(validate_k_slices(1, 12).is_ok());
        assert!(validate_k_slices(0, 12).is_err());
        assert!(validate_k_slices(5, 12).is_err());
        assert!(validate_k_slices(13, 12).is_err());
    }

    #[test]
    fn shape_and_dtype_follow_the_matmul() {
        let shapes = [Shape::from_dims(&[2, 4, 12]), Shape::from_dims(&[2, 12, 5])];
        assert_eq!(shape_rule(&shapes, &params(3)).dims(), &[2, 4, 5]);
        assert_eq!(
            dtype_rule(&[DType::BF16, DType::BF16], &params(3)),
            DType::BF16
        );
    }

    /// One slice is the plain matmul on the original operands.
    #[test]
    fn one_slice_decomposes_to_a_plain_matmul() {
        let mut g = Graph::new();
        let (f, a, b) = fused(&mut g, 1);
        let root = decompose(&mut g, f, &params(1));
        assert!(matches!(g.node(root).op, Op::MatMul));
        assert_eq!(g.node(root).inputs, vec![a, b]);
    }

    /// Three slices: `Add(Add(p0, p1), p2)`, each partial `MatMul(Slice(a), Slice(b))` of the
    /// slice's own range of K, in ascending order. The order is part of the op's identity.
    #[test]
    fn slices_are_added_in_ascending_order() {
        let mut g = Graph::new();
        let (f, a, b) = fused(&mut g, 3);
        let root = decompose(&mut g, f, &params(3));
        assert_ne!(root, f);
        assert_eq!(g.node(root).shape.dims(), &[2, 4, 5]);
        let start_of = |g: &Graph, part: NodeId| -> (usize, usize) {
            let mm = g.node(part);
            assert!(matches!(mm.op, Op::MatMul), "partial is a MatMul");
            let (
                Op::Slice {
                    start: sa,
                    len: la,
                    dim: da,
                },
                Op::Slice {
                    start: sb,
                    len: lb,
                    dim: db,
                },
            ) = (&g.node(mm.inputs[0]).op, &g.node(mm.inputs[1]).op)
            else {
                panic!("partial operands are slices");
            };
            assert_eq!((*da, *db), (2, 1), "a slices its last axis, b its K axis");
            assert_eq!((*la, *lb, *sa), (4, 4, *sb));
            assert_eq!(g.node(mm.inputs[0]).inputs, vec![a]);
            assert_eq!(g.node(mm.inputs[1]).inputs, vec![b]);
            (*sa, *la)
        };
        let top = g.node(root);
        assert!(matches!(top.op, Op::Add));
        let inner = g.node(top.inputs[0]);
        assert!(matches!(inner.op, Op::Add));
        assert_eq!(start_of(&g, inner.inputs[0]), (0, 4));
        assert_eq!(start_of(&g, inner.inputs[1]), (4, 4));
        assert_eq!(start_of(&g, top.inputs[1]), (8, 4));
    }

    /// Sabotage siblings: a count that does not divide K, or operands that disagree on K,
    /// leave the node unchanged.
    #[test]
    fn a_malformed_node_is_left_unchanged() {
        let mut g = Graph::new();
        let (f, _, _) = fused(&mut g, 5);
        assert_eq!(decompose(&mut g, f, &params(5)), f);
        let (f0, _, _) = fused(&mut g, 0);
        assert_eq!(decompose(&mut g, f0, &params(0)), f0);
        let a = leaf(&mut g, &[4, 12]);
        let b = leaf(&mut g, &[10, 5]);
        let bad = g.push(Node {
            op: Op::Fused(FusedOps::MATMUL_K_SPLIT, params(2)),
            inputs: vec![a, b],
            shape: Shape::from_dims(&[4, 5]),
            dtype: DType::F32,
        });
        assert_eq!(decompose(&mut g, bad, &params(2)), bad);
    }

    #[test]
    fn the_node_is_never_recognised_from_a_subgraph() {
        let mut g = Graph::new();
        let (f, _, _) = fused(&mut g, 3);
        let root = decompose(&mut g, f, &params(3));
        assert!(canonical_pattern(&g, root).is_none());
    }
}
