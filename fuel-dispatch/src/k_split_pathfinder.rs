// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offers the sliced-contraction matmul (ROADMAP row 172 item 4) as an `Op::Branch` arm: arm 0
//! is the graph's own `MatMul`, arm 1 is one `FusedOps::MATMUL_K_SPLIT` node over the same two
//! operands. The planner picks the slice count here; the kernel never does.
//!
//! The rule is the measured one recorded in
//! `docs/design-notes/2026-12-22-row172-item4-plan-level-k-split.md`: a product with few
//! output elements and a long contracted axis. `fuel-cpu-backend/examples/k_split_speed.rs`
//! measured every shape this rule offers as faster split (1.45x to 2.90x) and the shapes
//! outside it as slower or not worth the extra partial buffers.

use std::collections::{HashMap, HashSet};

use fuel_graph::registry::{FusedOpParams, FusedOps};
use fuel_graph::{Graph, Node, NodeId, Op};
use fuel_ir::probe::BackendId;
use fuel_ir::{DType, Result};

use crate::driver::{OptimizationContext, Pathfinder};

/// Largest `m * n` offered a split: above it the whole matmul already has enough output tiles
/// to keep the pool busy.
const MAX_OUTPUT_ELEMS: usize = 4096;
/// Smallest `m * n * k` offered a split: below it the thread hand-off costs more than it saves.
const MIN_WORK: usize = 1 << 20;
/// Smallest contracted length one slice may carry.
const MIN_SLICE_LEN: usize = 256;

/// The slice count for an `m x k @ k x n` f32 product on `workers` threads, or `None` when the
/// product is not in the measured region. The largest divisor of `k` in `2..=workers` whose
/// slices each carry at least [`MIN_SLICE_LEN`] elements of `k`.
pub fn choose_k_slices(m: usize, n: usize, k: usize, workers: usize) -> Option<usize> {
    let out = m.checked_mul(n)?;
    if out == 0 || out > MAX_OUTPUT_ELEMS || out.checked_mul(k)? < MIN_WORK {
        return None;
    }
    (2..=workers)
        .rev()
        .find(|s| k.is_multiple_of(*s) && k / s >= MIN_SLICE_LEN)
}

/// The registered [`Pathfinder`]; see the module docs. v1 offers the arm only for a plain
/// rank-2 f32 `MatMul` the plan placed on the CPU.
pub struct KSplitPathfinder;

impl Pathfinder for KSplitPathfinder {
    fn name(&self) -> &'static str {
        "KSplitArm"
    }

    fn propose(&self, graph: &mut Graph, ctx: &OptimizationContext<'_>) -> Result<()> {
        let workers = fuel_cpu_backend::byte_kernels::matmul_k_split_workers();
        let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for i in 0..graph.len() {
            for &input in &graph.node(NodeId(i)).inputs {
                consumers.entry(input).or_default().push(NodeId(i));
            }
        }
        let mut found: Vec<(NodeId, NodeId, usize)> = Vec::new();
        for &root in ctx.order {
            let node = graph.node(root);
            if !matches!(node.op, Op::MatMul)
                || node.dtype != DType::F32
                || node.inputs.len() != 2
                || graph.matmul_row_count(root).is_some()
            {
                continue;
            }
            let (a, b) = (node.inputs[0], node.inputs[1]);
            let (ad, bd) = (graph.node(a).shape.dims(), graph.node(b).shape.dims());
            if ad.len() != 2
                || bd.len() != 2
                || graph.node(a).dtype != DType::F32
                || graph.node(b).dtype != DType::F32
                || ad[1] != bd[0]
            {
                continue;
            }
            let Some(k_slices) = choose_k_slices(ad[0], bd[1], ad[1], workers) else {
                continue;
            };
            let on_cpu = ctx
                .plan
                .alternatives(root)
                .and_then(|alts| alts.alternatives().first().map(|c| c.backend))
                == Some(BackendId::Cpu);
            // Exactly one consumer: it is where the two arms reconverge.
            let Some(&[reconverge]) = consumers.get(&root).map(Vec::as_slice) else {
                continue;
            };
            // Both arms read `a`; the split node also reads `b` from outside the arms, so `b`
            // must not be computed from `a` (the graph refuses an arm interior read from
            // outside the arm).
            if !on_cpu || a == b || reads_from(graph, b, a) {
                continue;
            }
            found.push((root, reconverge, k_slices));
        }
        for (root, reconverge, k_slices) in found {
            let (a, b, shape, dtype) = {
                let n = graph.node(root);
                (n.inputs[0], n.inputs[1], n.shape.clone(), n.dtype)
            };
            let fused = graph.push(Node {
                op: Op::Fused(
                    FusedOps::MATMUL_K_SPLIT,
                    FusedOpParams::MatMulKSplit { k_slices },
                ),
                inputs: vec![a, b],
                shape,
                dtype,
            });
            graph.set_target_backend(fused, BackendId::Cpu);
            let mut branch = graph.open_branch(a);
            branch.add_arm(root); // arm 0 — the graph's own matmul
            branch.add_arm(fused); // arm 1 — the sliced contraction
            branch.finalize_branches(graph, reconverge)?;
        }
        Ok(())
    }
}

/// Whether `from` is `target` or reads it through any chain of inputs.
fn reads_from(graph: &Graph, from: NodeId, target: NodeId) -> bool {
    let mut seen: HashSet<NodeId> = HashSet::new();
    let mut stack = vec![from];
    while let Some(n) = stack.pop() {
        if n == target {
            return true;
        }
        if seen.insert(n) {
            stack.extend(graph.node(n).inputs.iter().copied());
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::choose_k_slices;

    /// The measured grid (`k_split_speed`): each shape below was timed whole and split.
    /// `(m, n, k, offered)` where `offered` follows from the rule; the comment gives the
    /// measured whole/split ratio.
    #[test]
    fn the_rule_offers_exactly_the_shapes_that_measured_faster_split() {
        let grid: [(usize, usize, usize, bool); 9] = [
            (1, 64, 8192, false),    // 0.75x: split loses
            (1, 256, 8192, true),    // 2.55x
            (1, 1024, 8192, true),   // 1.69x
            (4, 64, 16384, true),    // 2.90x
            (8, 128, 16384, true),   // 2.48x
            (16, 256, 8192, true),   // 1.45x
            (64, 64, 8192, true),    // 1.74x
            (256, 256, 2048, false), // 0.39x: split loses
            (512, 512, 512, false),  // 0.12x: split loses
        ];
        for (m, n, k, offered) in grid {
            assert_eq!(
                choose_k_slices(m, n, k, 32).is_some(),
                offered,
                "({m}, {n}, {k})"
            );
        }
    }

    #[test]
    fn the_slice_count_divides_k_and_keeps_each_slice_long() {
        for (m, n, k) in [(1, 256, 8192), (4, 64, 16384), (8, 128, 16384)] {
            let s = choose_k_slices(m, n, k, 32).expect("offered");
            assert!((2..=32).contains(&s));
            assert_eq!(k % s, 0);
            assert!(k / s >= 256);
        }
        // Fewer workers, fewer slices; one worker, none.
        assert_eq!(choose_k_slices(1, 256, 8192, 4), Some(4));
        assert_eq!(choose_k_slices(1, 256, 8192, 1), None);
        // A K with no usable divisor is not offered a split.
        assert_eq!(choose_k_slices(1, 256, 8191, 32), None);
    }
}
