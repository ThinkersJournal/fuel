// SPDX-License-Identifier: MIT OR Apache-2.0
//! The conv epilogue (ROADMAP row 172 item 3; design:
//! `docs/design-notes/2026-11-25-row172-item3-conv-epilogue.md`, revision at the top).
//!
//! The epilogue is an ELEMENTWISE RECIPE over the conv output, not a list of
//! activations: [`extract_epilogue`] reads, from a root, the elementwise region that
//! consumes a `CONV2D` node and returns it as portable recipe data (a
//! [`PatternNode`] whose `Bind 0` is the conv output, `Bind 1..` the extra operands:
//! bias broadcast, scale, residual) plus the live scalars in pre-order, the same open-slot
//! convention every other recipe uses. Anything not elementwise is an operand, not part of
//! the region.

use crate::registry::{
    BackwardKind, FusedOpEntry, FusedOpFamily, FusedOpParams, FusedOps, PatternMatch,
    SubgraphPattern,
};
use crate::{Graph, Node, NodeId, Op};
use fireline_grammar::{OpAttrs, OpTag, PatternNode};
use fuel_ir::{DType, Shape};
use std::collections::HashMap;

/// Metadata-side registry entry for Conv2DEpilogue.
pub fn entry() -> FusedOpEntry {
    FusedOpEntry {
        destructive_input: None,
        id: FusedOps::CONV2D_EPILOGUE,
        name: "Conv2DEpilogue",
        family: FusedOpFamily::Forward,
        pattern: SubgraphPattern::Callable(canonical_pattern),
        decompose,
        backward: BackwardKind::NotDifferentiable,
        shape_rule,
        dtype_rule: dtype_passthrough,
        output_views: None,
    }
}

/// No static rewrite: the region is found by [`extract_epilogue`], which reads a
/// whole elementwise region, not one fixed shape.
fn canonical_pattern(_graph: &Graph, _root: NodeId) -> Option<PatternMatch> {
    None
}

fn conv_params(params: &FusedOpParams) -> Option<FusedOpParams> {
    match params {
        FusedOpParams::Conv2DEpilogue {
            stride,
            padding,
            groups,
            ..
        } => Some(FusedOpParams::Conv2D {
            stride: *stride,
            padding: *padding,
            groups: *groups,
        }),
        _ => None,
    }
}

/// The conv's output shape: an elementwise epilogue keeps it ([`build_node`]
/// declines a region that would not).
fn shape_rule(input_shapes: &[Shape], params: &FusedOpParams) -> Shape {
    match conv_params(params) {
        Some(p) => (crate::registry::conv2d::entry().shape_rule)(input_shapes, &p),
        None => input_shapes[0].clone(),
    }
}

fn dtype_passthrough(input_dtypes: &[DType], _params: &FusedOpParams) -> DType {
    input_dtypes[0]
}

/// Push the fused node for an extracted region rooted at `root`. `None` when the
/// region does not keep the conv output's shape and dtype (it then stays as it is).
pub fn build_node(graph: &mut Graph, root: NodeId, found: &Extracted) -> Option<NodeId> {
    let conv = graph.node(found.conv);
    let Op::Fused(
        _,
        FusedOpParams::Conv2D {
            stride,
            padding,
            groups,
        },
    ) = conv.op
    else {
        return None;
    };
    let top = graph.node(root);
    if top.shape != conv.shape || top.dtype != conv.dtype {
        return None;
    }
    let (shape, dtype) = (top.shape.clone(), top.dtype);
    let mut inputs = conv.inputs.clone();
    let has_bias = inputs.len() == 3;
    inputs.extend_from_slice(&found.extras);
    let params = FusedOpParams::Conv2DEpilogue {
        stride,
        padding,
        groups,
        has_bias,
        recipe: Box::new(found.recipe.clone()),
        scalars: found.scalars.clone(),
    };
    Some(graph.push(Node {
        op: Op::Fused(FusedOps::CONV2D_EPILOGUE, params),
        inputs,
        shape,
        dtype,
    }))
}

/// Lower to the `CONV2D` node followed by the recipe's own ops. Any failure
/// returns `id` unchanged (G2; never a panic).
pub fn decompose(graph: &mut Graph, id: NodeId, params: &FusedOpParams) -> NodeId {
    let FusedOpParams::Conv2DEpilogue {
        has_bias,
        recipe,
        scalars,
        ..
    } = params
    else {
        return id;
    };
    let Some(conv_params) = conv_params(params) else {
        return id;
    };
    let node = graph.node(id);
    let conv_arity = 2 + usize::from(*has_bias);
    let (inputs, dtype) = (node.inputs.clone(), node.dtype);
    if inputs.len() < conv_arity
        || crate::runtime_fused::validate_recipe(recipe).is_err()
        || recipe.bind_indices().len() != 1 + inputs.len() - conv_arity
        || scalars.len() != crate::runtime_fused::count_scalar_slots(recipe)
    {
        return id;
    }
    let shapes: Vec<Shape> = inputs[..conv_arity]
        .iter()
        .map(|&i| graph.node(i).shape.clone())
        .collect();
    let conv = graph.push(Node {
        shape: (crate::registry::conv2d::entry().shape_rule)(&shapes, &conv_params),
        op: Op::Fused(FusedOps::CONV2D, conv_params),
        inputs: inputs[..conv_arity].to_vec(),
        dtype,
    });
    let mut binds = vec![conv];
    binds.extend_from_slice(&inputs[conv_arity..]);
    crate::runtime_fused::try_emit_region(graph, recipe, &binds, scalars).unwrap_or(id)
}

/// What [`extract_epilogue`] found above a conv.
#[derive(Debug, Clone, PartialEq)]
pub struct Extracted {
    /// The `CONV2D` node the region consumes.
    pub conv: NodeId,
    /// The recipe: `Bind 0` = the conv output, `Bind 1..=extras.len()` = [`Self::extras`].
    pub recipe: PatternNode,
    /// The live scalars of the recipe's open slots, in pre-order.
    pub scalars: Vec<f64>,
    /// The non-elementwise operands (bias broadcast, scale, residual), by `Bind` index
    /// `1..`.
    pub extras: Vec<NodeId>,
}

/// Elementwise ops an epilogue region may contain (a property of the op, not a list of
/// activations: every one of these is a primitive already in the graph's op set).
fn epilogue_tag(op: &Op) -> Option<OpTag> {
    let tag = crate::jit::op_to_tag(op)?;
    use OpTag::*;
    matches!(
        tag,
        Add | Sub
            | Mul
            | Div
            | Maximum
            | Minimum
            | Neg
            | Abs
            | Sqr
            | Sqrt
            | Rsqrt
            | Recip
            | Exp
            | Log
            | Sin
            | Cos
            | Tanh
            | Sigmoid
            | Silu
            | GeluTanh
            | Gelu
            | Relu
            | Erf
            | Step
            | Floor
            | Ceil
            | Round
            | Sign
            | AddScalar
            | MulScalar
            | Clamp
            | Equal
            | Ne
            | Lt
            | Le
            | Gt
            | Ge
            | Where
    )
    .then_some(tag)
}

fn scalars_of(op: &Op) -> Vec<f64> {
    match op {
        Op::AddScalar(c) | Op::MulScalar(c) => vec![*c],
        Op::Clamp { min, max } => vec![*min, *max],
        _ => Vec::new(),
    }
}

fn is_conv(graph: &Graph, id: NodeId) -> bool {
    matches!(
        graph.node(id).op,
        Op::Fused(fid, FusedOpParams::Conv2D { .. }) if fid == FusedOps::CONV2D
    )
}

/// The most elementwise nodes an epilogue region may hold. [`extract_epilogue`] reads a region
/// by recursion, once per elementwise node, and the pathfinder calls it on EVERY node of the
/// graph, so an unbounded read walks a long elementwise chain (no conv in it at all) to its
/// bottom from each node: a stack overflow on a 2 MiB thread at a few hundred stages, and a
/// quadratic walk before that. A region over the bound is declined (the graph keeps its
/// unfused ops); no model's conv epilogue is anywhere near it.
pub const MAX_EPILOGUE_NODES: usize = 64;

/// Read the elementwise region rooted at `root` that consumes exactly one `CONV2D`
/// node. `None` when there is no conv under `root`, no elementwise op between them, or
/// the conv's output is also consumed OUTSIDE the region (fusing would compute it twice).
pub fn extract_epilogue(graph: &Graph, root: NodeId) -> Option<Extracted> {
    struct Walk<'a> {
        graph: &'a Graph,
        conv: Option<NodeId>,
        scalars: Vec<f64>,
        extras: Vec<NodeId>,
        in_region: HashMap<NodeId, usize>, // region node -> references made to it
        conv_refs: usize,
        elementwise: usize,
        mixed: bool,   // a second, different conv was reached
        too_big: bool, // the region passed MAX_EPILOGUE_NODES
    }
    impl Walk<'_> {
        fn visit(&mut self, id: NodeId) -> PatternNode {
            if is_conv(self.graph, id) {
                match self.conv {
                    None => self.conv = Some(id),
                    Some(c) if c != id => self.mixed = true,
                    Some(_) => {}
                }
                self.conv_refs += 1;
                return PatternNode::Bind { index: 0 };
            }
            let node = self.graph.node(id);
            if let Some(tag) = epilogue_tag(&node.op) {
                if self.elementwise >= MAX_EPILOGUE_NODES {
                    // Stop descending: the region is declined, and the recursion stays bounded.
                    self.too_big = true;
                    return PatternNode::Bind { index: 0 };
                }
                self.elementwise += 1;
                *self.in_region.entry(id).or_insert(0) += 1;
                // Pre-order: this node's open scalar slots come before its children's.
                self.scalars.extend(scalars_of(&node.op));
                let operands: Vec<PatternNode> =
                    node.inputs.iter().map(|&c| self.visit(c)).collect();
                return PatternNode::Op {
                    op: tag,
                    operands,
                    attrs: OpAttrs::default(),
                };
            }
            // Not elementwise and not the conv: an operand of the region (deduplicated
            // by node identity, so a repeated operand is the same Bind index).
            let slot = match self.extras.iter().position(|&e| e == id) {
                Some(k) => k,
                None => {
                    self.extras.push(id);
                    self.extras.len() - 1
                }
            };
            PatternNode::Bind {
                index: u8::try_from(slot + 1).unwrap_or(u8::MAX),
            }
        }
    }
    let mut w = Walk {
        graph,
        conv: None,
        scalars: Vec::new(),
        extras: Vec::new(),
        in_region: HashMap::new(),
        conv_refs: 0,
        elementwise: 0,
        mixed: false,
        too_big: false,
    };
    let recipe = w.visit(root);
    if w.too_big {
        return None;
    }
    let conv = w.conv?;
    if w.mixed || w.elementwise == 0 || w.extras.len() >= usize::from(u8::MAX) {
        return None;
    }
    // Every consumer of the conv must be inside the region: the fused node replaces the
    // conv, so a consumer outside would force the conv to be computed a second time.
    let counts = consumer_counts(graph);
    if counts.get(&conv).copied().unwrap_or(0)
        != distinct_region_consumers(graph, conv, &w.in_region)
    {
        return None;
    }
    // Likewise every interior node (all but the root) must be read only inside the region.
    for (&n, &refs) in &w.in_region {
        if n != root && counts.get(&n).copied().unwrap_or(0) != refs {
            return None;
        }
    }
    Some(Extracted {
        conv,
        recipe,
        scalars: w.scalars,
        extras: w.extras,
    })
}

/// How many (consumer node, input slot) references to `conv` come from region nodes.
fn distinct_region_consumers(
    graph: &Graph,
    conv: NodeId,
    region: &HashMap<NodeId, usize>,
) -> usize {
    region
        .keys()
        .map(|&n| graph.node(n).inputs.iter().filter(|&&i| i == conv).count())
        .sum()
}

fn consumer_counts(graph: &Graph) -> HashMap<NodeId, usize> {
    let mut counts: HashMap<NodeId, usize> = HashMap::new();
    for nid in 0..graph.len() {
        for &input in &graph.node(NodeId(nid)).inputs {
            *counts.entry(input).or_insert(0) += 1;
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Node, NodeHandle};
    use fuel_ir::{DType, Shape};
    use std::sync::{Arc, RwLock};

    fn conv_graph() -> (Arc<RwLock<Graph>>, NodeHandle) {
        let graph = Arc::new(RwLock::new(Graph::new()));
        let (x, w) = {
            let mut g = graph.write().unwrap();
            let c = |g: &mut Graph, dims: &[usize]| {
                g.push(Node {
                    op: Op::Const,
                    inputs: vec![],
                    shape: Shape::from_dims(dims),
                    dtype: DType::F32,
                })
            };
            (c(&mut g, &[1, 2, 6, 6]), c(&mut g, &[3, 2, 3, 3]))
        };
        let x = NodeHandle::from_existing(Arc::clone(&graph), x);
        let w = NodeHandle::from_existing(Arc::clone(&graph), w);
        let conv = x.conv2d(&w, None, (1, 1), (1, 1), 1);
        (graph, conv)
    }

    fn op(tag: OpTag, operands: Vec<PatternNode>) -> PatternNode {
        PatternNode::Op {
            op: tag,
            operands,
            attrs: OpAttrs::default(),
        }
    }
    fn bind(i: u8) -> PatternNode {
        PatternNode::Bind { index: i }
    }

    /// A chain of `n` relus over the conv output.
    fn relu_chain(n: usize) -> (Arc<RwLock<Graph>>, NodeHandle) {
        let (graph, conv) = conv_graph();
        let mut x = conv;
        for _ in 0..n {
            x = x.relu();
        }
        (graph, x)
    }

    /// A region at the bound is read (control); one node past it is declined; and a long chain
    /// with NO conv under it is declined without walking to the bottom of the chain.
    #[test]
    fn a_region_past_the_node_bound_is_declined() {
        let (graph, at) = relu_chain(MAX_EPILOGUE_NODES);
        assert!(
            extract_epilogue(&graph.read().unwrap(), at.id()).is_some(),
            "control: a region of exactly the bound is read"
        );
        let (graph, over) = relu_chain(MAX_EPILOGUE_NODES + 1);
        assert!(extract_epilogue(&graph.read().unwrap(), over.id()).is_none());

        let (graph, _conv) = conv_graph();
        let mut x = {
            let g = graph.read().unwrap();
            NodeHandle::from_existing(Arc::clone(&graph), NodeId(g.len() - 1))
        };
        for _ in 0..4096 {
            x = x.relu();
        }
        let id = x.id();
        let done = std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(move || extract_epilogue(&graph.read().unwrap(), id).is_some())
            .unwrap()
            .join()
            .expect("a 4096-node chain overflowed a 512 KiB stack");
        assert!(
            !done,
            "a 4096-node region is past the bound and must be declined"
        );
    }

    #[test]
    fn a_pure_activation_is_the_whole_recipe() {
        let (graph, conv) = conv_graph();
        let out = conv.relu();
        let g = graph.read().unwrap();
        let e = extract_epilogue(&g, out.id()).expect("relu over a conv is an epilogue");
        assert_eq!(e.conv, conv.id());
        assert_eq!(e.recipe, op(OpTag::Relu, vec![bind(0)]));
        assert!(e.scalars.is_empty() && e.extras.is_empty());
    }

    /// leaky-relu = max(x, 0.2 * x): the conv output is read twice, the scalar is carried
    /// in pre-order (the open-slot convention), no extra operand.
    #[test]
    fn a_shared_conv_output_and_a_scalar_are_carried() {
        let (graph, conv) = conv_graph();
        let out = conv.maximum(&conv.mul_scalar(0.2));
        let g = graph.read().unwrap();
        let e = extract_epilogue(&g, out.id()).expect("leaky relu");
        assert_eq!(
            e.recipe,
            op(
                OpTag::Maximum,
                vec![bind(0), op(OpTag::MulScalar, vec![bind(0)])]
            )
        );
        assert_eq!(e.scalars, vec![0.2]);
        assert!(e.extras.is_empty());
    }

    /// conv + a broadcast bias then an activation: the broadcast bias is an extra operand
    /// (Bind 1), not part of the region (it is not elementwise).
    #[test]
    fn a_bias_broadcast_is_an_extra_operand() {
        let (graph, conv) = conv_graph();
        let bias = {
            let mut g = graph.write().unwrap();
            let b = g.push(Node {
                op: Op::Const,
                inputs: vec![],
                shape: Shape::from_dims(&[3]),
                dtype: DType::F32,
            });
            let bb = g.push(Node {
                op: Op::BroadcastTo(Shape::from_dims(&[1, 3, 6, 6])),
                inputs: vec![b],
                shape: Shape::from_dims(&[1, 3, 6, 6]),
                dtype: DType::F32,
            });
            NodeHandle::from_existing(Arc::clone(&graph), bb)
        };
        let out = conv.add(&bias).tanh();
        let g = graph.read().unwrap();
        let e = extract_epilogue(&g, out.id()).expect("bias + tanh");
        assert_eq!(
            e.recipe,
            op(OpTag::Tanh, vec![op(OpTag::Add, vec![bind(0), bind(1)])])
        );
        assert_eq!(e.extras, vec![bias.id()]);
    }

    /// An interior node also read outside the region would stay in the graph and keep the
    /// conv alive: the region is declined.
    #[test]
    fn declines_when_an_interior_node_is_read_outside_the_region() {
        let (graph, conv) = conv_graph();
        let mid = conv.relu();
        let out = mid.tanh();
        let _other = mid.neg(); // `mid` is also consumed outside the region
        let g = graph.read().unwrap();
        assert!(extract_epilogue(&g, out.id()).is_none());
    }

    /// Sabotage siblings: declines with no conv, with nothing elementwise above the conv,
    /// and when the conv output is ALSO consumed outside the region.
    #[test]
    fn declines_without_a_conv_a_region_or_when_the_conv_is_shared() {
        let (graph, conv) = conv_graph();
        let x = {
            let g = graph.read().unwrap();
            g.node(conv.id()).inputs[0]
        };
        let g = graph.read().unwrap();
        assert!(
            extract_epilogue(&g, x).is_none(),
            "a Const root has no conv"
        );
        assert!(
            extract_epilogue(&g, conv.id()).is_none(),
            "the conv alone is no region"
        );
        drop(g);
        let out = conv.relu();
        let _other = conv.exp(); // the conv output is also read outside the region
        let g = graph.read().unwrap();
        assert!(
            extract_epilogue(&g, out.id()).is_none(),
            "a shared conv is not fused"
        );
    }
}
