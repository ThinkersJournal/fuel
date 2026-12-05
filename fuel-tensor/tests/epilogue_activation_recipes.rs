// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row 172 item 3 (the conv epilogue): the epilogue is an ELEMENTWISE RECIPE over
//! the conv output, not a closed list of activations (pm-kernels, 2026-11-25;
//! CireSnave board 290). This file is the expressibility evidence for the union
//! bar: cuDNN's conv-bias-activation set (relu, tanh, sigmoid, elu, clipped-relu,
//! swish) plus the usual kernel-language ones (leaky-relu, relu6, softplus,
//! hardswish, hardsigmoid, mish, selu, softsign, hardtanh, gelu).
//!
//! Each activation is composed ONLY from ops Fuel has today and realized on the
//! CPU, then compared with an f64 closed form. A form that cannot be composed
//! would be a MISSING OP, named as a row; this run found none (the test
//! `every_named_activation_is_expressible_and_matches_its_closed_form` is the
//! census: it counts the set and asserts all matched).
//!
//! Characterisation, not born red: the ops already existed. The sabotage sibling
//! (`a_wrong_recipe_is_caught_at_the_stated_tolerance`) proves the tolerance can
//! fail: a leaky-relu with the wrong slope must exceed it.

use fuel_ir::Shape;
use fuel_tensor::lazy::Tensor;

/// A spread of inputs: negative, zero, small, large, both signs.
fn inputs() -> Vec<f32> {
    let mut v: Vec<f32> = (-24..=24).map(|i| i as f32 * 0.25).collect(); // -6 .. 6
    v.extend([0.01, -0.01, 0.5, -0.5, 1e-3, -1e-3]);
    v
}

fn tensor(x: &[f32]) -> Tensor {
    Tensor::from_f32(
        x.to_vec(),
        Shape::from_dims(&[x.len()]),
        &fuel_tensor::Device::cpu(),
    )
    .unwrap()
}

fn sigmoid_r(x: &Tensor) -> Tensor {
    // 1 / (1 + exp(-x)), from Exp / Neg / Recip / AddScalar only.
    x.neg().exp().add_scalar(1.0).recip()
}

fn softplus_r(x: &Tensor) -> Tensor {
    // The stable form: max(x, 0) + log(1 + exp(-|x|)).
    let zero = x.mul_scalar(0.0);
    x.maximum(&zero)
        .unwrap()
        .add(&x.abs().neg().exp().add_scalar(1.0).log())
        .unwrap()
}

fn leaky_r(x: &Tensor, slope: f64) -> Tensor {
    // max(x, slope * x), valid for 0 <= slope <= 1.
    x.maximum(&x.mul_scalar(slope)).unwrap()
}

fn elu_r(x: &Tensor, alpha: f64) -> Tensor {
    let zero = x.mul_scalar(0.0);
    let neg_branch = x.exp().add_scalar(-1.0).mul_scalar(alpha);
    x.gt(&zero).unwrap().where_cond(x, &neg_branch).unwrap()
}

fn selu_r(x: &Tensor) -> Tensor {
    const ALPHA: f64 = 1.673_263_242_354_377_3;
    const SCALE: f64 = 1.050_700_987_355_480_5;
    elu_r(x, ALPHA).mul_scalar(SCALE)
}

fn softsign_r(x: &Tensor) -> Tensor {
    x.div(&x.abs().add_scalar(1.0)).unwrap()
}

fn hardsigmoid_r(x: &Tensor) -> Tensor {
    x.add_scalar(3.0).clamp(0.0, 6.0).mul_scalar(1.0 / 6.0)
}

fn hardswish_r(x: &Tensor) -> Tensor {
    x.mul(&hardsigmoid_r(x)).unwrap()
}

fn mish_r(x: &Tensor) -> Tensor {
    x.mul(&softplus_r(x).tanh()).unwrap()
}

fn sigmoid_f(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus_f(x: f64) -> f64 {
    x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
}
/// `erf` by composite Simpson's rule over `[0, x]` (2000 panels). Accuracy bound: the
/// Simpson error is `(x * h^4 / 180) * max|f4|` with `h = x / 2000`, `f(t) = exp(-t^2)` and
/// `max|f4| = 12` (the fourth derivative at `t = 0`); for the largest argument used here
/// (`|x| <= 6 / sqrt(2)` = 4.25) that is about `4e-12`, six orders below the `2e-5`
/// comparison tolerance, so the tolerance is set by the f32 recipe, not by this reference
/// (checked against known values by `the_erf_reference_is_accurate_far_below_the_tolerance`).
fn erf_f(x: f64) -> f64 {
    erf_n(x, 2000)
}

fn erf_n(x: f64, n: usize) -> f64 {
    let h = x / n as f64;
    let f = |t: f64| (-t * t).exp();
    let mut s = f(0.0) + f(x);
    for i in 1..n {
        s += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    2.0 / std::f64::consts::PI.sqrt() * s * h / 3.0
}

struct Case {
    name: &'static str,
    recipe: Box<dyn Fn(&Tensor) -> Tensor>,
    reference: Box<dyn Fn(f64) -> f64>,
}

fn cases() -> Vec<Case> {
    let c =
        |name, recipe: Box<dyn Fn(&Tensor) -> Tensor>, reference: Box<dyn Fn(f64) -> f64>| Case {
            name,
            recipe,
            reference,
        };
    vec![
        c("relu", Box::new(|x| x.relu()), Box::new(|v| v.max(0.0))),
        c("tanh", Box::new(|x| x.tanh()), Box::new(|v| v.tanh())),
        c("sigmoid", Box::new(sigmoid_r), Box::new(sigmoid_f)),
        c(
            "elu(1.0)",
            Box::new(|x| elu_r(x, 1.0)),
            Box::new(|v| if v > 0.0 { v } else { v.exp() - 1.0 }),
        ),
        c(
            "clipped_relu(0,6) = relu6",
            Box::new(|x| x.clamp(0.0, 6.0)),
            Box::new(|v| v.clamp(0.0, 6.0)),
        ),
        c(
            "swish = x*sigmoid(x) from primitives",
            Box::new(|x| x.mul(&sigmoid_r(x)).unwrap()),
            Box::new(|v| v * sigmoid_f(v)),
        ),
        c(
            "silu (the op)",
            Box::new(|x| x.silu()),
            Box::new(|v| v * sigmoid_f(v)),
        ),
        c(
            "leaky_relu(0.01)",
            Box::new(|x| leaky_r(x, 0.01)),
            Box::new(|v| if v > 0.0 { v } else { 0.01 * v }),
        ),
        c(
            "leaky_relu(0.2)",
            Box::new(|x| leaky_r(x, 0.2)),
            Box::new(|v| if v > 0.0 { v } else { 0.2 * v }),
        ),
        c("softplus", Box::new(softplus_r), Box::new(softplus_f)),
        c(
            "hardsigmoid",
            Box::new(hardsigmoid_r),
            Box::new(|v| ((v + 3.0).clamp(0.0, 6.0)) / 6.0),
        ),
        c(
            "hardswish",
            Box::new(hardswish_r),
            Box::new(|v| v * ((v + 3.0).clamp(0.0, 6.0)) / 6.0),
        ),
        c(
            "mish",
            Box::new(mish_r),
            Box::new(|v| v * softplus_f(v).tanh()),
        ),
        c(
            "selu",
            Box::new(selu_r),
            Box::new(|v| {
                let (a, s) = (1.673_263_242_354_377_3_f64, 1.050_700_987_355_480_5_f64);
                s * if v > 0.0 { v } else { a * (v.exp() - 1.0) }
            }),
        ),
        c(
            "softsign",
            Box::new(softsign_r),
            Box::new(|v| v / (1.0 + v.abs())),
        ),
        c(
            "hardtanh(-1,1)",
            Box::new(|x| x.clamp(-1.0, 1.0)),
            Box::new(|v| v.clamp(-1.0, 1.0)),
        ),
        c(
            "gelu (erf, the op)",
            Box::new(|x| x.gelu()),
            Box::new(|v| 0.5 * v * (1.0 + erf_f(v / std::f64::consts::SQRT_2))),
        ),
    ]
}

/// Absolute-or-relative closeness at the f32 working precision (the recipes run in
/// f32 and compound a few roundings; calibrated by the sabotage sibling below).
fn close(got: f32, want: f64) -> bool {
    let (g, w) = (got as f64, want);
    (g - w).abs() <= 2e-5 + 2e-5 * w.abs()
}

#[test]
fn every_named_activation_is_expressible_and_matches_its_closed_form() {
    let xs = inputs();
    let mut bad: Vec<String> = Vec::new();
    let all = cases();
    for case in &all {
        let got = (case.recipe)(&tensor(&xs)).realize_f32();
        assert_eq!(got.len(), xs.len(), "{}: length", case.name);
        for (i, (&g, &x)) in got.iter().zip(xs.iter()).enumerate() {
            let want = (case.reference)(x as f64);
            if !close(g, want) {
                bad.push(format!("{} at x={x}: got {g}, want {want}", case.name));
                if bad.len() > 12 {
                    break;
                }
            }
            let _ = i;
        }
    }
    // Census: the set is the union bar named in the module doc (17 forms), and every
    // one is expressible from today's ops.
    assert_eq!(
        all.len(),
        17,
        "the activation set changed: update the census"
    );
    assert!(bad.is_empty(), "mismatches: {bad:#?}");
}

/// Sabotage sibling: the tolerance can fail. A leaky-relu built with the WRONG slope
/// (0.2 instead of 0.01) must be flagged against the 0.01 closed form.
#[test]
fn a_wrong_recipe_is_caught_at_the_stated_tolerance() {
    let xs = inputs();
    let got = leaky_r(&tensor(&xs), 0.2).realize_f32();
    let flagged = got
        .iter()
        .zip(xs.iter())
        .filter(|(g, x)| {
            let (g, x) = (**g, **x);
            let want = if x > 0.0 { x as f64 } else { 0.01 * x as f64 };
            !close(g, want)
        })
        .count();
    assert!(
        flagged > 10,
        "the wrong slope must be visible; flagged {flagged}"
    );
}

/// The gelu reference's own error is far below the tolerance: `erf_f` against values
/// known to 16 digits (`erf(0.5)`, `erf(1)`, `erf(3)`) and its oddness; at the largest
/// argument (4.25) it is checked by SELF-CONVERGENCE (2000 panels vs 16000 agree to 1e-10).
#[test]
fn the_erf_reference_is_accurate_far_below_the_tolerance() {
    for (x, want) in [
        (0.5_f64, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (3.0, 0.999_977_909_503_001_4),
    ] {
        assert!((erf_f(x) - want).abs() < 1e-10, "erf({x}) = {}", erf_f(x));
        assert!((erf_f(-x) + want).abs() < 1e-10, "erf(-{x}) odd");
    }
    assert!(
        (erf_f(4.25) - erf_n(4.25, 16_000)).abs() < 1e-10,
        "Simpson has converged at 4.25"
    );
}

/// The planner half's first obligation (row 172 item 3): every one of the 17 forms,
/// applied to a conv output, is read back by `extract_epilogue` as ONE recipe over the
/// conv (no extra operand, the conv found, at least one elementwise node): no activation
/// is special-cased and none needs a new op.
#[test]
fn every_named_activation_extracts_as_a_recipe_over_a_conv() {
    use fuel_graph::registry::conv2d_epilogue::extract_epilogue;
    let all = cases();
    assert_eq!(
        all.len(),
        17,
        "the activation set changed: update the census"
    );
    for case in &all {
        let x = Tensor::from_f32(
            vec![0.1; 2 * 6 * 6],
            Shape::from_dims(&[1, 2, 6, 6]),
            &fuel_tensor::Device::cpu(),
        )
        .unwrap();
        let w = x
            .const_f32_like(vec![0.2; 3 * 2 * 3 * 3], Shape::from_dims(&[3, 2, 3, 3]))
            .unwrap();
        let conv = x.conv2d(&w, None, (1, 1), (1, 1), 1).unwrap();
        let out = (case.recipe)(&conv);
        let handle = out.graph_tensor();
        let graph = handle.graph();
        let g = graph.read().unwrap();
        let e = extract_epilogue(&g, handle.id())
            .unwrap_or_else(|| panic!("{}: no epilogue extracted", case.name));
        assert!(e.extras.is_empty(), "{}: extras {:?}", case.name, e.extras);
        assert_eq!(e.conv, conv.graph_tensor().id(), "{}: the conv", case.name);
    }
}

/// Row 172 item 3, the fused node (born red): after the PRODUCTION optimize, each of the 17
/// forms over a conv is served by one fused node that reads the conv's own `(x, weight)`
/// and is not the plain `CONV2D`. No node type is named, so the test does not pick the
/// design of the carrier; the parity of its values is the next test, once it exists.
#[test]
fn every_named_activation_over_a_conv_fuses_into_one_node() {
    use fuel_dispatch::PlanOptions;
    use fuel_dispatch::optimize::optimize_graph_with_runtime_fusion;
    use fuel_graph::registry::FusedOps;
    use fuel_graph::{NodeId, Op};

    let all = cases();
    assert_eq!(
        all.len(),
        17,
        "the activation set changed: update the census"
    );
    let mut unfused: Vec<&str> = Vec::new();
    for case in &all {
        let x = Tensor::from_f32(
            vec![0.1; 2 * 6 * 6],
            Shape::from_dims(&[1, 2, 6, 6]),
            &fuel_tensor::Device::cpu(),
        )
        .unwrap();
        let w = x
            .const_f32_like(vec![0.2; 3 * 2 * 3 * 3], Shape::from_dims(&[3, 2, 3, 3]))
            .unwrap();
        let conv = x.conv2d(&w, None, (1, 1), (1, 1), 1).unwrap();
        let out = (case.recipe)(&conv);
        let handle = out.graph_tensor();
        let graph = handle.graph();
        let mut g = graph.write().unwrap();
        // Realize reads a root through a consumer; the arms reconverge on it.
        let (shape, dtype) = {
            let n = g.node(handle.id());
            (n.shape.clone(), n.dtype)
        };
        let sink = g.push(fuel_graph::Node {
            op: Op::Copy {
                target: fuel_ir::DeviceLocation::Cpu,
            },
            inputs: vec![handle.id()],
            shape,
            dtype,
        });
        let leaves = [x.graph_tensor().id(), w.graph_tensor().id()];
        let opts = PlanOptions::new()
            .without_cost_population()
            .with_pinned_device(fuel_ir::DeviceLocation::Cpu);
        let bindings = fuel_dispatch::dispatch::global_bindings();
        optimize_graph_with_runtime_fusion(&mut g, &[sink], &bindings, &opts)
            .unwrap_or_else(|e| panic!("{}: optimize: {e}", case.name));
        let fused = (0..g.len()).any(|i| {
            let node = g.node(NodeId(i));
            matches!(node.op, Op::Fused(id, _) if id != FusedOps::CONV2D)
                && node.inputs.starts_with(&leaves)
        });
        if !fused {
            unfused.push(case.name);
        }
    }
    assert!(
        unfused.is_empty(),
        "{} of {} forms have no fused conv + epilogue node: {unfused:?}",
        unfused.len(),
        all.len()
    );
}

/// The fused node itself, before any kernel for it exists: built from the extracted
/// region and realized (the optimizer lowers a fused op with no kernel to its recipe),
/// it gives the same values as the unfused graph, for all 17 forms.
#[test]
fn the_epilogue_node_realizes_to_the_unfused_values() {
    use fuel_graph::registry::conv2d_epilogue::{build_node, extract_epilogue};

    let all = cases();
    assert_eq!(
        all.len(),
        17,
        "the activation set changed: update the census"
    );
    for case in &all {
        // Two independent graphs: sharing one conv would give it a second consumer,
        // which the extractor rightly declines.
        let build = || {
            let data: Vec<f32> = (0..2 * 6 * 6).map(|i| (i as f32 - 36.0) * 0.05).collect();
            let x = Tensor::from_f32(
                data,
                Shape::from_dims(&[1, 2, 6, 6]),
                &fuel_tensor::Device::cpu(),
            )
            .unwrap();
            let weights: Vec<f32> = (0..54).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
            let w = x
                .const_f32_like(weights, Shape::from_dims(&[3, 2, 3, 3]))
                .unwrap();
            (case.recipe)(&x.conv2d(&w, None, (1, 1), (1, 1), 1).unwrap())
        };
        let want = build().realize_f32();
        let again = build();
        let handle = again.graph_tensor();
        let node = {
            let graph = handle.graph();
            let mut g = graph.write().unwrap();
            let found = extract_epilogue(&g, handle.id())
                .unwrap_or_else(|| panic!("{}: no epilogue", case.name));
            build_node(&mut g, handle.id(), &found)
                .unwrap_or_else(|| panic!("{}: no node", case.name))
        };
        let got = fuel_tensor::pipelined_bridge::realize_one_as::<f32>(
            handle.graph(),
            node,
            &fuel_tensor::Device::cpu(),
        )
        .unwrap_or_else(|e| panic!("{}: realize: {e}", case.name));
        assert_eq!(got.len(), want.len(), "{}: length", case.name);
        for (g, wnt) in got.iter().zip(&want) {
            assert!(close(*g, *wnt as f64), "{}: got {g}, want {wnt}", case.name);
        }
    }
}

/// A conv over data that reaches both signs; `bias` shifts it when asked.
fn conv_output(bias: bool) -> Tensor {
    let data: Vec<f32> = (0..2 * 40 * 40)
        .map(|i| (i as f32 - 1600.0) * 0.003)
        .collect();
    let x = Tensor::from_f32(
        data,
        Shape::from_dims(&[1, 2, 40, 40]),
        &fuel_tensor::Device::cpu(),
    )
    .unwrap();
    let weights: Vec<f32> = (0..54).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let w = x
        .const_f32_like(weights, Shape::from_dims(&[3, 2, 3, 3]))
        .unwrap();
    let b = bias.then(|| {
        x.const_f32_like(vec![0.25, -0.5, 0.75], Shape::from_dims(&[3]))
            .unwrap()
    });
    x.conv2d(&w, b.as_ref(), (1, 1), (1, 1), 1).unwrap()
}

/// Realize `build()` through the fused node (its CPU kernel, not the lowering).
fn realize_fused(build: &dyn Fn() -> Tensor) -> Vec<f32> {
    use fuel_graph::registry::conv2d_epilogue::{build_node, extract_epilogue};
    let t = build();
    let handle = t.graph_tensor();
    let node = {
        let graph = handle.graph();
        let mut g = graph.write().unwrap();
        let found = extract_epilogue(&g, handle.id()).expect("an epilogue");
        build_node(&mut g, handle.id(), &found).expect("a node")
    };
    fuel_tensor::pipelined_bridge::realize_one_as::<f32>(
        handle.graph(),
        node,
        &fuel_tensor::Device::cpu(),
    )
    .expect("realize the fused node")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The CPU kernel runs the recipe with the standalone ops' own per-element functions, so
/// the fused values are BIT-equal to the unfused ones: all 17 forms, with and without a
/// bias, on more elements (4800) than one kernel block.
#[test]
fn the_fused_kernel_is_bit_equal_to_the_unfused_ops() {
    for case in cases() {
        for bias in [false, true] {
            let build = || (case.recipe)(&conv_output(bias));
            let want = build().realize_f32();
            assert_eq!(want.len(), 4800);
            assert_eq!(
                bits(&realize_fused(&build)),
                bits(&want),
                "{} bias={bias}",
                case.name
            );
        }
    }
}

/// Sabotage sibling: the bit comparison sees a different recipe (relu vs relu6 differ
/// only above 6, so the conv is scaled up for this one).
#[test]
fn the_bit_comparison_sees_a_different_recipe() {
    let a = realize_fused(&|| conv_output(false).mul_scalar(40.0).relu());
    let b = conv_output(false)
        .mul_scalar(40.0)
        .clamp(0.0, 6.0)
        .realize_f32();
    assert_ne!(bits(&a), bits(&b));
}

/// A region the node cannot absorb (the conv's bias AND an extra operand: no registered
/// tuple) is offered no arm and still gives its values.
#[test]
fn an_unabsorbed_form_is_left_as_it_is() {
    use fuel_dispatch::PlanOptions;
    use fuel_dispatch::optimize::optimize_graph_with_runtime_fusion;
    use fuel_graph::registry::FusedOps;
    use fuel_graph::{NodeId, Op};

    let build = || {
        let conv = conv_output(true);
        let residual = conv
            .const_f32_like(vec![0.5; 4800], Shape::from_dims(&[1, 3, 40, 40]))
            .unwrap();
        conv.add(&residual).unwrap().relu()
    };
    let t = build();
    let handle = t.graph_tensor();
    let graph = handle.graph();
    let mut g = graph.write().unwrap();
    let (shape, dtype) = {
        let n = g.node(handle.id());
        (n.shape.clone(), n.dtype)
    };
    let sink = g.push(fuel_graph::Node {
        op: Op::Copy {
            target: fuel_ir::DeviceLocation::Cpu,
        },
        inputs: vec![handle.id()],
        shape,
        dtype,
    });
    let opts = PlanOptions::new()
        .without_cost_population()
        .with_pinned_device(fuel_ir::DeviceLocation::Cpu);
    let bindings = fuel_dispatch::dispatch::global_bindings();
    optimize_graph_with_runtime_fusion(&mut g, &[sink], &bindings, &opts).expect("optimize");
    assert!(
        (0..g.len()).all(|i| !matches!(
            g.node(NodeId(i)).op,
            Op::Fused(id, _) if id == FusedOps::CONV2D_EPILOGUE
        )),
        "no arm for a region over the registered arity"
    );
    drop(g);
    assert_eq!(build().realize_f32().len(), 4800);
}
