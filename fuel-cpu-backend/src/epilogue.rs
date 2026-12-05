// SPDX-License-Identifier: MIT OR Apache-2.0
//! The elementwise epilogue of a fused conv (ROADMAP row 172 item 3): an expression over
//! the conv output, rewritten in place block by block. Every step calls the SAME per-element
//! function as the standalone kernel for that op (`chassis::{unary,binary,compare}`, and the
//! affine / clamp / select formulas of `byte_kernels`), so the fused result is the unfused one
//! by construction; each step rounds to the element dtype as a standalone node would.

use crate::byte_storage::CpuStorageBytes;
use crate::chassis::{binary as b, compare as c, unary as u};
use fuel_ir::{Error, Result};

/// Elements evaluated at a time; the only scratch memory is a few blocks of this size.
const BLOCK: usize = 1024;

/// Unary steps (one per standalone unary kernel family).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpiUnary {
    Neg,
    Abs,
    Sqr,
    Sqrt,
    Rsqrt,
    Recip,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
    Sigmoid,
    Silu,
    GeluTanh,
    GeluErf,
    Relu,
    Erf,
    Step,
    Floor,
    Ceil,
    Round,
    Sign,
}

/// Same-dtype binary steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpiBinary {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
}

/// Comparisons (they produce a mask, consumed only by [`EpiExpr::Where`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpiCompare {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// A value-typed node of the epilogue.
#[derive(Debug, Clone, PartialEq)]
pub enum EpiExpr {
    /// The conv output element.
    ConvOut,
    /// The same-shape extra operand at this position.
    Extra(usize),
    Unary(EpiUnary, Box<EpiExpr>),
    Binary(EpiBinary, Box<EpiExpr>, Box<EpiExpr>),
    /// `mul * x + add` (`AddScalar` / `MulScalar`).
    Affine {
        mul: f64,
        add: f64,
        x: Box<EpiExpr>,
    },
    Clamp {
        min: f64,
        max: f64,
        x: Box<EpiExpr>,
    },
    /// `if lhs <cmp> rhs { a } else { b }`.
    Where {
        cmp: EpiCompare,
        lhs: Box<EpiExpr>,
        rhs: Box<EpiExpr>,
        a: Box<EpiExpr>,
        b: Box<EpiExpr>,
    },
}

macro_rules! epilogue_kernel {
    ($name:ident, $eval:ident, $T:ty, $scalar:ty, $affine:expr, $clamp:expr) => {
        fn $eval(e: &EpiExpr, conv: &[$T], extras: &[&[$T]], start: usize) -> Result<Vec<$T>> {
            let n = conv.len();
            let run = |x: &EpiExpr| $eval(x, conv, extras, start);
            Ok(match e {
                EpiExpr::ConvOut => conv.to_vec(),
                EpiExpr::Extra(k) => extras
                    .get(*k)
                    .and_then(|s| s.get(start..start + n))
                    .ok_or_else(|| {
                        Error::Msg(format!(
                            "{}: extra {k} is missing or short",
                            stringify!($name)
                        ))
                        .bt()
                    })?
                    .to_vec(),
                EpiExpr::Unary(op, x) => {
                    let mut v = run(x)?;
                    macro_rules! map {
                        ($m:ident) => {
                            for s in v.iter_mut() {
                                *s = <u::$m as u::UnaryOp<$T>>::apply(*s);
                            }
                        };
                    }
                    match op {
                        EpiUnary::Neg => {
                            map!(Neg);
                        }
                        EpiUnary::Abs => {
                            map!(Abs);
                        }
                        EpiUnary::Sqr => {
                            map!(Sqr);
                        }
                        EpiUnary::Sqrt => {
                            map!(Sqrt);
                        }
                        EpiUnary::Rsqrt => {
                            map!(Rsqrt);
                        }
                        EpiUnary::Recip => {
                            map!(Recip);
                        }
                        EpiUnary::Exp => {
                            map!(Exp);
                        }
                        EpiUnary::Log => {
                            map!(Log);
                        }
                        EpiUnary::Sin => {
                            map!(Sin);
                        }
                        EpiUnary::Cos => {
                            map!(Cos);
                        }
                        EpiUnary::Tanh => {
                            map!(Tanh);
                        }
                        EpiUnary::Sigmoid => {
                            map!(Sigmoid);
                        }
                        EpiUnary::Silu => {
                            map!(Silu);
                        }
                        EpiUnary::GeluTanh => {
                            map!(GeluTanh);
                        }
                        EpiUnary::GeluErf => {
                            map!(GeluErf);
                        }
                        EpiUnary::Relu => {
                            map!(Relu);
                        }
                        EpiUnary::Erf => {
                            map!(Erf);
                        }
                        EpiUnary::Step => {
                            map!(Step);
                        }
                        EpiUnary::Floor => {
                            map!(Floor);
                        }
                        EpiUnary::Ceil => {
                            map!(Ceil);
                        }
                        EpiUnary::Round => {
                            map!(Round);
                        }
                        EpiUnary::Sign => {
                            map!(Sign);
                        }
                    }
                    v
                }
                EpiExpr::Binary(op, l, r) => {
                    let mut v = run(l)?;
                    let w = run(r)?;
                    macro_rules! zip {
                        ($m:ident) => {
                            for (s, &t) in v.iter_mut().zip(&w) {
                                *s = <b::$m as b::BinaryOp<$T>>::apply(*s, t);
                            }
                        };
                    }
                    match op {
                        EpiBinary::Add => {
                            zip!(Add);
                        }
                        EpiBinary::Sub => {
                            zip!(Sub);
                        }
                        EpiBinary::Mul => {
                            zip!(Mul);
                        }
                        EpiBinary::Div => {
                            zip!(Div);
                        }
                        EpiBinary::Maximum => {
                            zip!(Maximum);
                        }
                        EpiBinary::Minimum => {
                            zip!(Minimum);
                        }
                    }
                    v
                }
                EpiExpr::Affine { mul, add, x } => {
                    let mut v = run(x)?;
                    let (m, a) = (*mul as $scalar, *add as $scalar);
                    for s in v.iter_mut() {
                        *s = $affine(*s, m, a);
                    }
                    v
                }
                EpiExpr::Clamp { min, max, x } => {
                    let (lo, hi) = (*min as $scalar, *max as $scalar);
                    // `partial_cmp` so a NaN bound is declined too (`clamp` would panic).
                    if !matches!(
                        lo.partial_cmp(&hi),
                        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    ) {
                        return Err(Error::Msg(format!(
                            "{}: clamp bounds min ({lo}) and max ({hi}) are not ordered",
                            stringify!($name),
                        ))
                        .bt());
                    }
                    let mut v = run(x)?;
                    for s in v.iter_mut() {
                        *s = $clamp(*s, lo, hi);
                    }
                    v
                }
                EpiExpr::Where {
                    cmp,
                    lhs,
                    rhs,
                    a,
                    b,
                } => {
                    let (l, r) = (run(lhs)?, run(rhs)?);
                    let (mut x, y) = (run(a)?, run(b)?);
                    macro_rules! select {
                        ($m:ident) => {
                            for i in 0..x.len() {
                                if <c::$m as c::CompareOp<$T>>::apply(l[i], r[i]) == 0 {
                                    x[i] = y[i];
                                }
                            }
                        };
                    }
                    match cmp {
                        EpiCompare::Eq => {
                            select!(Eq);
                        }
                        EpiCompare::Ne => {
                            select!(Ne);
                        }
                        EpiCompare::Lt => {
                            select!(Lt);
                        }
                        EpiCompare::Le => {
                            select!(Le);
                        }
                        EpiCompare::Gt => {
                            select!(Gt);
                        }
                        EpiCompare::Ge => {
                            select!(Ge);
                        }
                    }
                    x
                }
            })
        }

        /// Rewrite `out` (holding the conv output) with `expr`; every extra has `out`'s
        /// element count.
        pub fn $name(
            expr: &EpiExpr,
            extras: &[&CpuStorageBytes],
            out: &mut CpuStorageBytes,
        ) -> Result<()> {
            let extras: Vec<&[$T]> = extras
                .iter()
                .map(|e| e.as_slice::<$T>())
                .collect::<Result<_>>()?;
            let view: &mut [$T] = out.as_slice_mut()?;
            if let Some(e) = extras.iter().find(|e| e.len() != view.len()) {
                return Err(Error::Msg(format!(
                    "{}: extra has {} elements, output has {}",
                    stringify!($name),
                    e.len(),
                    view.len(),
                ))
                .bt());
            }
            for (k, block) in view.chunks_mut(BLOCK).enumerate() {
                let result = $eval(expr, block, &extras, k * BLOCK)?;
                block.copy_from_slice(&result);
            }
            Ok(())
        }
    };
}

epilogue_kernel!(
    epilogue_f32,
    eval_f32,
    f32,
    f32,
    |x: f32, m: f32, a: f32| m * x + a,
    |x: f32, lo: f32, hi: f32| x.clamp(lo, hi)
);
epilogue_kernel!(
    epilogue_f64,
    eval_f64,
    f64,
    f64,
    |x: f64, m: f64, a: f64| m * x + a,
    |x: f64, lo: f64, hi: f64| x.clamp(lo, hi)
);
epilogue_kernel!(
    epilogue_bf16,
    eval_bf16,
    half::bf16,
    f32,
    |x: half::bf16, m: f32, a: f32| half::bf16::from_f32(m * x.to_f32() + a),
    |x: half::bf16, lo: f32, hi: f32| half::bf16::from_f32(x.to_f32().clamp(lo, hi))
);
epilogue_kernel!(
    epilogue_f16,
    eval_f16,
    half::f16,
    f32,
    |x: half::f16, m: f32, a: f32| half::f16::from_f32(m * x.to_f32() + a),
    |x: half::f16, lo: f32, hi: f32| half::f16::from_f32(x.to_f32().clamp(lo, hi))
);
