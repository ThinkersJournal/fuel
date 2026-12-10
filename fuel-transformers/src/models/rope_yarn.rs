// SPDX-License-Identifier: MIT OR Apache-2.0
//! YaRN rotary frequencies (<https://arxiv.org/abs/2309.00071>), host side.
//!
//! The formula follows `_compute_yarn_parameters` and `yarn_get_mscale` in
//! `src/transformers/modeling_rope_utils.py` of Hugging Face Transformers
//! (Apache License 2.0; credited in `THIRD-PARTY-NOTICES.md`), which is the
//! reference the Laguna model code calls.
//!
//! `rotary_dim` is the number of features of each head that are rotated:
//! `head_dim * partial_rotary_factor`. Pass the tables to
//! `Tensor::rope_partial` with the same `rotary_dim`.

use std::f64::consts::PI;

use fuel_ir::{Error, Result};

/// The `rope_parameters` keys of a `"rope_type": "yarn"` block.
#[derive(Debug, Clone, PartialEq)]
pub struct YarnRopeParams {
    pub rope_theta: f64,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    /// Multiplier on cos and sin. `None` derives it from `factor`.
    pub attention_factor: Option<f64>,
    /// Round the correction range outwards to whole indices (reference
    /// default: `true`).
    pub truncate: bool,
}

/// Inverse frequencies plus the multiplier the reference applies to cos/sin.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeFrequencies {
    pub inv_freq: Vec<f64>,
    pub attention_factor: f64,
}

impl RopeFrequencies {
    /// `(cos, sin)` tables of `seq` positions from `start_pos`, each
    /// `[seq, 2 * inv_freq.len()]` row-major, scaled by `attention_factor`.
    pub fn tables(&self, start_pos: usize, seq: usize) -> (Vec<f32>, Vec<f32>) {
        let dim = 2 * self.inv_freq.len();
        let (mut cos, mut sin) =
            fuel_graph::build_rope_tables_with_inv_freq(&self.inv_freq, start_pos, seq, dim);
        let scale = self.attention_factor as f32;
        for v in cos.iter_mut().chain(sin.iter_mut()) {
            *v *= scale;
        }
        (cos, sin)
    }
}

/// YaRN inverse frequencies for `rotary_dim` rotated features.
pub fn yarn_rope_frequencies(p: &YarnRopeParams, rotary_dim: usize) -> Result<RopeFrequencies> {
    let bad = |what: String| Err(Error::Msg(format!("yarn_rope_frequencies: {what}")));
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return bad(format!(
            "rotary_dim ({rotary_dim}) must be even and non-zero"
        ));
    }
    if !(p.rope_theta.is_finite() && p.rope_theta > 1.0) {
        return bad(format!("rope_theta ({}) must be above 1", p.rope_theta));
    }
    for (name, v) in [
        ("factor", p.factor),
        ("beta_fast", p.beta_fast),
        ("beta_slow", p.beta_slow),
    ] {
        if !(v.is_finite() && v > 0.0) {
            return bad(format!("{name} ({v}) must be positive"));
        }
    }
    if p.original_max_position_embeddings == 0 {
        return bad("original_max_position_embeddings must be non-zero".into());
    }

    let dim = rotary_dim as f64;
    let orig = p.original_max_position_embeddings as f64;
    // The (fractional) pair index whose wavelength fits `rotations` times
    // into the original context length.
    let correction_index =
        |rotations: f64| dim * (orig / (rotations * 2.0 * PI)).ln() / (2.0 * p.rope_theta.ln());
    let mut low = correction_index(p.beta_fast);
    let mut high = correction_index(p.beta_slow);
    if p.truncate {
        low = low.floor();
        high = high.ceil();
    }
    low = low.max(0.0);
    high = high.min(dim - 1.0);
    if low == high {
        high += 0.001;
    }

    // Below `low` a frequency is left as it is; above `high` it is divided by
    // `factor`; in between the two are blended linearly.
    let inv_freq = (0..rotary_dim / 2)
        .map(|i| {
            let unscaled = p.rope_theta.powf(-((2 * i) as f64) / dim);
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            unscaled / p.factor * ramp + unscaled * (1.0 - ramp)
        })
        .collect();

    let attention_factor = p.attention_factor.unwrap_or_else(|| {
        if p.factor <= 1.0 {
            1.0
        } else {
            0.1 * p.factor.ln() + 1.0
        }
    });
    Ok(RopeFrequencies {
        inv_freq,
        attention_factor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rope_parameters.full_attention` of `poolside/Laguna-XS-2.1`.
    fn laguna() -> YarnRopeParams {
        YarnRopeParams {
            rope_theta: 500_000.0,
            factor: 32.0,
            original_max_position_embeddings: 8192,
            beta_fast: 64.0,
            beta_slow: 1.0,
            attention_factor: Some(1.346_573_590_279_972_7),
            truncate: true,
        }
    }

    // Output of `ROPE_INIT_FUNCTIONS["yarn"]` from transformers 5.27.0 with
    // torch 2.15.0 (CPU), head_dim 128, partial_rotary_factor 0.5. The
    // reference computes in f32.
    #[rustfmt::skip]
    const LAGUNA_INV_FREQ: [f64; 32] = [
        1.0, 0.6636012793, 0.4403666258, 0.2922278345, 0.1939227581, 0.1286873817,
        0.08539710194, 0.05666961893, 0.03429413214, 0.02055985294, 0.01218509767,
        0.007118217647, 0.004081406165, 0.002282226924, 0.00123166258, 0.0006296489155,
        0.0002932885836, 0.0001119769659, 1.946163866e-05, 1.291476747e-05,
        8.570255886e-06, 5.68723226e-06, 3.774054449e-06, 2.504467147e-06,
        1.661967417e-06, 1.10288363e-06, 7.31874934e-07, 4.856731266e-07,
        3.222932889e-07, 2.138742303e-07, 1.419272024e-07, 9.41830649e-08,
    ];

    // Same run with `truncate: false`: indices 8..=17 are the ones that move.
    #[rustfmt::skip]
    const NO_TRUNCATE_8_TO_17: [f64; 10] = [
        0.03527209908, 0.02102285437, 0.01236892957, 0.007158310618, 0.004053663928,
        0.002227751538, 0.001171579468, 0.0005738957552, 0.0002457513183, 7.343728066e-05,
    ];

    // f32 rounding in the reference's power and ramp arithmetic.
    const REL_TOL: f64 = 5e-6;

    fn assert_close(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                ((g - w) / w).abs() < REL_TOL,
                "index {i}: got {g:e}, reference {w:e}"
            );
        }
    }

    #[test]
    fn laguna_full_attention_matches_the_reference() {
        let f = yarn_rope_frequencies(&laguna(), 64).unwrap();
        assert_close(&f.inv_freq, &LAGUNA_INV_FREQ);
        assert_eq!(f.attention_factor, 1.346_573_590_279_972_7);
    }

    #[test]
    fn truncate_false_matches_the_reference_and_differs_from_true() {
        let p = YarnRopeParams {
            truncate: false,
            ..laguna()
        };
        let f = yarn_rope_frequencies(&p, 64).unwrap();
        assert_close(&f.inv_freq[8..18], &NO_TRUNCATE_8_TO_17);
        // The tolerance separates the two modes at every moved index.
        for (a, b) in f.inv_freq[8..18].iter().zip(&LAGUNA_INV_FREQ[8..18]) {
            assert!(((a - b) / b).abs() > 100.0 * REL_TOL);
        }
    }

    #[test]
    fn missing_attention_factor_is_derived_from_factor() {
        let p = YarnRopeParams {
            attention_factor: None,
            ..laguna()
        };
        let f = yarn_rope_frequencies(&p, 64).unwrap();
        assert!((f.attention_factor - 1.346_573_590_279_972_7).abs() < 1e-12);
        // factor <= 1 means no scaling.
        let p = YarnRopeParams { factor: 1.0, ..p };
        assert_eq!(yarn_rope_frequencies(&p, 64).unwrap().attention_factor, 1.0);
    }

    #[test]
    fn tables_are_scaled_by_the_attention_factor() {
        let f = RopeFrequencies {
            inv_freq: vec![1.0, 0.5],
            attention_factor: 2.0,
        };
        let (cos, sin) = f.tables(3, 1);
        let want_cos = [3.0_f32.cos(), 1.5_f32.cos(), 3.0_f32.cos(), 1.5_f32.cos()];
        let want_sin = [3.0_f32.sin(), 1.5_f32.sin(), 3.0_f32.sin(), 1.5_f32.sin()];
        for i in 0..4 {
            assert!((cos[i] - 2.0 * want_cos[i]).abs() < 1e-6);
            assert!((sin[i] - 2.0 * want_sin[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn bad_parameters_are_errors_not_panics() {
        let cases: [(&str, YarnRopeParams, usize); 7] = [
            ("odd rotary_dim", laguna(), 63),
            ("zero rotary_dim", laguna(), 0),
            (
                "rope_theta 1",
                YarnRopeParams {
                    rope_theta: 1.0,
                    ..laguna()
                },
                64,
            ),
            (
                "factor 0",
                YarnRopeParams {
                    factor: 0.0,
                    ..laguna()
                },
                64,
            ),
            (
                "original length 0",
                YarnRopeParams {
                    original_max_position_embeddings: 0,
                    ..laguna()
                },
                64,
            ),
            (
                "beta_fast 0",
                YarnRopeParams {
                    beta_fast: 0.0,
                    ..laguna()
                },
                64,
            ),
            (
                "beta_slow NaN",
                YarnRopeParams {
                    beta_slow: f64::NAN,
                    ..laguna()
                },
                64,
            ),
        ];
        for (name, p, dim) in cases {
            let err = yarn_rope_frequencies(&p, dim).expect_err(name);
            assert!(
                err.to_string().contains("yarn_rope_frequencies"),
                "{name}: {err}"
            );
        }
    }
}
