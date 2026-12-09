// SPDX-License-Identifier: MIT OR Apache-2.0
//! Loading a PEFT LoRA adapter directory (`adapter_config.json` +
//! `adapter_model.safetensors`) as a view of a [`LlamaModel`] (ROADMAP row 152).
//!
//! The view shares the base model's weight `Arc`s and carries a new
//! [`ModelInstanceId`], so a decode plan held for the base is never reused for it.
//! Dropping the view unloads the adapter.
//!
//! Only plain LoRA is implemented. A config that asks for anything else is refused,
//! and so is a tensor that no part of the model takes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use fuel_formats::safetensors::BufferedSafetensors;
use fuel_tensor::decode_shape::ModelInstanceId;
use fuel_tensor::lazy::WeightStorage;
use serde_json::Value;

use crate::{LlamaConfig, LlamaModel};

const CONFIG_FILE: &str = "adapter_config.json";
const WEIGHTS_FILE: &str = "adapter_model.safetensors";
const PREFIX: &str = "base_model.model.";

/// Why a PEFT adapter was not loaded.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PeftError {
    /// A file in the adapter directory could not be read.
    #[error("reading {path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// The I/O error.
        source: std::io::Error,
    },
    /// `adapter_config.json` is not valid, or lacks a required field.
    #[error("adapter_config.json: {0}")]
    Config(String),
    /// The config asks for a feature that is not implemented.
    #[error("adapter_config.json sets `{0}`, which is not implemented")]
    Unsupported(&'static str),
    /// The weights file could not be parsed or decoded.
    #[error("adapter weights: {0}")]
    Weights(String),
    /// A tensor that does not correspond to any LoRA target of this model.
    #[error("tensor `{0}` is not a LoRA matrix of any module of this model")]
    UnknownTensor(String),
    /// One of a module's `lora_A` / `lora_B` is absent.
    #[error("module `{0}` needs both lora_A and lora_B")]
    Unpaired(String),
    /// A tensor's shape does not match the model and the config's rank.
    #[error("tensor `{name}` has shape {got:?}, expected {expected:?}")]
    Shape {
        /// Tensor name.
        name: String,
        /// Shape the model and rank require.
        expected: [usize; 2],
        /// Shape in the file.
        got: Vec<usize>,
    },
    /// The weights file holds no LoRA matrices.
    #[error("the weights file holds no LoRA matrices")]
    Empty,
    /// The model weight already carries an adapter.
    #[error("module `{0}` already carries an adapter; stacking is not implemented")]
    AlreadyAdapted(String),
}

struct Config {
    rank: usize,
    alpha: f32,
}

/// Whether a config value asks for nothing: absent, null, false, or empty.
fn is_unset(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => true,
        Some(Value::Array(a)) => a.is_empty(),
        Some(Value::Object(o)) => o.is_empty(),
        _ => false,
    }
}

fn parse_config(json: &str) -> Result<Config, PeftError> {
    let v: Value = serde_json::from_str(json).map_err(|e| PeftError::Config(e.to_string()))?;
    if v.get("peft_type").and_then(Value::as_str) != Some("LORA") {
        return Err(PeftError::Unsupported("peft_type other than LORA"));
    }
    for key in [
        "use_dora",
        "use_rslora",
        "use_qalora",
        "use_bdlora",
        "rank_pattern",
        "alpha_pattern",
        "modules_to_save",
        "fan_in_fan_out",
        "lora_bias",
        "alora_invocation_tokens",
        "trainable_token_indices",
        "target_parameters",
        "layer_replication",
    ] {
        if !is_unset(v.get(key)) {
            return Err(PeftError::Unsupported(key));
        }
    }
    if !matches!(v.get("bias").and_then(Value::as_str), None | Some("none")) {
        return Err(PeftError::Unsupported("bias"));
    }
    let rank = v
        .get("r")
        .and_then(Value::as_u64)
        .filter(|&r| r > 0)
        .ok_or_else(|| PeftError::Config("`r` must be a positive integer".into()))?;
    let alpha = v
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .ok_or_else(|| PeftError::Config("`lora_alpha` must be a number".into()))?;
    Ok(Config {
        rank: usize::try_from(rank).map_err(|e| PeftError::Config(e.to_string()))?,
        alpha: alpha as f32,
    })
}

/// Every module of the model a LoRA pair may name, with its `(in, out)` features.
fn targets<'a>(
    cfg: &LlamaConfig,
    weights: &'a mut crate::LlamaWeights,
) -> Vec<(String, &'a mut WeightStorage, usize, usize)> {
    let (dim, ffn, vocab) = (cfg.dim, cfg.ffn_dim, cfg.vocab_size);
    let kv = cfg.n_kv_heads * cfg.head_dim;
    let mut out = Vec::new();
    for (i, l) in weights.layers.iter_mut().enumerate() {
        for (module, w, n_in, n_out) in [
            ("self_attn.q_proj", &mut l.attn_q, dim, dim),
            ("self_attn.k_proj", &mut l.attn_k, dim, kv),
            ("self_attn.v_proj", &mut l.attn_v, dim, kv),
            ("self_attn.o_proj", &mut l.attn_o, dim, dim),
            ("mlp.gate_proj", &mut l.ffn_gate, dim, ffn),
            ("mlp.up_proj", &mut l.ffn_up, dim, ffn),
            ("mlp.down_proj", &mut l.ffn_down, ffn, dim),
        ] {
            out.push((format!("model.layers.{i}.{module}"), w, n_in, n_out));
        }
    }
    out.push(("lm_head".to_string(), &mut weights.output, dim, vocab));
    out
}

/// A `rows x cols` tensor of the file, transposed to row-major `cols x rows`.
fn transposed(
    st: &BufferedSafetensors,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Arc<[f32]>, PeftError> {
    use safetensors::Dtype;
    let view = st
        .get(name)
        .map_err(|e| PeftError::Weights(e.to_string()))?;
    if view.shape() != [rows, cols] {
        return Err(PeftError::Shape {
            name: name.to_string(),
            expected: [rows, cols],
            got: view.shape().to_vec(),
        });
    }
    let b = view.data();
    let values: Vec<f32> = match view.dtype() {
        Dtype::F32 => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        Dtype::F16 => b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        Dtype::BF16 => b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect(),
        other => {
            return Err(PeftError::Weights(format!(
                "tensor `{name}` has unsupported dtype {other:?}"
            )));
        }
    };
    Ok((0..cols)
        .flat_map(|c| (0..rows).map(move |r| (r, c)))
        .map(|(r, c)| values[r * cols + c])
        .collect())
}

fn read(path: &Path) -> Result<Vec<u8>, PeftError> {
    std::fs::read(path).map_err(|source| PeftError::Io {
        path: path.display().to_string(),
        source,
    })
}

impl LlamaModel {
    /// A view of this model with the PEFT LoRA adapter in `dir` applied unmerged.
    ///
    /// `self` is unchanged. The view shares its weights and has its own
    /// [`ModelInstanceId`]. The adapter matrices are held as f32.
    ///
    /// # Errors
    /// See [`PeftError`].
    pub fn with_peft_adapter(&self, dir: impl AsRef<Path>) -> Result<LlamaModel, PeftError> {
        let dir = dir.as_ref();
        let json = String::from_utf8(read(&dir.join(CONFIG_FILE))?)
            .map_err(|e| PeftError::Config(e.to_string()))?;
        let config = parse_config(&json)?;
        let st = BufferedSafetensors::new(read(&dir.join(WEIGHTS_FILE))?)
            .map_err(|e| PeftError::Weights(e.to_string()))?;

        // module -> (has lora_A, has lora_B)
        let mut found: BTreeMap<String, (bool, bool)> = BTreeMap::new();
        for (name, _) in st.tensors() {
            let unknown = || PeftError::UnknownTensor(name.clone());
            let rest = name.strip_prefix(PREFIX).ok_or_else(unknown)?;
            if let Some(module) = rest.strip_suffix(".lora_A.weight") {
                found.entry(module.to_string()).or_default().0 = true;
            } else if let Some(module) = rest.strip_suffix(".lora_B.weight") {
                found.entry(module.to_string()).or_default().1 = true;
            } else {
                return Err(unknown());
            }
        }
        if found.is_empty() {
            return Err(PeftError::Empty);
        }

        let mut view = self.clone();
        view.weights.instance = ModelInstanceId::next();
        let mut left: BTreeSet<&String> = found.keys().collect();
        for (module, weight, n_in, n_out) in targets(&self.config, &mut view.weights) {
            let Some(&(has_a, has_b)) = found.get(&module) else {
                continue;
            };
            left.remove(&module);
            if !(has_a && has_b) {
                return Err(PeftError::Unpaired(module));
            }
            if matches!(weight, WeightStorage::WithLoRA { .. }) {
                return Err(PeftError::AlreadyAdapted(module));
            }
            // PEFT stores lora_A as [r, in] and lora_B as [out, r]; `with_lora`
            // takes [in, r] and [r, out].
            let a = transposed(
                &st,
                &format!("{PREFIX}{module}.lora_A.weight"),
                config.rank,
                n_in,
            )?;
            let b = transposed(
                &st,
                &format!("{PREFIX}{module}.lora_B.weight"),
                n_out,
                config.rank,
            )?;
            *weight = weight
                .clone()
                .with_lora(a, b, config.rank, config.alpha, n_in, n_out);
        }
        if let Some(module) = left.first() {
            return Err(PeftError::UnknownTensor(format!("{PREFIX}{module}")));
        }
        Ok(view)
    }
}
