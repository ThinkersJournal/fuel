// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::quantized::gguf_file;
use fuel_ir::error::{Context, Error, Result};
use serde_json::{Value as Json, json};
use std::collections::{BTreeMap, HashSet};
use tokenizers::Tokenizer;

pub trait TokenizerFromGguf: Sized {
    fn from_gguf(ct: &gguf_file::Content) -> Result<Self>;
}

fn metadata_value<'a>(ct: &'a gguf_file::Content, key: &str) -> Result<&'a gguf_file::Value> {
    ct.metadata
        .get(key)
        .with_context(|| format!("missing GGUF metadata key `{key}`"))
}

fn gguf_value_to_u32(v: &gguf_file::Value) -> Result<u32> {
    use gguf_file::Value::*;
    match v {
        U8(v) => Ok(*v as u32),
        I8(v) => Ok(*v as u32),
        U16(v) => Ok(*v as u32),
        I16(v) => Ok(*v as u32),
        U32(v) => Ok(*v),
        I32(v) => Ok(*v as u32),
        U64(v) => Ok(*v as u32),
        I64(v) => Ok(*v as u32),
        _ => fuel_ir::bail!("expected numeric value for token type/id, got {v:?}"),
    }
}

fn value_to_string_array(v: &gguf_file::Value, name: &str) -> Result<Vec<String>> {
    let arr = v
        .to_vec()
        .with_context(|| format!("`{name}` is not an array"))?;
    arr.iter()
        .map(|v| {
            v.to_string()
                .map(|s| s.to_string())
                .with_context(|| format!("`{name}` element is not a string: {v:?}"))
        })
        .collect()
}

fn merges_from_value(v: &gguf_file::Value) -> Result<Vec<(String, String)>> {
    value_to_string_array(v, "tokenizer.ggml.merges")?
        .into_iter()
        .map(|m| {
            m.split_once(' ')
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .ok_or_else(|| Error::msg(format!("invalid merge entry `{m}`")))
        })
        .collect()
}

/// The `tokenizer.json` sections chosen by `tokenizer.ggml.pre`.
struct Pipeline {
    normalizer: Json,
    pre_tokenizer: Json,
    decoder: Json,
    post_processor: Json,
}

fn byte_level(add_prefix_space: bool, trim_offsets: bool, use_regex: bool) -> Json {
    json!({
        "type": "ByteLevel",
        "add_prefix_space": add_prefix_space,
        "trim_offsets": trim_offsets,
        "use_regex": use_regex,
    })
}

fn split(regex: &str, behavior: &str) -> Json {
    json!({
        "type": "Split",
        "pattern": { "Regex": regex },
        "behavior": behavior,
        "invert": false,
    })
}

fn sequence(key: &str, steps: Vec<Json>) -> Json {
    json!({ "type": "Sequence", key: steps })
}

fn pipeline_from_pre(pre: &str) -> Pipeline {
    const REGEX_QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const REGEX_LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    // `poolside/Laguna-XS-2.1` tokenizer.json: runs of newlines join the text
    // that follows them, then a GPT-style split.
    const REGEX_LAGUNA_NEWLINES: &str = r"(?:\r?\n)+(?!\r?\n)";
    const REGEX_LAGUNA: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    let pre_tokenizers = |steps| sequence("pretokenizers", steps);
    match pre {
        "laguna" => Pipeline {
            normalizer: Json::Null,
            pre_tokenizer: pre_tokenizers(vec![
                split(REGEX_LAGUNA_NEWLINES, "MergedWithNext"),
                split(REGEX_LAGUNA, "Isolated"),
                byte_level(false, true, false),
            ]),
            decoder: byte_level(true, true, true),
            post_processor: byte_level(false, true, false),
        },
        // Matches Qwen2 tokenizer.json settings
        "qwen2" => Pipeline {
            normalizer: json!({ "type": "NFC" }),
            pre_tokenizer: pre_tokenizers(vec![
                split(REGEX_QWEN2, "Isolated"),
                byte_level(false, false, false),
            ]),
            decoder: byte_level(false, false, false),
            post_processor: byte_level(false, false, false),
        },
        // Matches Smaug/Llama3 style byte-level BPE
        "smaug-bpe" | "lfm2" | "llama3" => Pipeline {
            normalizer: Json::Null,
            pre_tokenizer: pre_tokenizers(vec![
                split(REGEX_LLAMA3, "Isolated"),
                byte_level(false, true, false),
            ]),
            decoder: byte_level(true, true, true),
            post_processor: byte_level(true, false, true),
        },
        // Default GPT-2 style BPE
        _ => Pipeline {
            normalizer: Json::Null,
            pre_tokenizer: byte_level(true, true, true),
            decoder: byte_level(true, true, true),
            post_processor: byte_level(true, true, true),
        },
    }
}

/// A `TemplateProcessing` post-processor that wraps sequences in BOS and/or EOS.
fn template_processor(
    tokens: &[String],
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
) -> Option<Json> {
    if (!add_bos && !add_eos) || tokens.is_empty() {
        return None;
    }

    let special = |add: bool, id: Option<u32>| -> Option<Option<(String, u32)>> {
        if !add {
            return Some(None);
        }
        let id = id?;
        Some(Some((tokens.get(id as usize)?.clone(), id)))
    };
    let bos = special(add_bos, bos_id)?;
    let eos = special(add_eos, eos_id)?;

    let mut single = Vec::new();
    let mut pair = Vec::new();
    for (sequence, type_id, into_single) in [("A", 0, true), ("B", 1, false)] {
        let mut piece = Vec::new();
        if let Some((tok, _)) = &bos {
            piece.push(json!({ "SpecialToken": { "id": tok, "type_id": type_id } }));
        }
        piece.push(json!({ "Sequence": { "id": sequence, "type_id": type_id } }));
        if let Some((tok, _)) = &eos {
            piece.push(json!({ "SpecialToken": { "id": tok, "type_id": type_id } }));
        }
        if into_single {
            single.extend(piece.iter().cloned());
        }
        pair.extend(piece);
    }

    let special_tokens: serde_json::Map<String, Json> = [bos, eos]
        .into_iter()
        .flatten()
        .map(|(tok, id)| {
            (
                tok.clone(),
                json!({ "id": tok, "ids": [id], "tokens": [tok] }),
            )
        })
        .collect();

    Some(json!({
        "type": "TemplateProcessing",
        "single": single,
        "pair": pair,
        "special_tokens": special_tokens,
    }))
}

impl TokenizerFromGguf for Tokenizer {
    fn from_gguf(ct: &gguf_file::Content) -> Result<Self> {
        let model_kind = metadata_value(ct, "tokenizer.ggml.model")?
            .to_string()?
            .to_lowercase();
        if model_kind != "gpt2" {
            fuel_ir::bail!("unsupported tokenizer model `{model_kind}`");
        }

        let tokens = value_to_string_array(
            metadata_value(ct, "tokenizer.ggml.tokens")?,
            "tokenizer.ggml.tokens",
        )?;
        // A repeated token string keeps its last id.
        let vocab: BTreeMap<&str, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.as_str(), i as u32))
            .collect();
        let merges = merges_from_value(metadata_value(ct, "tokenizer.ggml.merges")?)?;

        let mut unk_token = None;
        if let Ok(val) = metadata_value(ct, "tokenizer.ggml.unk_token_id") {
            unk_token = tokens.get(gguf_value_to_u32(val)? as usize);
        }
        let mut byte_fallback = false;
        if let Ok(val) = metadata_value(ct, "tokenizer.ggml.byte_fallback") {
            byte_fallback = val.to_bool()?;
        }
        let mut ignore_merges = false;
        if let Ok(val) = metadata_value(ct, "tokenizer.ggml.ignore_merges") {
            ignore_merges = val.to_bool()?;
        }

        let pre = metadata_value(ct, "tokenizer.ggml.pre")
            .and_then(|v| v.to_string())
            .map(|s| s.to_string())
            .unwrap_or_else(|_| "gpt2".to_string());
        let pipeline = pipeline_from_pre(pre.as_str());

        let add_bos = metadata_value(ct, "tokenizer.ggml.add_bos_token")
            .and_then(|v| v.to_bool())
            .unwrap_or(false);
        let add_eos = metadata_value(ct, "tokenizer.ggml.add_eos_token")
            .and_then(|v| v.to_bool())
            .unwrap_or(false);
        let bos_id = metadata_value(ct, "tokenizer.ggml.bos_token_id")
            .and_then(gguf_value_to_u32)
            .ok();
        let eos_id = metadata_value(ct, "tokenizer.ggml.eos_token_id")
            .and_then(gguf_value_to_u32)
            .ok();

        // Compose the pre-type's post-processor with a template-based one if needed
        let post_processor = match template_processor(&tokens, bos_id, eos_id, add_bos, add_eos) {
            Some(template) => sequence("processors", vec![pipeline.post_processor, template]),
            None => pipeline.post_processor,
        };

        // Added tokens by id; a special registration of an id wins over a
        // non-special one.
        let mut added: BTreeMap<u32, Json> = BTreeMap::new();
        let mut add = |token: &String, special: bool| {
            if let Some(&id) = vocab.get(token.as_str()) {
                let entry = json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": special,
                });
                if special {
                    added.insert(id, entry);
                } else {
                    added.entry(id).or_insert(entry);
                }
            }
        };

        // Mark special tokens so decode(skip_special_tokens = true) behaves as expected
        if let Ok(gguf_file::Value::Array(arr)) = metadata_value(ct, "tokenizer.ggml.token_type") {
            let mut specials = Vec::new();
            for (idx, v) in arr.iter().enumerate() {
                let ty = gguf_value_to_u32(v)?;
                // Aligns with llama_token_type: treat non-normal/non-byte tokens as special.
                let is_special = matches!(ty, 2..=5);
                if is_special && let Some(tok) = tokens.get(idx) {
                    // Laguna's user-defined tokens (`<think>`, `<tool_call>`, ...)
                    // are matched whole but are part of the decoded text.
                    if pre == "laguna" && ty == 4 {
                        add(tok, false);
                    } else {
                        specials.push(tok);
                    }
                }
            }
            for tok in specials {
                add(tok, true);
            }
        }

        let mut explicit_specials = HashSet::new();
        for key in [
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.pad_token_id",
            "tokenizer.ggml.sep_token_id",
            "tokenizer.ggml.unk_token_id",
        ] {
            if let Ok(val) = metadata_value(ct, key) {
                explicit_specials.insert(gguf_value_to_u32(val)?);
            }
        }
        for tok in explicit_specials
            .into_iter()
            .filter_map(|id| tokens.get(id as usize))
        {
            add(tok, true);
        }

        let document = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added.into_values().collect::<Vec<_>>(),
            "normalizer": pipeline.normalizer,
            "pre_tokenizer": pipeline.pre_tokenizer,
            "post_processor": post_processor,
            "decoder": pipeline.decoder,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": unk_token,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": byte_fallback,
                "ignore_merges": ignore_merges,
                "vocab": vocab,
                "merges": merges,
            },
        });
        tokenizers::from_str(&document.to_string()).map_err(Error::wrap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_file::Value;
    use tokenizers::{DecodeOptions, EncodeOptions};

    /// A byte-level vocabulary with one user-defined and one control token.
    fn tokenizer(pre: &str) -> Tokenizer {
        let strings =
            |v: &[&str]| Value::Array(v.iter().map(|s| Value::String(s.to_string())).collect());
        let metadata = [
            ("tokenizer.ggml.model", Value::String("gpt2".into())),
            ("tokenizer.ggml.pre", Value::String(pre.into())),
            (
                "tokenizer.ggml.tokens",
                // `Ġ` is a space and `Ċ` a newline in byte-level BPE.
                strings(&["a", "b", "Ġ", "Ċ", "ĠĊ", "<think>", "<end>"]),
            ),
            ("tokenizer.ggml.merges", strings(&["Ġ Ċ"])),
            (
                "tokenizer.ggml.token_type",
                Value::Array([1, 1, 1, 1, 1, 4, 3].map(Value::I32).to_vec()),
            ),
        ];
        let content = gguf_file::Content {
            magic: fuel_formats::gguf::VersionedMagic::GgufV3,
            metadata: metadata
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            tensor_infos: Default::default(),
            unsupported_tensors: Default::default(),
            tensor_data_offset: 0,
        };
        Tokenizer::from_gguf(&content).unwrap()
    }

    fn ids(t: &Tokenizer, text: &str) -> Vec<u32> {
        gold_encode(t, text, false)
    }

    /// A newline run starts a new piece, so the space before it is not joined
    /// to it. The expected ids are what `poolside/Laguna-XS-2.1`'s
    /// tokenizer.json rules give; `qwen2` is the contrast.
    #[test]
    fn laguna_splits_before_a_newline_run() {
        assert_eq!(ids(&tokenizer("laguna"), "a \nb"), [0, 2, 3, 1]);
        assert_eq!(ids(&tokenizer("qwen2"), "a \nb"), [0, 4, 1]);
    }

    #[test]
    fn laguna_user_defined_tokens_survive_skip_special_decoding() {
        let t = tokenizer("laguna");
        assert_eq!(ids(&t, "<think><end>"), [5, 6]);
        assert_eq!(gold_decode(&t, &[5, 6], true), "<think>");
        assert_eq!(gold_decode(&t, &[5, 6], false), "<think><end>");
        // Other pre-types treat both as special.
        assert_eq!(gold_decode(&tokenizer("qwen2"), &[5, 6], true), "");
    }

    /// The GPT-2 byte-to-character table, the alphabet of a byte-level vocabulary.
    fn byte_chars() -> Vec<String> {
        let kept = |b: u32| {
            (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b)
        };
        let mut next = 256;
        (0..256u32)
            .map(|b| {
                let c = if kept(b) {
                    b
                } else {
                    next += 1;
                    next - 1
                };
                char::from_u32(c).unwrap().to_string()
            })
            .collect()
    }

    fn gold_tokenizer(pre: &str, bos: bool, eos: bool) -> Tokenizer {
        let merges = [
            "h e", "l l", "he ll", "hell o", "Ġ w", "o r", "Ġw or", "l d", "Ġwor ld", "1 2",
            "12 3", "Ġ Ġ", "Ċ Ċ", "' m", "Ã ©",
        ];
        let mut tokens = byte_chars();
        for m in merges {
            tokens.push(m.replace(' ', ""));
        }
        let first_special = tokens.len() as i32;
        tokens.extend(["<s>", "</s>", "<think>", "<pad>"].map(String::from));
        let mut types = vec![1i32; first_special as usize];
        types.extend([3, 3, 4, 3]);
        let strings = |v: &[String]| Value::Array(v.iter().cloned().map(Value::String).collect());
        let mut metadata = vec![
            ("tokenizer.ggml.model", Value::String("gpt2".into())),
            ("tokenizer.ggml.tokens", strings(&tokens)),
            ("tokenizer.ggml.merges", strings(&merges.map(String::from))),
            (
                "tokenizer.ggml.token_type",
                Value::Array(types.into_iter().map(Value::I32).collect()),
            ),
            (
                "tokenizer.ggml.bos_token_id",
                Value::U32(first_special as u32),
            ),
            (
                "tokenizer.ggml.eos_token_id",
                Value::U32(first_special as u32 + 1),
            ),
            ("tokenizer.ggml.add_bos_token", Value::Bool(bos)),
            ("tokenizer.ggml.add_eos_token", Value::Bool(eos)),
        ];
        if !pre.is_empty() {
            metadata.push(("tokenizer.ggml.pre", Value::String(pre.into())));
        }
        let content = gguf_file::Content {
            magic: fuel_formats::gguf::VersionedMagic::GgufV3,
            metadata: metadata
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            tensor_infos: Default::default(),
            unsupported_tensors: Default::default(),
            tensor_data_offset: 0,
        };
        Tokenizer::from_gguf(&content).unwrap()
    }

    const GOLD_TEXTS: &[&str] = &[
        "hello world",
        "Hello,  world!\n\nfoo 123456",
        "a \nb",
        "I'm   can't \r\n\r\n x",
        " leading and trailing ",
        "é e\u{301} ü 中 🙂",
        "<s>hello</s> <think> world<pad>",
        "",
    ];

    fn gold_lines() -> Vec<String> {
        let mut out = Vec::new();
        for pre in ["", "qwen2", "llama3", "laguna"] {
            for (bos, eos) in [(false, false), (true, false), (false, true), (true, true)] {
                let t = gold_tokenizer(pre, bos, eos);
                for text in GOLD_TEXTS {
                    for add_special in [false, true] {
                        let ids = gold_encode(&t, text, add_special);
                        out.push(format!(
                            "{pre}|{bos}{eos}|{add_special}|{text:?}|{ids:?}|{:?}|{:?}",
                            gold_decode(&t, &ids, true),
                            gold_decode(&t, &ids, false),
                        ));
                    }
                }
            }
        }
        out
    }

    fn gold_encode(t: &Tokenizer, text: &str, add_special: bool) -> Vec<u32> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special);
        let encodings = t.encode(text, &options).wait().unwrap();
        encodings[0].ids().to_vec()
    }

    fn gold_decode(t: &Tokenizer, ids: &[u32], skip_special: bool) -> String {
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special);
        t.decode(ids, &options).unwrap()
    }

    /// A Laguna user-defined token that is also the EOS id is special.
    #[test]
    fn an_explicit_special_id_overrides_a_user_defined_token() {
        let strings =
            |v: &[&str]| Value::Array(v.iter().map(|s| Value::String(s.to_string())).collect());
        let metadata = [
            ("tokenizer.ggml.model", Value::String("gpt2".into())),
            ("tokenizer.ggml.pre", Value::String("laguna".into())),
            ("tokenizer.ggml.tokens", strings(&["a", "b", "<think>"])),
            ("tokenizer.ggml.merges", strings(&[])),
            (
                "tokenizer.ggml.token_type",
                Value::Array([1, 1, 4].map(Value::I32).to_vec()),
            ),
            ("tokenizer.ggml.eos_token_id", Value::U32(2)),
        ];
        let content = gguf_file::Content {
            magic: fuel_formats::gguf::VersionedMagic::GgufV3,
            metadata: metadata
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            tensor_infos: Default::default(),
            unsupported_tensors: Default::default(),
            tensor_data_offset: 0,
        };
        let t = Tokenizer::from_gguf(&content).unwrap();
        assert_eq!(gold_decode(&t, &[0, 2, 1], true), "ab");
        assert_eq!(gold_decode(&t, &[0, 2, 1], false), "a<think>b");
    }

    /// Ids and decoded text for every pre-tokenizer type and BOS/EOS setting,
    /// recorded from `tokenizers` 0.23.2.
    #[test]
    fn from_gguf_matches_the_recorded_ids_and_text() {
        let recorded: Vec<&str> = include_str!("tokenizer_gold.txt").lines().collect();
        let got = gold_lines();
        assert_eq!(got.len(), recorded.len());
        for (got, want) in got.iter().zip(recorded) {
            assert_eq!(got, want);
        }
    }
}
