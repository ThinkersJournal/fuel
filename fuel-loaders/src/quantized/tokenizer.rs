// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::quantized::gguf_file;
use fuel_ir::error::{Context, Error, Result};
use std::collections::HashSet;
use tokenizers::{
    AddedToken, Tokenizer,
    decoders::{DecoderWrapper, byte_level::ByteLevel as ByteLevelDecoder},
    models::bpe::{BPE, Vocab},
    normalizers::{NormalizerWrapper, unicode::NFC},
    pre_tokenizers::{
        PreTokenizerWrapper,
        byte_level::ByteLevel as ByteLevelPre,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
    processors::sequence::Sequence as ProcessorSequence,
    processors::{PostProcessorWrapper, byte_level::ByteLevel as ByteLevelProcessor},
    tokenizer::SplitDelimiterBehavior,
};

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

struct Pipeline {
    normalizer: Option<NormalizerWrapper>,
    pretokenizer: Option<PreTokenizerWrapper>,
    decoder: Option<DecoderWrapper>,
    post_processor: Option<PostProcessorWrapper>,
}

impl Pipeline {
    fn apply(self, tokenizer: &mut Tokenizer) {
        if let Some(norm) = self.normalizer {
            // tokenizers 0.23 made `with_normalizer` fallible (returns a
            // `#[must_use]` Result; 0.22 returned `&mut Self`). The sibling
            // `with_*` setters below still return `&mut Self`, so only this one
            // needs the discard. Preserve the prior "set it, ignore" behavior.
            let _ = tokenizer.with_normalizer(Some(norm));
        }
        if let Some(pt) = self.pretokenizer {
            tokenizer.with_pre_tokenizer(Some(pt));
        }
        if let Some(dec) = self.decoder {
            tokenizer.with_decoder(Some(dec));
        }
        if let Some(pp) = self.post_processor {
            tokenizer.with_post_processor(Some(pp));
        }
    }
}

fn pre_tokenizer_sequence(regex: &str, byte_level: ByteLevelPre) -> Result<PreTokenizerWrapper> {
    let split = Split::new(
        SplitPattern::Regex(regex.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(Error::wrap)?;
    Ok(Sequence::new(vec![split.into(), byte_level.into()]).into())
}

fn pipeline_from_pre(pre: &str) -> Result<Pipeline> {
    const REGEX_QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const REGEX_LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    // `poolside/Laguna-XS-2.1` tokenizer.json: runs of newlines join the text
    // that follows them, then a GPT-style split.
    const REGEX_LAGUNA_NEWLINES: &str = r"(?:\r?\n)+(?!\r?\n)";
    const REGEX_LAGUNA: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    Ok(match pre {
        "laguna" => {
            let split = |regex: &str, behavior| {
                Split::new(SplitPattern::Regex(regex.to_string()), behavior, false)
                    .map_err(Error::wrap)
            };
            Pipeline {
                normalizer: None,
                pretokenizer: Some(
                    Sequence::new(vec![
                        split(
                            REGEX_LAGUNA_NEWLINES,
                            SplitDelimiterBehavior::MergedWithNext,
                        )?
                        .into(),
                        split(REGEX_LAGUNA, SplitDelimiterBehavior::Isolated)?.into(),
                        ByteLevelPre::new(false, true, false).into(),
                    ])
                    .into(),
                ),
                decoder: Some(ByteLevelDecoder::new(true, true, true).into()),
                post_processor: Some(ByteLevelProcessor::new(false, true, false).into()),
            }
        }
        // Matches Qwen2 tokenizer.json settings
        "qwen2" => Pipeline {
            normalizer: Some(NFC.into()),
            pretokenizer: Some(pre_tokenizer_sequence(
                REGEX_QWEN2,
                ByteLevelPre::new(false, false, false),
            )?),
            decoder: Some(ByteLevelDecoder::new(false, false, false).into()),
            post_processor: Some(ByteLevelProcessor::new(false, false, false).into()),
        },
        // Matches Smaug/Llama3 style byte-level BPE
        "smaug-bpe" | "lfm2" | "llama3" => Pipeline {
            normalizer: None,
            pretokenizer: Some(pre_tokenizer_sequence(
                REGEX_LLAMA3,
                ByteLevelPre::new(false, true, false),
            )?),
            decoder: Some(ByteLevelDecoder::new(true, true, true).into()),
            post_processor: Some(ByteLevelProcessor::new(true, false, true).into()),
        },
        // Default GPT-2 style BPE
        _ => Pipeline {
            normalizer: None,
            pretokenizer: Some(ByteLevelPre::default().into()),
            decoder: Some(ByteLevelDecoder::default().into()),
            post_processor: Some(ByteLevelProcessor::default().into()),
        },
    })
}

fn template_processor(
    tokens: &[String],
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
) -> Option<PostProcessorWrapper> {
    if (!add_bos && !add_eos) || tokens.is_empty() {
        return None;
    }

    let bos = bos_id.and_then(|id| tokens.get(id as usize)).cloned();
    let eos = eos_id.and_then(|id| tokens.get(id as usize)).cloned();

    let mut specials = Vec::new();
    if add_bos {
        let bos_id = bos_id?;
        let bos_tok = bos.clone()?;
        specials.push((bos_tok.clone(), bos_id));
    }
    if add_eos {
        let eos_id = eos_id?;
        let eos_tok = eos.clone()?;
        specials.push((eos_tok.clone(), eos_id));
    }

    let mut single = Vec::new();
    if add_bos {
        single.push(bos.clone()?);
    }
    single.push("$0".to_string());
    if add_eos {
        single.push(eos.clone()?);
    }

    let mut pair = Vec::new();
    if add_bos {
        pair.push(format!("{}:0", bos.clone()?));
    }
    pair.push("$A:0".to_string());
    if add_eos {
        pair.push(format!("{}:0", eos.clone()?));
    }
    if add_bos {
        pair.push(format!("{}:1", bos.clone()?));
    }
    pair.push("$B:1".to_string());
    if add_eos {
        pair.push(format!("{}:1", eos.clone()?));
    }

    let proc = tokenizers::processors::template::TemplateProcessing::builder()
        .try_single(single)
        .ok()?
        .try_pair(pair)
        .ok()?
        .special_tokens(specials)
        .build()
        .ok()?;

    Some(PostProcessorWrapper::Template(proc))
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
        let vocab: Vocab = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let merges = merges_from_value(metadata_value(ct, "tokenizer.ggml.merges")?)?;

        let mut builder = BPE::builder().vocab_and_merges(vocab, merges);

        if let Ok(val) = metadata_value(ct, "tokenizer.ggml.unk_token_id") {
            let token_id = gguf_value_to_u32(val)?;
            if let Some(token) = tokens.get(token_id as usize) {
                builder = builder.unk_token(token.clone());
            }
        }

        if let Ok(val) = metadata_value(ct, "tokenizer.ggml.byte_fallback") {
            builder = builder.byte_fallback(val.to_bool()?);
        }

        if let Ok(val) = metadata_value(ct, "tokenizer.ggml.ignore_merges") {
            builder = builder.ignore_merges(val.to_bool()?);
        }

        let bpe = builder.build().map_err(Error::wrap)?;
        let mut tokenizer = Tokenizer::new(bpe);

        let pre = metadata_value(ct, "tokenizer.ggml.pre")
            .and_then(|v| v.to_string())
            .map(|s| s.to_string())
            .unwrap_or_else(|_| "gpt2".to_string());
        let pipeline = pipeline_from_pre(pre.as_str())?;
        let post_processor_base = pipeline.post_processor.clone();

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

        pipeline.apply(&mut tokenizer);

        // Compose existing post-processor with a template-based one if needed
        let template_pp = template_processor(&tokens, bos_id, eos_id, add_bos, add_eos);
        if template_pp.is_some() || post_processor_base.is_some() {
            let mut steps = Vec::new();
            if let Some(pp) = post_processor_base {
                steps.push(pp);
            }
            if let Some(tp) = template_pp {
                steps.push(tp);
            }
            let pp = if steps.len() == 1 {
                steps.pop().unwrap()
            } else {
                ProcessorSequence::new(steps).into()
            };
            tokenizer.with_post_processor(Some(pp));
        }

        // Mark special tokens so decode(skip_special_tokens = true) behaves as expected
        if let Ok(gguf_file::Value::Array(arr)) = metadata_value(ct, "tokenizer.ggml.token_type") {
            let mut specials = Vec::new();
            let mut user_defined = Vec::new();
            for (idx, v) in arr.iter().enumerate() {
                let ty = gguf_value_to_u32(v)?;
                // Aligns with llama_token_type: treat non-normal/non-byte tokens as special.
                let is_special = matches!(ty, 2..=5);
                if is_special && let Some(tok) = tokens.get(idx) {
                    // Laguna's user-defined tokens (`<think>`, `<tool_call>`, ...)
                    // are matched whole but are part of the decoded text.
                    if pre == "laguna" && ty == 4 {
                        user_defined.push(AddedToken::from(tok.clone(), false).normalized(false));
                    } else {
                        specials.push(AddedToken::from(tok.clone(), true));
                    }
                }
            }
            if !user_defined.is_empty() {
                tokenizer.add_tokens(user_defined).map_err(Error::wrap)?;
            }
            if !specials.is_empty() {
                // tokenizers 0.23 takes an owned-item iterator (was `&[AddedToken]`)
                // and now returns a `#[must_use]` Result; 0.22 returned a bare count.
                // Preserve the prior "register, ignore the count" behavior.
                let _ = tokenizer.add_special_tokens(specials);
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
        if !explicit_specials.is_empty() {
            let specials: Vec<_> = explicit_specials
                .into_iter()
                .filter_map(|id| tokens.get(id as usize))
                .map(|tok| AddedToken::from(tok.clone(), true))
                .collect();
            if !specials.is_empty() {
                // tokenizers 0.23 takes an owned-item iterator (was `&[AddedToken]`)
                // and now returns a `#[must_use]` Result; 0.22 returned a bare count.
                // Preserve the prior "register, ignore the count" behavior.
                let _ = tokenizer.add_special_tokens(specials);
            }
        }

        Ok(tokenizer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_file::Value;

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
        t.encode(text, false).unwrap().get_ids().to_vec()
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
        assert_eq!(t.decode(&[5, 6], true).unwrap(), "<think>");
        assert_eq!(t.decode(&[5, 6], false).unwrap(), "<think><end>");
        // Other pre-types treat both as special.
        assert_eq!(tokenizer("qwen2").decode(&[5, 6], true).unwrap(), "");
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
        t.encode(text, add_special).unwrap().get_ids().to_vec()
    }

    fn gold_decode(t: &Tokenizer, ids: &[u32], skip_special: bool) -> String {
        t.decode(ids, skip_special).unwrap()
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
