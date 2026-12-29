// SPDX-License-Identifier: MIT OR Apache-2.0
//! One-input `encode` and `decode` on a [`Tokenizer`], with its default options.

use tokenizers::{DecodeOptions, EncodeOptions, Encoding, Inputs, Result, Tokenizer};

pub trait TokenizerExt {
    /// Encodes one text, or one pair of texts.
    fn encode_one(&self, input: impl Into<Inputs>, add_special_tokens: bool) -> Result<Encoding>;

    /// Like [`Self::encode_one`] with special tokens, ignoring any padding or
    /// truncation the tokenizer file sets.
    fn encode_unpadded(&self, input: impl Into<Inputs>) -> Result<Encoding>;

    /// Encodes one input with the given options. A batch of any other size than
    /// one is an error.
    fn encode_with(&self, input: impl Into<Inputs>, options: &EncodeOptions) -> Result<Encoding>;

    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String>;

    /// Whether decoding drops `id` as a special token. `false` for an id the
    /// tokenizer does not have.
    fn is_special(&self, id: u32) -> bool;
}

/// The attention mask of `encoding`, all ones when nothing was padded.
pub fn attention_mask(encoding: &Encoding) -> Vec<u32> {
    match encoding.attention_mask() {
        Some(mask) => mask.iter().map(|&m| u32::from(m)).collect(),
        None => vec![1; encoding.len()],
    }
}

impl TokenizerExt for Tokenizer {
    fn encode_one(&self, input: impl Into<Inputs>, add_special_tokens: bool) -> Result<Encoding> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
        self.encode_with(input, &options)
    }

    fn encode_unpadded(&self, input: impl Into<Inputs>) -> Result<Encoding> {
        let options = EncodeOptions::default()
            .without_padding()
            .without_truncation();
        self.encode_with(input, &options)
    }

    fn encode_with(&self, input: impl Into<Inputs>, options: &EncodeOptions) -> Result<Encoding> {
        let mut encodings = self.encode(input, options).wait()?;
        match (encodings.pop(), encodings.is_empty()) {
            (Some(encoding), true) => Ok(encoding),
            _ => Err("expected exactly one input".into()),
        }
    }

    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        self.decode(ids, &options)
    }

    fn is_special(&self, id: u32) -> bool {
        self.id_to_token(id).is_some()
            && self
                .decode_tokens(&[id], &DecodeOptions::default())
                .is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Tokenizer {
        tokenizers::from_str(
            r#"{"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[{"id":1,"content":"<s>","single_word":false,"lstrip":false,
            "rstrip":false,"normalized":false,"special":true}],
            "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"a":0,"<s>":1},"unk_token":"a"}}"#,
        )
        .unwrap()
    }

    #[test]
    fn only_a_known_special_id_is_special() {
        let t = tokenizer();
        assert!(t.is_special(1));
        assert!(!t.is_special(0));
        assert!(!t.is_special(u32::MAX));
    }

    #[test]
    fn a_batch_of_two_is_an_error() {
        let t = tokenizer();
        assert_eq!(t.encode_one("a", false).unwrap().len(), 1);
        assert!(t.encode_one(vec!["a", "a"], false).is_err());
    }
}
