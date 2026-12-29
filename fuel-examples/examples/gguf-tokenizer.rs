// SPDX-License-Identifier: MIT OR Apache-2.0
use fuel_examples::tokenizer_ext::TokenizerExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use fuel::quantized::gguf_file;
use fuel::quantized::tokenizer::TokenizerFromGguf;
use fuel_hub::{Repo, RepoType, api::sync::Api};
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
struct Args {
    /// Path to the GGUF file that stores the tokenizer metadata.
    #[arg(long)]
    model: String,
    /// Optional revision (branch/tag/commit) when pulling from the Hugging Face Hub.
    #[arg(long)]
    revision: Option<String>,
    /// Text prompt to tokenize with the GGUF tokenizer.
    #[arg(long, default_value = "Hello Fuel!")]
    prompt: String,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let gguf_path = resolve_model_path(&args.model, args.revision.clone())
        .with_context(|| format!("failed to locate GGUF file {}", args.model))?;

    let content = gguf_file::Content::open(&gguf_path).context("failed to load GGUF metadata")?;

    // Build the tokenizer directly from the GGUF metadata (tokens, merges, and post-processing).
    let tokenizer =
        Tokenizer::from_gguf(&content).context("failed to initialize tokenizer from GGUF")?;

    let encoding = tokenizer
        .encode_one(args.prompt.clone(), true)
        .map_err(anyhow::Error::msg)
        .context("failed to tokenize prompt")?;

    println!("Prompt: {}", args.prompt);
    println!("Source: {}", gguf_path.display());
    println!("Token ids: {:?}", encoding.ids());
    println!(
        "Tokens: {:?}",
        encoding
            .ids()
            .iter()
            .map(|&id| tokenizer.id_to_token(id).unwrap_or_default())
            .collect::<Vec<_>>()
    );
    println!(
        "Special tokens mask: {:?}",
        encoding
            .ids()
            .iter()
            .map(|&id| u32::from(tokenizer.is_special(id)))
            .collect::<Vec<_>>()
    );

    let decoded = tokenizer
        .decode_ids(encoding.ids(), true)
        .map_err(anyhow::Error::msg)
        .context("failed to decode tokens")?;

    println!("Decoded (special tokens stripped): {decoded}");

    Ok(())
}

fn resolve_model_path(model: &str, revision: Option<String>) -> Result<PathBuf> {
    // Local path: use as-is if it exists.
    let candidate = Path::new(model);
    if candidate.exists() {
        return Ok(candidate.to_path_buf());
    }

    // Hugging Face Hub: accept strings like `author/repo/weights.gguf` or
    // `author/repo/subdir/weights.gguf`. An optional `revision` can be provided.
    let trimmed = model
        .trim_start_matches("hf://")
        .trim_start_matches("https://huggingface.co/")
        .trim_start_matches("huggingface.co/");
    let parts: Vec<_> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() < 3 {
        anyhow::bail!(
            "model must be a local file or an HF path like `author/repo/file.gguf`, got `{model}`"
        );
    }

    let repo_id = format!("{}/{}", parts[0], parts[1]);
    let filename = parts[2..].join("/");

    let api = Api::new()?;
    let repo = Repo::with_revision(
        repo_id,
        RepoType::Model,
        revision.unwrap_or_else(|| "main".to_string()),
    );
    let path = api.repo(repo).get(&filename)?;
    Ok(path)
}
