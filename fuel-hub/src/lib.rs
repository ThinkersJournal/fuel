// SPDX-License-Identifier: MIT OR Apache-2.0
//! Blocking Hub file fetches for Fuel, over `hf-hub` 1.x.
//!
//! `hf-hub` 1.0 split a repo id into `(owner, name)` and moved the revision
//! onto each download call. Fuel's loaders and examples all want the same
//! thing: "give me the local path of file F of repo R at revision V, using the
//! standard Hugging Face cache". This crate is that one function, behind the
//! small [`Api`] / [`Repo`] surface those call sites already use, so the
//! `hf-hub` types do not leak into Fuel's own public API.
//!
//! The cache is `hf-hub`'s own (`HF_HUB_CACHE`, else `HF_HOME/hub`), the
//! standard `models--owner--name/snapshots/<sha>` layout.

use std::fmt;
use std::path::PathBuf;

use hf_hub::repository::RepoTreeEntry;
use hf_hub::{HFClient, HFClientSync};

/// Kind of Hub repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepoType {
    Model,
    Dataset,
    Space,
}

/// A repository id plus kind plus revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repo {
    id: String,
    kind: RepoType,
    revision: String,
}

impl Repo {
    /// `main` revision of `id`.
    pub fn new(id: String, kind: RepoType) -> Self {
        Self::with_revision(id, kind, "main".to_string())
    }
    /// A model repo at `main`.
    pub fn model(id: String) -> Self {
        Self::new(id, RepoType::Model)
    }
    /// A repo at an explicit branch, tag or commit.
    pub fn with_revision(id: String, kind: RepoType, revision: String) -> Self {
        Self { id, kind, revision }
    }
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn revision(&self) -> &str {
        &self.revision
    }
}

/// Error from a Hub fetch.
#[derive(Debug)]
pub struct ApiError(String);

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ApiError {}

fn err(e: impl fmt::Display) -> ApiError {
    ApiError(e.to_string())
}

/// Hub client (blocking).
#[derive(Clone)]
pub struct Api {
    client: HFClientSync,
}

impl fmt::Debug for Api {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Api").finish()
    }
}

impl Api {
    /// Client configured from the environment (token, endpoint, cache dir).
    pub fn new() -> Result<Self, ApiError> {
        Ok(Self {
            client: HFClientSync::new().map_err(err)?,
        })
    }

    /// Client using `cache_dir` as the Hub cache root.
    pub fn with_cache_dir(cache_dir: impl Into<PathBuf>) -> Result<Self, ApiError> {
        let inner = HFClient::builder()
            .cache_dir(cache_dir)
            .build()
            .map_err(err)?;
        Ok(Self {
            client: HFClientSync::from_inner(inner).map_err(err)?,
        })
    }

    /// A model repo at `main`.
    pub fn model(&self, id: String) -> ApiRepo {
        self.repo(Repo::model(id))
    }

    /// A dataset repo at `main`.
    pub fn dataset(&self, id: String) -> ApiRepo {
        self.repo(Repo::new(id, RepoType::Dataset))
    }

    /// The given repo.
    pub fn repo(&self, repo: Repo) -> ApiRepo {
        ApiRepo {
            client: self.client.clone(),
            repo,
        }
    }
}

/// One repo on the Hub.
#[derive(Clone)]
pub struct ApiRepo {
    client: HFClientSync,
    repo: Repo,
}

impl fmt::Debug for ApiRepo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiRepo").field("repo", &self.repo).finish()
    }
}

/// `"owner/name"` -> `(owner, name)`; a bare `"gpt2"` has an empty owner.
fn split(id: &str) -> (&str, &str) {
    id.split_once('/').unwrap_or(("", id))
}

impl ApiRepo {
    /// Local path of `filename`, downloading it into the cache if absent.
    pub fn get(&self, filename: &str) -> Result<PathBuf, ApiError> {
        let (owner, name) = split(&self.repo.id);
        let rev = self.repo.revision.clone();
        match self.repo.kind {
            RepoType::Model => self
                .client
                .model(owner, name)
                .download_file()
                .filename(filename)
                .revision(rev)
                .send(),
            RepoType::Dataset => self
                .client
                .dataset(owner, name)
                .download_file()
                .filename(filename)
                .revision(rev)
                .send(),
            RepoType::Space => self
                .client
                .space(owner, name)
                .download_file()
                .filename(filename)
                .revision(rev)
                .send(),
        }
        .map_err(err)
    }

    /// Repo-relative paths of every file at this repo's revision.
    pub fn list_files(&self) -> Result<Vec<String>, ApiError> {
        let (owner, name) = split(&self.repo.id);
        let rev = self.repo.revision.clone();
        macro_rules! tree {
            ($h:expr) => {
                $h.list_tree().revision(rev).recursive(true).send()
            };
        }
        let entries = match self.repo.kind {
            RepoType::Model => tree!(self.client.model(owner, name)),
            RepoType::Dataset => tree!(self.client.dataset(owner, name)),
            RepoType::Space => tree!(self.client.space(owner, name)),
        }
        .map_err(err)?;
        Ok(entries
            .into_iter()
            .filter_map(|e| match e {
                RepoTreeEntry::File { path, .. } => Some(path),
                _ => None,
            })
            .collect())
    }

    /// The repo this handle points at.
    pub fn repo(&self) -> &Repo {
        &self.repo
    }
}

/// The `Api::new()` / `Repo` surface under the module path the old call sites used.
pub mod api {
    pub mod sync {
        pub use crate::{Api, ApiError, ApiRepo};
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_owner_and_name() {
        assert_eq!(split("openai-community/gpt2"), ("openai-community", "gpt2"));
        assert_eq!(split("gpt2"), ("", "gpt2"));
    }

    #[test]
    fn repo_defaults_to_main() {
        assert_eq!(Repo::model("a/b".into()).revision(), "main");
        assert_eq!(
            Repo::with_revision("a/b".into(), RepoType::Dataset, "v1".into()).revision(),
            "v1"
        );
    }
}
