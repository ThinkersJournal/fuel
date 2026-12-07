// SPDX-License-Identifier: MIT OR Apache-2.0
//! Replace a file's contents so a reader sees the old bytes or the new ones.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Write `bytes` to `path` through a staging file beside it, synced to disk
/// before it is renamed over `path`.
///
/// The staging name is unique per call, so concurrent writers, and files that
/// differ only by extension, never share one.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let mut name = path.as_os_str().to_owned();
    name.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = PathBuf::from(name);
    let written = std::fs::File::create(&tmp)
        .and_then(|mut f| {
            f.write_all(bytes)?;
            f.sync_all()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        // The write's own error is the one to report.
        let _ = std::fs::remove_file(&tmp);
        return written;
    }
    // On Unix the rename is durable once the directory is synced. Some
    // filesystems refuse that, after the new bytes are already in place.
    #[cfg(unix)]
    if let Some(dir) = path.parent() {
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        let _ = std::fs::File::open(dir).and_then(|d| d.sync_all());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fuel-atomic-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn replaces_and_leaves_no_temporary() {
        let dir = fresh_dir("replace");
        let path = dir.join("x.json");
        write_atomic(&path, b"old").unwrap();
        write_atomic(&path, b"new").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert_eq!(names(&dir), ["x.json"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn does_not_use_the_extension_swapped_name() {
        let dir = fresh_dir("sibling");
        std::fs::write(dir.join("x.tmp"), b"someone else's").unwrap();
        write_atomic(&dir.join("x.json"), b"new").unwrap();
        assert_eq!(std::fs::read(dir.join("x.tmp")).unwrap(), b"someone else's");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_replace_removes_its_temporary() {
        let dir = fresh_dir("fail");
        // A non-empty directory cannot be replaced by a file.
        let path = dir.join("taken");
        std::fs::create_dir_all(path.join("child")).unwrap();
        assert!(write_atomic(&path, b"new").is_err());
        assert_eq!(names(&dir), ["taken"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
