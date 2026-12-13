# Laguna expert stacks without an owned copy (row 181, step 1)

2026-12-13. Built as described, checked on tiny files only; the real-weight memory figure in
"Check" is not measured yet.

## Problem

`LagunaModel::from_gguf` reads each `[experts, out, input]` tensor into a `Vec<u8>`
(`MmapedContent::read_at`) and `LagunaStackedWeight::from_bytes` collects it into an
`Arc<[u32]>`. The `Vec` is dropped; the `Arc` stays for the life of the model. That is private
memory, so Laguna S 2.1 Q4_K_M (89.4 GiB of weights, from the GGUF header; not downloaded or
run) cannot load on a 63 GiB host. A decode step reads only the selected experts' blocks, so a
file mapping would let the OS keep the hot experts resident and drop the rest.

## Shape

1. `fuel-backend-contract`: `SharedHostArray` gains a variant over a byte owner the caller
   supplies, `Words(Arc<dyn HostWords>)` with `trait HostWords: Send + Sync { fn words(&self) -> &[u32]; }`.
   An `Arc<[u32]>` stays the `U32` variant. The CPU device reads it in place through the
   existing `storage_from_shared_host_dyn`; other devices copy, as now. The enum is
   `#[non_exhaustive]`, so the variant is not a breaking change.
2. `fuel-loaders`: a `MappedWords` (shard `Arc<Mmap>`, offset, word count) implementing
   `HostWords`. It refuses a range that is not 4-byte aligned or not a whole number of words;
   the caller then reads an owned copy, as today.
3. `fuel-transformers`: `LagunaStackedWeight::words` becomes a `SharedHostArray` (`U32` or
   `Words`), with a `words()` accessor. **Breaking:** public field.

## Costs and limits

- A mapped file that is truncated or rewritten while the model is loaded faults the process.
  `MmapedContent` already carries that contract for its header and tensor reads.
- First touch of an expert is a page fault and a disk read. S on this box will page; the gain is
  that it runs, not that it is fast.
- Only quantized stacks borrow. BF16 expert layers (40 to 47 of S, from the header) need stacks
  of their own first (step 2).
- The CPU path only. A GPU placement uploads the bytes and holds them on the card.

## Check

- A tiny GGUF written by the tests: the loaded stack's words point into the mapping (address
  inside the shard), and logits equal the owned-copy load.
- Real weights: peak private bytes of loading XS Q4_K_M before and after.
