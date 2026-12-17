// SPDX-License-Identifier: MIT OR Apache-2.0
//! Which optional device features a SPIR-V module needs, read from its
//! `OpCapability` words, and the typed reason a kernel is unavailable when the
//! device lacks one.

use crate::OptionalFeatureSupport;

const OP_CAPABILITY: u32 = 17;
const CAP_INT16: u32 = 22;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT: u32 = 4434;
const CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
const CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u32 = 5346;

/// The optional features one module needs (the same five as [`OptionalFeatureSupport`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequiredFeatures {
    pub uniform_and_storage_buffer16_bit_access: bool,
    pub shader_buffer_int64_atomics: bool,
    pub shader_int16: bool,
    pub vulkan_memory_model: bool,
    pub vulkan_memory_model_device_scope: bool,
}

impl RequiredFeatures {
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

/// Scan a SPIR-V module's `OpCapability` instructions. A truncated or non-SPIR-V
/// input yields whatever was read before the break (an empty set for non-SPIR-V).
pub fn required_features(spirv: &[u8]) -> RequiredFeatures {
    let mut out = RequiredFeatures::default();
    let words: Vec<u32> = spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words.first() != Some(&0x0723_0203) {
        return out;
    }
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if wc == 0 {
            break;
        }
        // OpCapability instructions precede every other instruction that follows
        // the header, so stop at the first one that is not a capability.
        if op != OP_CAPABILITY {
            if i > 5 {
                break;
            }
        } else if let Some(&cap) = words.get(i + 1) {
            match cap {
                CAP_INT16 => out.shader_int16 = true,
                CAP_INT64_ATOMICS => out.shader_buffer_int64_atomics = true,
                CAP_UNIFORM_AND_STORAGE_BUFFER_16BIT => {
                    out.uniform_and_storage_buffer16_bit_access = true
                }
                CAP_VULKAN_MEMORY_MODEL => out.vulkan_memory_model = true,
                CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE => out.vulkan_memory_model_device_scope = true,
                _ => {}
            }
        }
        i += wc;
    }
    out
}

impl OptionalFeatureSupport {
    /// The first feature `req` needs that this device lacks (device-feature name),
    /// or `None` when every needed feature is present.
    pub fn first_missing(&self, req: &RequiredFeatures) -> Option<&'static str> {
        [
            (
                req.uniform_and_storage_buffer16_bit_access,
                self.uniform_and_storage_buffer16_bit_access,
                "uniformAndStorageBuffer16BitAccess",
            ),
            (
                req.shader_buffer_int64_atomics,
                self.shader_buffer_int64_atomics,
                "shaderBufferInt64Atomics",
            ),
            (req.shader_int16, self.shader_int16, "shaderInt16"),
            (
                req.vulkan_memory_model,
                self.vulkan_memory_model,
                "vulkanMemoryModel",
            ),
            (
                req.vulkan_memory_model_device_scope,
                self.vulkan_memory_model_device_scope,
                "vulkanMemoryModelDeviceScope",
            ),
        ]
        .into_iter()
        .find(|(needed, present, _)| *needed && !*present)
        .map(|(_, _, name)| name)
    }
}

/// The shared (`Workgroup`) memory a module's variables sum to, in bytes: the figure Vulkan
/// checks against `maxComputeSharedMemorySize` (VUID-RuntimeSpirv-Workgroup-06530). Read
/// from the module's own type table, so no hand-kept table can drift. An unknown type
/// counts as 0 and a non-SPIR-V input is 0, so the result is a floor, never an over-count.
pub fn workgroup_shared_bytes(spirv: &[u8]) -> u32 {
    use std::collections::HashMap;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_MATRIX: u32 = 24;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_VARIABLE: u32 = 59;
    const STORAGE_WORKGROUP: u32 = 4;

    /// Size in bytes of type `id`, or 0 for a type this reader does not know.
    fn size_of(id: u32, types: &HashMap<u32, Vec<u32>>, consts: &HashMap<u32, u32>) -> u64 {
        let Some(t) = types.get(&id) else { return 0 };
        match t[0] {
            OP_TYPE_BOOL => 4,
            OP_TYPE_INT | OP_TYPE_FLOAT => u64::from(t.get(1).copied().unwrap_or(0)) / 8,
            OP_TYPE_VECTOR => size_of(t[1], types, consts) * u64::from(t[2]),
            OP_TYPE_MATRIX => size_of(t[1], types, consts) * u64::from(t[2]),
            OP_TYPE_ARRAY => {
                size_of(t[1], types, consts) * u64::from(consts.get(&t[2]).copied().unwrap_or(0))
            }
            OP_TYPE_STRUCT => t[1..].iter().map(|m| size_of(*m, types, consts)).sum(),
            _ => 0,
        }
    }

    let words: Vec<u32> = spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words.first() != Some(&0x0723_0203) {
        return 0;
    }
    // Pass one: the type table (id -> [opcode, operands...]), the 32-bit constants, the pointer
    // types (id -> pointee) and the Workgroup variables (their pointer type ids).
    let mut types: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut pointee: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut workgroup_vars: Vec<u32> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        let w = &words[i..i + wc];
        match op {
            OP_TYPE_BOOL if wc >= 2 => {
                types.insert(w[1], vec![op]);
            }
            OP_TYPE_INT | OP_TYPE_FLOAT if wc >= 3 => {
                types.insert(w[1], vec![op, w[2]]);
            }
            OP_TYPE_VECTOR | OP_TYPE_MATRIX if wc >= 4 => {
                types.insert(w[1], vec![op, w[2], w[3]]);
            }
            OP_TYPE_ARRAY if wc >= 4 => {
                types.insert(w[1], vec![op, w[2], w[3]]);
            }
            OP_TYPE_STRUCT if wc >= 2 => {
                let mut t = vec![op];
                t.extend_from_slice(&w[2..]);
                types.insert(w[1], t);
            }
            OP_TYPE_POINTER if wc >= 4 => {
                pointee.insert(w[1], (w[2], w[3]));
            }
            OP_CONSTANT | OP_SPEC_CONSTANT if wc >= 4 => {
                consts.insert(w[2], w[3]);
            }
            OP_VARIABLE if wc >= 4 && w[3] == STORAGE_WORKGROUP => {
                workgroup_vars.push(w[1]);
            }
            _ => {}
        }
        i += wc;
    }
    let total: u64 = workgroup_vars
        .iter()
        .filter_map(|ptr_ty| pointee.get(ptr_ty))
        .map(|(_, ty)| size_of(*ty, &types, &consts))
        .sum();
    u32::try_from(total).unwrap_or(u32::MAX)
}

/// What a kernel needed of the device's shared memory and what the device offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedMemoryShortfall {
    pub needed_bytes: u32,
    pub limit_bytes: u32,
}

/// Typed reason a Vulkan kernel is not offered on this device: its shader needs a
/// device feature the device does not report, or more shared memory than the device offers
/// (`shared_memory` is then `Some` and `missing_feature` is `maxComputeSharedMemorySize`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelUnavailable {
    pub kernel: &'static str,
    pub missing_feature: &'static str,
    pub shared_memory: Option<SharedMemoryShortfall>,
}

impl std::fmt::Display for KernelUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(s) = self.shared_memory {
            return write!(
                f,
                "vulkan kernel `{}` is unavailable on this device: it needs {} bytes of \
                 shared memory and the device's maxComputeSharedMemorySize is {}",
                self.kernel, s.needed_bytes, s.limit_bytes
            );
        }
        write!(
            f,
            "vulkan kernel `{}` is unavailable on this device: it needs the `{}` feature, \
             which the device does not report",
            self.kernel, self.missing_feature
        )
    }
}

impl std::error::Error for KernelUnavailable {}

impl From<KernelUnavailable> for fuel_ir::Error {
    fn from(e: KernelUnavailable) -> Self {
        fuel_ir::Error::wrap(e)
    }
}

/// The kernels among `modules` (name, SPIR-V bytes) that `support` cannot run.
pub fn unavailable_for<'a>(
    support: OptionalFeatureSupport,
    modules: impl IntoIterator<Item = &'a (&'static str, &'static [u8])>,
) -> Vec<KernelUnavailable> {
    modules
        .into_iter()
        .filter_map(|(name, spv)| unavailable_reason(support, name, spv))
        .collect()
}

/// Why `kernel` (SPIR-V `spirv`) cannot run on a device with `support`: a missing optional
/// feature first, else more shared memory than the device's `maxComputeSharedMemorySize`.
pub fn unavailable_reason(
    support: OptionalFeatureSupport,
    kernel: &'static str,
    spirv: &[u8],
) -> Option<KernelUnavailable> {
    if let Some(missing_feature) = support.first_missing(&required_features(spirv)) {
        return Some(KernelUnavailable {
            kernel,
            missing_feature,
            shared_memory: None,
        });
    }
    let needed_bytes = workgroup_shared_bytes(spirv);
    (needed_bytes > support.max_compute_shared_memory_size).then_some(KernelUnavailable {
        kernel,
        missing_feature: "maxComputeSharedMemorySize",
        shared_memory: Some(SharedMemoryShortfall {
            needed_bytes,
            limit_bytes: support.max_compute_shared_memory_size,
        }),
    })
}

/// The shared memory Vulkan guarantees every device (`maxComputeSharedMemorySize` is at least
/// this). A module over it needs a device check, so it must be a gated row of the pipeline table.
pub const GUARANTEED_SHARED_MEMORY_BYTES: u32 = 16384;

#[cfg(test)]
mod tests {
    use super::*;

    fn all_present() -> OptionalFeatureSupport {
        OptionalFeatureSupport {
            uniform_and_storage_buffer16_bit_access: true,
            shader_buffer_int64_atomics: true,
            shader_int16: true,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            max_compute_shared_memory_size: u32::MAX,
        }
    }

    fn names(v: &[KernelUnavailable]) -> Vec<&'static str> {
        v.iter().map(|u| u.kernel).collect()
    }

    fn count_requiring(f: impl Fn(&RequiredFeatures) -> bool) -> usize {
        fuel_vulkan_kernels::EMBEDDED
            .iter()
            .filter(|(_, spv)| f(&required_features(spv)))
            .count()
    }

    /// Positive control for the scanner: the per-feature counts match
    /// `python scripts/spirv_audit.py` (19 / 30 / 4 / 5), a parser written separately.
    #[test]
    fn scanner_counts_match_the_static_audit() {
        assert_eq!(
            count_requiring(|r| r.uniform_and_storage_buffer16_bit_access),
            19
        );
        assert_eq!(count_requiring(|r| r.shader_int16), 30);
        assert_eq!(count_requiring(|r| r.shader_buffer_int64_atomics), 4);
        assert_eq!(count_requiring(|r| r.vulkan_memory_model), 5);
    }

    /// The summed `Workgroup` bytes of the two backward kernels and the forward kernel that the
    /// validation layer flagged on a 32768-byte device (35852, 35852, 33920), and a small control.
    /// The expected figures were summed from `spirv-dis` output, a different reader.
    #[test]
    fn workgroup_bytes_match_the_validation_layers_figures() {
        let bytes = |name: &str| {
            let (_, spv) = fuel_vulkan_kernels::EMBEDDED
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("no embedded kernel {name}"));
            workgroup_shared_bytes(spv)
        };
        assert_eq!(bytes("flash_attn_backward_k_f32"), 35852);
        assert_eq!(bytes("flash_attn_backward_q_f32"), 35852);
        assert_eq!(bytes("flash_attention"), 33920);
        // Control: a kernel with shared memory that is far smaller (a_tile 256 halves + b_tile 1024 halves).
        assert_eq!(bytes("matmul_coop"), 2 * 256 + 2 * 1024);
        // Control: a kernel with none.
        assert_eq!(bytes("unary"), 0);
        // Not SPIR-V: nothing.
        assert_eq!(workgroup_shared_bytes(b"not a module"), 0);
    }

    #[test]
    fn a_device_with_every_feature_declines_nothing() {
        assert!(unavailable_for(all_present(), fuel_vulkan_kernels::EMBEDDED).is_empty());
    }

    /// Each feature forced absent declines exactly the kernels that need it, and the
    /// sabotage sibling (the same feature present) offers them again.
    #[test]
    fn each_absent_feature_declines_its_kernels_and_enabling_it_offers_them() {
        type Probe = (
            &'static str,
            fn(&mut OptionalFeatureSupport),
            &'static str,
            &'static str,
        );
        let probes: [Probe; 4] = [
            (
                "shaderInt16",
                |s| s.shader_int16 = false,
                "cast_f32_to_f16",
                "cast_f32_to_bf16",
            ),
            (
                "uniformAndStorageBuffer16BitAccess",
                |s| s.uniform_and_storage_buffer16_bit_access = false,
                "unary_f16",
                "unary",
            ),
            (
                "shaderBufferInt64Atomics",
                |s| s.shader_buffer_int64_atomics = false,
                "scatter_add_f64",
                "scatter_add_f32",
            ),
            (
                "vulkanMemoryModel",
                |s| s.vulkan_memory_model = false,
                "matmul_coop",
                "matmul_tiled",
            ),
        ];
        for (feature, remove, declined, kept) in probes {
            let mut lacking = all_present();
            remove(&mut lacking);
            let un = unavailable_for(lacking, fuel_vulkan_kernels::EMBEDDED);
            assert!(
                names(&un).contains(&declined),
                "{feature} absent must decline {declined}; declined = {:?}",
                names(&un)
            );
            assert!(
                !names(&un).contains(&kept),
                "{feature} absent must not decline {kept}"
            );
            let reason = un.iter().find(|u| u.kernel == declined).unwrap();
            assert_eq!(reason.missing_feature, feature);
            // Sabotage sibling: with the feature present the kernel is offered.
            let un = unavailable_for(all_present(), fuel_vulkan_kernels::EMBEDDED);
            assert!(!names(&un).contains(&declined));
        }
    }

    /// A device that offers 32768 bytes declines exactly the kernels that need more, naming
    /// the bytes and the limit; the boundary neighbours and the roomy device decline fewer.
    #[test]
    fn a_kernel_over_the_shared_memory_limit_is_declined_by_name() {
        let declined = |limit: u32| {
            let mut s = all_present();
            s.max_compute_shared_memory_size = limit;
            let mut v = unavailable_for(s, fuel_vulkan_kernels::EMBEDDED);
            v.sort_by_key(|u| u.kernel);
            v
        };
        let small = declined(32768);
        assert_eq!(
            names(&small),
            [
                "flash_attention",
                "flash_attn_backward_k_f32",
                "flash_attn_backward_q_f32"
            ]
        );
        let k = small
            .iter()
            .find(|u| u.kernel == "flash_attn_backward_k_f32")
            .unwrap();
        assert_eq!(
            k.shared_memory,
            Some(SharedMemoryShortfall {
                needed_bytes: 35852,
                limit_bytes: 32768
            })
        );
        let msg = fuel_ir::Error::from(k.clone()).to_string();
        assert!(
            msg.contains("flash_attn_backward_k_f32")
                && msg.contains("35852")
                && msg.contains("32768"),
            "{msg}"
        );
        // Sabotage siblings: the NVIDIA card's 49152 declines none; the limit at exactly the
        // forward kernel's 33920 keeps it, one byte under declines it too.
        assert!(declined(49152).is_empty());
        assert_eq!(names(&declined(35852)), Vec::<&str>::new());
        assert_eq!(
            names(&declined(35851)),
            ["flash_attn_backward_k_f32", "flash_attn_backward_q_f32"]
        );
        assert_eq!(names(&declined(33920)).len(), 2);
        assert_eq!(names(&declined(33919)).len(), 3);
    }

    /// Every module needing a feature, or more than the guaranteed shared memory, must be a
    /// `gated` or `coop` row of the `pipelines!` table (its pipeline field is an `Option`); a new
    /// such shader as a `required` row would fail device creation on a device lacking the feature.
    #[test]
    fn every_module_needing_a_feature_is_loaded_through_the_gate() {
        // rustfmt may wrap table rows, so compare with all whitespace removed.
        let src: String = include_str!("pipelines.rs")
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        let gated_rows = src.matches(",gated;").count() + src.matches(",coop;").count();
        let needing_the_gate = fuel_vulkan_kernels::EMBEDDED
            .iter()
            .filter(|(_, spv)| {
                required_features(spv).any()
                    || workgroup_shared_bytes(spv) > GUARANTEED_SHARED_MEMORY_BYTES
            })
            .count();
        assert_eq!(
            gated_rows, needing_the_gate,
            "modules needing an optional feature or over the guaranteed shared memory vs gated/coop rows of the pipelines! table"
        );
    }

    #[test]
    fn the_decline_is_a_typed_error_naming_kernel_and_feature() {
        let e = KernelUnavailable {
            kernel: "cast_f32_to_f16",
            missing_feature: "shaderInt16",
            shared_memory: None,
        };
        let msg = fuel_ir::Error::from(e).to_string();
        assert!(
            msg.contains("cast_f32_to_f16") && msg.contains("shaderInt16"),
            "{msg}"
        );
    }

    #[test]
    fn a_non_spirv_blob_requires_nothing() {
        assert!(!required_features(b"not a spirv module at all!").any());
    }
}
