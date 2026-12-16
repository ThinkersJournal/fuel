//! A per-layer device map written as text, with each GPU named by its stable identity.
//!
//! `gpu_id` in a [`DeviceLocation`] is an enumeration ordinal, not a hardware identity, so a
//! layer split that names "the second card" can land on a different card after a driver or
//! build change. A spec names each device by UUID or PCI address (see
//! [`fuel_ir::probe::DeviceIdentity`]) and is opened through the by-identity constructors.
//!
//! Grammar: `RANGE=DEVICE` entries separated by `;`. `RANGE` is `N` or `A-B` (inclusive,
//! zero-based layers). `DEVICE` is `cpu`, `vulkan:IDENTITY` or `cuda:IDENTITY`. The entries
//! must cover every layer exactly once.
//!
//! ```text
//! 0-19=vulkan:GPU-05c56c06-f951-3d45-5c8a-c76bbcb1deaa;20-39=cpu
//! ```

use std::collections::HashMap;
use std::str::FromStr;

use fuel_ir::probe::DeviceIdentity;

use crate::{Device, Error, Result};

/// One device a spec can name, before it is opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceSpec {
    /// The host.
    Cpu,
    /// A Vulkan adapter, by stable identity.
    Vulkan(DeviceIdentity),
    /// A CUDA device, by stable identity.
    Cuda(DeviceIdentity),
}

fn bad(spec: &str, why: impl std::fmt::Display) -> Error {
    Error::Msg(format!("layer device spec {spec:?}: {why}")).bt()
}

fn parse_device(spec: &str, text: &str) -> Result<DeviceSpec> {
    let text = text.trim();
    if text == "cpu" {
        return Ok(DeviceSpec::Cpu);
    }
    let (kind, identity) = text.split_once(':').ok_or_else(|| {
        bad(
            spec,
            format!("device {text:?} is not cpu, vulkan:ID or cuda:ID"),
        )
    })?;
    let id = DeviceIdentity::from_str(identity.trim())
        .map_err(|e| bad(spec, format!("identity {identity:?}: {e}")))?;
    match kind.trim() {
        "vulkan" => Ok(DeviceSpec::Vulkan(id)),
        "cuda" => Ok(DeviceSpec::Cuda(id)),
        other => Err(bad(
            spec,
            format!("unknown backend {other:?} (cpu, vulkan, cuda)"),
        )),
    }
}

fn parse_range(spec: &str, text: &str, n_layers: usize) -> Result<std::ops::RangeInclusive<usize>> {
    let num = |s: &str| {
        s.trim()
            .parse::<usize>()
            .map_err(|_| bad(spec, format!("layer {s:?} is not a number")))
    };
    let (first, last) = match text.split_once('-') {
        Some((a, b)) => (num(a)?, num(b)?),
        None => {
            let n = num(text)?;
            (n, n)
        }
    };
    if first > last {
        return Err(bad(spec, format!("range {text:?} runs backwards")));
    }
    if last >= n_layers {
        return Err(bad(
            spec,
            format!("layer {last} is past the model's {n_layers} layers"),
        ));
    }
    Ok(first..=last)
}

/// Parses `spec` into one [`DeviceSpec`] per layer. A gap, an overlap, an out-of-range layer or an
/// unparsable identity is an error naming the spec; nothing falls back to a default device.
pub fn parse_layer_devices(spec: &str, n_layers: usize) -> Result<Vec<DeviceSpec>> {
    let mut map: Vec<Option<DeviceSpec>> = vec![None; n_layers];
    for entry in spec.split(';').map(str::trim).filter(|e| !e.is_empty()) {
        let (range, device) = entry
            .split_once('=')
            .ok_or_else(|| bad(spec, format!("entry {entry:?} has no `=`")))?;
        let device = parse_device(spec, device)?;
        for layer in parse_range(spec, range, n_layers)? {
            if map[layer].is_some() {
                return Err(bad(spec, format!("layer {layer} is assigned twice")));
            }
            map[layer] = Some(device.clone());
        }
    }
    map.into_iter()
        .enumerate()
        .map(|(i, d)| d.ok_or_else(|| bad(spec, format!("layer {i} has no device"))))
        .collect()
}

fn open(device: &DeviceSpec) -> Result<Device> {
    match device {
        DeviceSpec::Cpu => Ok(Device::cpu()),
        DeviceSpec::Cuda(id) => crate::cuda_backend::new_device_by_identity(id),
        #[cfg(feature = "vulkan")]
        DeviceSpec::Vulkan(id) => crate::vulkan_backend::new_device_by_identity(id),
        #[cfg(not(feature = "vulkan"))]
        DeviceSpec::Vulkan(_) => Err(Error::Msg(
            "layer device spec names a Vulkan device, but this build has no `vulkan` feature"
                .into(),
        )
        .bt()),
    }
}

/// Parses `spec` and opens each distinct device once, so layers on one card share one handle.
pub fn open_layer_devices(spec: &str, n_layers: usize) -> Result<Vec<Device>> {
    let parsed = parse_layer_devices(spec, n_layers)?;
    let mut opened: HashMap<String, Device> = HashMap::new();
    parsed
        .iter()
        .map(|d| {
            let key = format!("{d:?}");
            if let Some(dev) = opened.get(&key) {
                return Ok(dev.clone());
            }
            let dev = open(d)?;
            opened.insert(key, dev.clone());
            Ok(dev)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "vulkan")]
    use crate::DeviceLocation;

    const UUID: &str = "05c56c06-f951-3d45-5c8a-c76bbcb1deaa";

    #[test]
    fn a_split_over_cpu_and_a_named_vulkan_card_parses_per_layer() {
        let spec = format!("0-1=vulkan:GPU-{UUID};2-3=cpu");
        let m = parse_layer_devices(&spec, 4).unwrap();
        assert!(matches!(m[0], DeviceSpec::Vulkan(_)));
        assert_eq!(m[0], m[1]);
        assert_eq!(m[2], DeviceSpec::Cpu);
        assert_eq!(m[3], DeviceSpec::Cpu);
    }

    #[test]
    fn a_pci_address_names_a_cuda_card() {
        let m = parse_layer_devices("0-1=cuda:01:00.0", 2).unwrap();
        assert!(matches!(m[0], DeviceSpec::Cuda(_)));
    }

    #[test]
    fn a_gap_an_overlap_and_a_layer_past_the_end_are_errors() {
        let gap = parse_layer_devices("0=cpu;2=cpu", 3)
            .unwrap_err()
            .to_string();
        assert!(gap.contains("layer 1 has no device"), "{gap}");
        let overlap = parse_layer_devices("0-1=cpu;1=cpu", 2)
            .unwrap_err()
            .to_string();
        assert!(overlap.contains("assigned twice"), "{overlap}");
        let past = parse_layer_devices("0-2=cpu", 2).unwrap_err().to_string();
        assert!(past.contains("past the model's 2 layers"), "{past}");
        let back = parse_layer_devices("1-0=cpu", 2).unwrap_err().to_string();
        assert!(back.contains("backwards"), "{back}");
    }

    #[test]
    fn a_bad_device_or_identity_is_an_error_naming_the_spec_not_a_default() {
        for spec in [
            "0=gpu",
            "0=vulkan:not-a-device",
            "0=metal:01:00.0",
            "0=cpu;1",
        ] {
            let e = parse_layer_devices(spec, 2).unwrap_err().to_string();
            assert!(e.contains(spec), "{spec}: {e}");
        }
    }

    /// Positive control: the same text with the one bad token fixed parses, so the errors above
    /// come from that token and not from the harness.
    #[test]
    fn the_same_specs_with_the_fault_fixed_parse() {
        assert!(parse_layer_devices("0=cpu;1=cpu", 2).is_ok());
        assert!(parse_layer_devices(&format!("0=vulkan:{UUID};1=cpu"), 2).is_ok());
    }

    /// Live: for every Vulkan adapter that reports a UUID, a spec naming it by that UUID opens
    /// that adapter (read back through the probe), the non-default one included, so a silent
    /// fall-back to the default device would fail; the CPU layer beside it stays on the CPU.
    #[cfg(feature = "vulkan")]
    #[test]
    fn every_vulkan_card_named_by_its_probed_uuid_opens_that_card() {
        fuel_test_support::require_gpu_run_lock();
        let ids = fuel_vulkan_backend::probe::device_identities().unwrap();
        let mut checked = 0;
        for id in ids.iter().flatten() {
            let Some(uuid) = id.uuid else { continue };
            let hex: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
            let text = format!(
                "{}-{}-{}-{}-{}",
                &hex[..8],
                &hex[8..12],
                &hex[12..16],
                &hex[16..20],
                &hex[20..]
            );
            let devices = open_layer_devices(&format!("0=vulkan:{text};1=cpu"), 2).unwrap();
            let DeviceLocation::Vulkan { gpu_id } = devices[0].location() else {
                panic!("layer 0 is not on Vulkan: {:?}", devices[0].location());
            };
            let got = ids[gpu_id].as_ref().and_then(|i| i.uuid);
            assert_eq!(got, Some(uuid), "spec {text} opened another adapter");
            assert_eq!(devices[1].location(), DeviceLocation::Cpu);
            checked += 1;
        }
        assert!(checked >= 1, "no adapter reported a UUID");
    }

    #[test]
    fn cpu_only_specs_open_without_any_gpu() {
        let devices = open_layer_devices("0-2=cpu", 3).unwrap();
        assert_eq!(devices.len(), 3);
        assert!(
            devices
                .iter()
                .all(|d| d.location() == crate::DeviceLocation::Cpu)
        );
    }
}
