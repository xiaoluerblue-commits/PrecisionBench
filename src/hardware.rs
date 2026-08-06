use std::{fmt, process::Command};

#[derive(Clone, Debug, serde::Serialize)]
pub struct HardwareInfo {
    pub operating_system: String,
    pub architecture: String,
    pub chip_or_cpu: String,
    pub memory_bytes: Option<u64>,
    pub metal: Option<MetalDeviceInfo>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub registry_id: u64,
    pub has_unified_memory: bool,
    pub is_low_power: bool,
    pub is_headless: bool,
    pub max_threadgroup_memory_bytes: u64,
    pub max_threads_per_threadgroup: [u64; 3],
    pub recommended_max_working_set_bytes: u64,
    pub supported_families: Vec<&'static str>,
    pub bf16: Bf16Capability,
}

/// Runtime observations about BF16. These observations deliberately do not
/// infer an instruction path from a device name or GPU family.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Bf16Capability {
    pub shader_type: CapabilityObservation,
    pub native_matrix_arithmetic: CapabilityObservation,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct CapabilityObservation {
    pub status: CapabilityStatus,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub enum CapabilityStatus {
    Supported,
    Unsupported,
    Unknown,
}

impl HardwareInfo {
    pub fn detect() -> Self {
        Self {
            operating_system: os_description(),
            architecture: std::env::consts::ARCH.to_owned(),
            chip_or_cpu: chip_description(),
            memory_bytes: memory_bytes(),
            metal: metal_device_info(),
        }
    }
}

impl fmt::Display for HardwareInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let memory = self
            .memory_bytes
            .map(|bytes| format!("{:.2} GiB", bytes as f64 / 1024_f64.powi(3)))
            .unwrap_or_else(|| "unknown".into());
        write!(
            formatter,
            "OS: {}\nArchitecture: {}\nChip/CPU: {}\nPhysical memory: {}",
            self.operating_system, self.architecture, self.chip_or_cpu, memory
        )?;
        if let Some(metal) = &self.metal {
            write!(
                formatter,
                "\nMetal device: {} | unified={} | families={}\nMetal max threads/threadgroup: {}x{}x{} | threadgroup memory: {} KiB",
                metal.name,
                metal.has_unified_memory,
                metal.supported_families.join(","),
                metal.max_threads_per_threadgroup[0],
                metal.max_threads_per_threadgroup[1],
                metal.max_threads_per_threadgroup[2],
                metal.max_threadgroup_memory_bytes / 1024
            )?;
            write!(
                formatter,
                "\nBF16 shader type: {:?} ({})\nBF16 native matrix arithmetic: {:?} ({})",
                metal.bf16.shader_type.status,
                metal.bf16.shader_type.reason,
                metal.bf16.native_matrix_arithmetic.status,
                metal.bf16.native_matrix_arithmetic.reason
            )?;
        } else {
            write!(formatter, "\nMetal device: unavailable")?;
        }
        write!(
            formatter,
            "\nGPU cores: unknown (not guessed)\nAdvertised bandwidth: unknown (not guessed)"
        )
    }
}

#[cfg(target_os = "macos")]
fn chip_description() -> String {
    sysctl_value("machdep.cpu.brand_string").unwrap_or_else(|| "unknown Apple processor".into())
}

#[cfg(not(target_os = "macos"))]
fn chip_description() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|content| {
            content.lines().find_map(|line| {
                line.strip_prefix("model name\t:")
                    .or_else(|| line.strip_prefix("Hardware\t:"))
                    .map(str::trim)
                    .map(str::to_owned)
            })
        })
        .unwrap_or_else(|| "unknown processor".into())
}

#[cfg(target_os = "macos")]
fn memory_bytes() -> Option<u64> {
    sysctl_value("hw.memsize")?.parse().ok()
}

#[cfg(target_os = "linux")]
fn memory_bytes() -> Option<u64> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = content
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    kib.checked_mul(1024)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn memory_bytes() -> Option<u64> {
    None
}

fn os_description() -> String {
    command_output("uname", &["-s", "-r"])
        .unwrap_or_else(|| format!("{} (version unknown)", std::env::consts::OS))
}

#[cfg(target_os = "macos")]
fn sysctl_value(key: &str) -> Option<String> {
    command_output("sysctl", &["-n", key])
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

#[cfg(target_os = "macos")]
fn metal_device_info() -> Option<MetalDeviceInfo> {
    use metal::MTLGPUFamily;

    let device = metal::Device::system_default()?;
    let candidates = [
        (MTLGPUFamily::Apple1, "apple1"),
        (MTLGPUFamily::Apple2, "apple2"),
        (MTLGPUFamily::Apple3, "apple3"),
        (MTLGPUFamily::Apple4, "apple4"),
        (MTLGPUFamily::Apple5, "apple5"),
        (MTLGPUFamily::Apple6, "apple6"),
        (MTLGPUFamily::Apple7, "apple7"),
        (MTLGPUFamily::Apple8, "apple8"),
        (MTLGPUFamily::Apple9, "apple9"),
        (MTLGPUFamily::Mac1, "mac1"),
        (MTLGPUFamily::Mac2, "mac2"),
        (MTLGPUFamily::Metal3, "metal3"),
        (MTLGPUFamily::Metal4, "metal4"),
    ];
    let threads = device.max_threads_per_threadgroup();
    Some(MetalDeviceInfo {
        name: device.name().to_owned(),
        registry_id: device.registry_id(),
        has_unified_memory: device.has_unified_memory(),
        is_low_power: device.is_low_power(),
        is_headless: device.is_headless(),
        max_threadgroup_memory_bytes: device.max_threadgroup_memory_length(),
        max_threads_per_threadgroup: [threads.width, threads.height, threads.depth],
        recommended_max_working_set_bytes: device.recommended_max_working_set_size(),
        supported_families: candidates
            .into_iter()
            .filter_map(|(family, name)| device.supports_family(family).then_some(name))
            .collect(),
        bf16: probe_bf16(&device),
    })
}

#[cfg(target_os = "macos")]
fn probe_bf16(device: &metal::DeviceRef) -> Bf16Capability {
    use metal::{CompileOptions, MTLLanguageVersion};

    // A successful compile and pipeline creation proves only that this device,
    // OS and compiler accept bfloat operands. It does not reveal whether the
    // generated scalar operations or a library GEMM use native matrix units.
    const SOURCE: &str = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void precision_bench_bfloat_probe(
            device bfloat *output [[buffer(0)]],
            uint index [[thread_position_in_grid]]) {
            output[index] = bfloat(float(index) + 1.0f);
        }
    "#;
    let options = CompileOptions::new();
    options.set_language_version(MTLLanguageVersion::V3_1);
    let shader_type = match device.new_library_with_source(SOURCE, &options) {
        Ok(library) => match library.get_function("precision_bench_bfloat_probe", None) {
            Ok(function) => match device.new_compute_pipeline_state_with_function(&function) {
                Ok(_) => CapabilityObservation {
                    status: CapabilityStatus::Supported,
                    reason: "MSL 3.1 bfloat shader compiled and a compute pipeline was created for the current device".into(),
                    evidence: Some("runtime-source-compile-and-pipeline-creation".into()),
                },
                Err(error) => CapabilityObservation {
                    status: CapabilityStatus::Unsupported,
                    reason: format!("bfloat shader compiled, but pipeline creation failed: {error}"),
                    evidence: Some("runtime-pipeline-creation".into()),
                },
            },
            Err(error) => CapabilityObservation {
                status: CapabilityStatus::Unsupported,
                reason: format!("bfloat shader compiled, but probe function lookup failed: {error}"),
                evidence: Some("runtime-function-lookup".into()),
            },
        },
        Err(error) => CapabilityObservation {
            status: CapabilityStatus::Unsupported,
            reason: format!("MSL 3.1 bfloat probe compilation failed: {error}"),
            evidence: Some("runtime-source-compilation".into()),
        },
    };
    Bf16Capability {
        shader_type,
        native_matrix_arithmetic: CapabilityObservation {
            status: CapabilityStatus::Unknown,
            reason:
                "shader type acceptance does not demonstrate a native BF16 matrix instruction path"
                    .into(),
            evidence: None,
        },
    }
}

#[cfg(not(target_os = "macos"))]
fn metal_device_info() -> Option<MetalDeviceInfo> {
    None
}
