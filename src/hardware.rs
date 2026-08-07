use std::{fmt, process::Command};

#[derive(Clone, Debug, serde::Serialize)]
pub struct HardwareInfo {
    pub operating_system: String,
    pub architecture: String,
    pub chip_or_cpu: String,
    pub memory_bytes: Option<u64>,
    pub metal: Option<MetalDeviceInfo>,
    /// Best-effort system state observed when the report is assembled. This is
    /// distinct from static device properties such as `MetalDeviceInfo::is_low_power`.
    pub execution_context: SystemExecutionContext,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct SystemExecutionContext {
    pub power_source: EvidenceObservation<String>,
    pub low_power_mode: EvidenceObservation<bool>,
}

#[derive(Clone, Debug, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvidenceStatus {
    Observed,
    Unknown,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct EvidenceObservation<T> {
    pub status: EvidenceStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<T>,
    pub source: &'static str,
    pub reason: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct AccelerateExecutionContext {
    pub calling_thread_qos: EvidenceObservation<String>,
    pub calling_thread_relative_priority: EvidenceObservation<i32>,
    pub internal_thread_count: EvidenceObservation<u32>,
    pub thread_control: EvidenceObservation<String>,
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
            execution_context: system_execution_context(),
        }
    }
}

pub fn accelerate_execution_context() -> AccelerateExecutionContext {
    let (qos, priority) = calling_thread_qos();
    AccelerateExecutionContext {
        calling_thread_qos: qos,
        calling_thread_relative_priority: priority,
        internal_thread_count: EvidenceObservation {
            status: EvidenceStatus::Unknown,
            value: None,
            source: "public Accelerate API",
            reason:
                "no stable public Accelerate API reports the SGEMM internal worker-thread count"
                    .into(),
        },
        thread_control: EvidenceObservation {
            status: EvidenceStatus::Observed,
            value: Some("uncontrolled".into()),
            source: "PrecisionBench Accelerate backend configuration",
            reason:
                "the backend does not set a private or undocumented Accelerate thread-count control"
                    .into(),
        },
    }
}

#[cfg(target_os = "macos")]
fn system_execution_context() -> SystemExecutionContext {
    let power_output = command_output("pmset", &["-g", "batt"]);
    let power_source = power_output
        .as_deref()
        .and_then(parse_pmset_power_source)
        .map_or_else(
            || EvidenceObservation {
                status: EvidenceStatus::Unknown,
                value: None,
                source: "pmset -g batt",
                reason: match power_output {
                    Some(_) => {
                        "pmset output did not contain a recognized current power source".into()
                    }
                    None => "pmset was unavailable or returned a non-success status".into(),
                },
            },
            |value| EvidenceObservation {
                status: EvidenceStatus::Observed,
                value: Some(value),
                source: "pmset -g batt",
                reason: "parsed the current source from the public pmset command output".into(),
            },
        );
    let settings = command_output("pmset", &["-g"]);
    let low_power_mode = settings.as_deref().and_then(parse_pmset_low_power_mode).map_or_else(
        || EvidenceObservation {
            status: EvidenceStatus::Unknown,
            value: None,
            source: "pmset -g",
            reason: match settings {
                Some(_) => "pmset output did not contain a recognized lowpowermode value for the active settings".into(),
                None => "pmset was unavailable or returned a non-success status".into(),
            },
        },
        |value| EvidenceObservation {
            status: EvidenceStatus::Observed,
            value: Some(value),
            source: "pmset -g",
            reason: "parsed lowpowermode from the currently active public pmset settings".into(),
        },
    );
    SystemExecutionContext {
        power_source,
        low_power_mode,
    }
}

#[cfg(not(target_os = "macos"))]
fn system_execution_context() -> SystemExecutionContext {
    SystemExecutionContext {
        power_source: EvidenceObservation {
            status: EvidenceStatus::Unknown,
            value: None,
            source: "pmset (macOS only)",
            reason: "no portable public system power-source query is implemented for this OS"
                .into(),
        },
        low_power_mode: EvidenceObservation {
            status: EvidenceStatus::Unknown,
            value: None,
            source: "pmset (macOS only)",
            reason: "macOS Low Power Mode is not meaningful/queryable through pmset on this OS"
                .into(),
        },
    }
}

#[cfg(any(test, target_os = "macos"))]
fn parse_pmset_power_source(output: &str) -> Option<String> {
    let marker = "Now drawing from '";
    let rest = output.split_once(marker)?.1;
    Some(rest.split_once('\'')?.0.trim().to_owned()).filter(|value| !value.is_empty())
}

#[cfg(any(test, target_os = "macos"))]
fn parse_pmset_low_power_mode(output: &str) -> Option<bool> {
    output.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        (fields.next()? == "lowpowermode").then(|| match fields.next()? {
            "0" => Some(false),
            "1" => Some(true),
            _ => None,
        })?
    })
}

#[cfg(target_os = "macos")]
fn calling_thread_qos() -> (EvidenceObservation<String>, EvidenceObservation<i32>) {
    use std::ffi::{c_int, c_uint, c_void};
    unsafe extern "C" {
        fn pthread_self() -> *mut c_void;
        fn pthread_get_qos_class_np(thread: *mut c_void, relative_priority: *mut c_int) -> c_uint;
    }
    let mut relative_priority = 0;
    // SAFETY: pthread_self returns the calling thread and the out pointer is valid.
    let class = unsafe { pthread_get_qos_class_np(pthread_self(), &mut relative_priority) };
    let name = match class {
        0x21 => "user-interactive",
        0x19 => "user-initiated",
        0x15 => "default",
        0x11 => "utility",
        0x09 => "background",
        0x00 => "unspecified",
        _ => "unknown-numeric-class",
    };
    (
        EvidenceObservation {
            status: EvidenceStatus::Observed,
            value: Some(format!("{name} (0x{class:02x})")),
            source: "pthread_get_qos_class_np(pthread_self())",
            reason: "observed QoS of the calling benchmark thread; this does not reveal Accelerate worker QoS".into(),
        },
        EvidenceObservation {
            status: EvidenceStatus::Observed,
            value: Some(relative_priority),
            source: "pthread_get_qos_class_np(pthread_self())",
            reason: "relative priority returned for the calling benchmark thread".into(),
        },
    )
}

#[cfg(not(target_os = "macos"))]
fn calling_thread_qos() -> (EvidenceObservation<String>, EvidenceObservation<i32>) {
    let reason = "pthread QoS classes queried by the Accelerate backend are macOS-specific";
    (
        EvidenceObservation {
            status: EvidenceStatus::Unknown,
            value: None,
            source: "pthread_get_qos_class_np (macOS only)",
            reason: reason.into(),
        },
        EvidenceObservation {
            status: EvidenceStatus::Unknown,
            value: None,
            source: "pthread_get_qos_class_np (macOS only)",
            reason: reason.into(),
        },
    )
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
                "\nMetal device: {} | unified={} | families={}\nMetal max threadgroup dimensions: {}x{}x{} | threadgroup memory: {} KiB",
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
            "\nPower source: {}\nLow Power Mode: {}",
            observation_display(&self.execution_context.power_source),
            observation_display(&self.execution_context.low_power_mode)
        )?;
        write!(
            formatter,
            "\nGPU cores: unknown (Metal exposes no stable core-count API; not inferred from the chip name)\nAdvertised bandwidth: unknown (no stable public API or versioned SKU database; not inferred from the chip name)"
        )
    }
}

fn observation_display<T: fmt::Display>(observation: &EvidenceObservation<T>) -> String {
    observation.value.as_ref().map_or_else(
        || format!("unknown ({})", observation.reason),
        |value| format!("{value} (source: {})", observation.source),
    )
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_public_pmset_outputs_without_guessing() {
        assert_eq!(
            parse_pmset_power_source("Now drawing from 'AC Power'\n -InternalBattery"),
            Some("AC Power".into())
        );
        assert_eq!(
            parse_pmset_power_source("Now drawing from 'Battery Power'"),
            Some("Battery Power".into())
        );
        assert_eq!(parse_pmset_power_source("no recognizable source"), None);
        assert_eq!(
            parse_pmset_low_power_mode(" lowpowermode 0\n standby 1"),
            Some(false)
        );
        assert_eq!(parse_pmset_low_power_mode("lowpowermode 1"), Some(true));
        assert_eq!(parse_pmset_low_power_mode("lowpowermode 7"), None);
        assert_eq!(parse_pmset_low_power_mode("standby 1"), None);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn non_macos_context_is_explicitly_unknown() {
        let context = HardwareInfo::detect().execution_context;
        assert!(matches!(
            context.power_source.status,
            EvidenceStatus::Unknown
        ));
        assert!(context.power_source.value.is_none());
        assert!(context.power_source.source.contains("macOS only"));
        let accelerate = accelerate_execution_context();
        assert!(matches!(
            accelerate.internal_thread_count.status,
            EvidenceStatus::Unknown
        ));
        assert_eq!(
            accelerate.thread_control.value.as_deref(),
            Some("uncontrolled")
        );
    }
}
