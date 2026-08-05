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
    })
}

#[cfg(not(target_os = "macos"))]
fn metal_device_info() -> Option<MetalDeviceInfo> {
    None
}
