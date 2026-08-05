use std::{fmt, process::Command};

#[derive(Clone, Debug, serde::Serialize)]
pub struct HardwareInfo {
    pub operating_system: String,
    pub architecture: String,
    pub chip_or_cpu: String,
    pub memory_bytes: Option<u64>,
}

impl HardwareInfo {
    pub fn detect() -> Self {
        Self {
            operating_system: os_description(),
            architecture: std::env::consts::ARCH.to_owned(),
            chip_or_cpu: chip_description(),
            memory_bytes: memory_bytes(),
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
            "OS: {}\nArchitecture: {}\nChip/CPU: {}\nPhysical memory: {}\nGPU cores: unknown (not guessed)\nAdvertised bandwidth: unknown (not guessed)",
            self.operating_system, self.architecture, self.chip_or_cpu, memory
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
