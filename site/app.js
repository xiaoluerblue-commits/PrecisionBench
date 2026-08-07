const copy = {
  zh: {
    "nav.about":"项目","nav.usage":"使用","nav.results":"数据","nav.contribute":"提交结果",
    "intro.eyebrow":"可复核的数值内核基准","intro.title":"比较真实执行路径，<br>不猜测硬件能力。","intro.lede":"PrecisionBench 在 Apple Silicon 上记录存储、计算、累加类型，保留原始延迟样本，并严格区分 kernel、decode、带宽与端到端工作负载。","intro.results":"查看设备结果 →","intro.github":"GitHub 源码 ↗",
    "principles.raw.title":"原始样本优先","principles.raw.body":"百分位和吞吐可从已提交 JSON 重新计算。","principles.semantic.title":"语义明确","principles.semantic.body":"软件 decode-compute 不标成原生低精度 TOPS。","principles.valid.title":"验证后展示","principles.valid.body":"只有通过数值验证的结果进入设备页面。",
    "usage.title":"下载与使用","usage.intro":"从 GitHub Releases 下载与你的系统和架构匹配的二进制。Apple Silicon Mac 选择 aarch64-apple-darwin。","usage.install":"下载并解压（Apple Silicon）","usage.run":"运行标准评估","usage.note":"建议连接电源、关闭低电量模式，并在相同 PrecisionBench 版本下比较。","usage.source":"需要开发或审计时再从源码构建 ↗",
    "results.title":"已提交设备","results.device":"设备","results.group":"分组","table.case":"测试","table.path":"执行路径","table.type":"类型","table.size":"规模","table.rate":"吞吐","table.latency":"Wall 中位延迟","table.samples":"样本",
    "terms.title":"指标与名词解释","contribute.title":"提交你的结果","contribute.body":"先生成公开安全副本，再通过 Pull Request 提交到 results/。公开导出会拒绝用户名、主机名、序列号和绝对路径。"
  },
  en: {
    "nav.about":"About","nav.usage":"Usage","nav.results":"Data","nav.contribute":"Submit results",
    "intro.eyebrow":"Auditable numerical kernel benchmarks","intro.title":"Compare real execution paths.<br>Never guess capability.","intro.lede":"PrecisionBench records storage, compute, and accumulator types on Apple Silicon, preserves raw latency samples, and separates kernel, decode, bandwidth, and end-to-end workloads.","intro.results":"Explore device results →","intro.github":"GitHub source ↗",
    "principles.raw.title":"Raw samples first","principles.raw.body":"Percentiles and rates can be recomputed from committed JSON.","principles.semantic.title":"Explicit semantics","principles.semantic.body":"Software decode-compute is never labeled native low-bit TOPS.","principles.valid.title":"Validated results","principles.valid.body":"Only numerically validated results appear on device pages.",
    "usage.title":"Download and run","usage.intro":"Download the binary matching your operating system and architecture from GitHub Releases. Apple Silicon Macs use aarch64-apple-darwin.","usage.install":"Download and extract (Apple Silicon)","usage.run":"Run the standard assessment","usage.note":"Use AC power, disable Low Power Mode, and compare the same PrecisionBench version.","usage.source":"Build from source only for development or auditing ↗",
    "results.title":"Submitted devices","results.device":"Device","results.group":"Group","table.case":"Case","table.path":"Execution path","table.type":"Types","table.size":"Size","table.rate":"Throughput","table.latency":"Wall median","table.samples":"Samples",
    "terms.title":"Metrics and terminology","contribute.title":"Submit your results","contribute.body":"Create a public-safe copy, then submit it under results/ in a Pull Request. The exporter rejects usernames, hostnames, serial numbers, and absolute paths."
  }
};

const groups = {
  "standard-float-gemm": {
    zh:["标准浮点 GEMM","稠密矩阵乘法 C=A×B，按 2×M×N×K 计算逻辑浮点工作量。CPU reference、Accelerate、MPS 与 custom Metal 反映不同执行路径的 achieved throughput，不代表硬件理论峰值。"],
    en:["Standard floating-point GEMM","Dense C=A×B matrix multiplication counted as 2×M×N×K logical floating-point operations. CPU reference, Accelerate, MPS, and custom Metal show achieved throughput for different paths, not theoretical hardware peak."]
  },
  "integer-low-bit-gemm": {
    zh:["整数与低比特 GEMM","量化推理路径的解码与计算成本。W8A16、W4A16、MXFP4 和 IQ 是软件 decode-compute；W8A8 使用整数单位。算术语义不同，不能只按数值直接排名。"],
    en:["Integer and low-bit GEMM","Decode and compute cost for quantized inference paths. W8A16, W4A16, MXFP4, and IQ are software decode-compute; W8A8 uses integer units. Different arithmetic semantics must not be ranked by displayed values alone."]
  },
  bandwidth: {
    zh:["显式流量带宽","大工作集 read、write 与 copy 的软件可见路径。字节数是算法 counted traffic，不是 memory-controller 观测的物理 DRAM 流量。"],
    en:["Explicit traffic bandwidth","Software-visible read, write, and copy paths over large working sets. Bytes are algorithmic counted traffic, not physical DRAM traffic observed by a memory-controller counter."]
  },
  decode: {
    zh:["CPU Decode-only","将低比特权重解码到预分配 FP32 输出，隔离观察 unpack、码本查找、scale 和反量化成本；不包含内存分配或 GEMM。"],
    en:["CPU decode-only","Decodes low-bit weights into preallocated FP32 output to isolate unpacking, codebook lookup, scaling, and dequantization. Allocation and GEMM are excluded."]
  },
  "end-to-end": {
    zh:["End-to-end","从新资源、输入准备到同步结果消费的完整声明范围。Metal 还包含 shared-resource population/readback；不能与 kernel-only GEMM 吞吐混排。"],
    en:["End-to-end","The declared allocation-to-result scope, including fresh resources, input preparation, synchronization, and result consumption. Metal also includes shared-resource population/readback; do not mix with kernel-only GEMM."]
  }
};

const terminology = {
  zh:[
    ["Wall 中位延迟","同步主机墙钟时间的样本中位数。GPU 路径覆盖提交和等待完成；越低通常越好。"],
    ["CV","变异系数，即样本标准差除以均值。越低越稳定，仍应结合原始样本判断。"],
    ["storage / compute / accumulator","数据存储格式、实际乘法/计算类型和累加类型，三者不能互相替代。"],
    ["GFLOP/s","每秒十亿次逻辑浮点操作，是 recorded path 的实测吞吐，不是理论峰值。"],
    ["equivalent GFLOP/s","把 decode-compute 按 2×M×N×K 换算的等效速率，不表示原生 INT4、FP4 或 IQ 指令。"],
    ["G integer op/s","每秒十亿次逻辑整数乘/加操作，用于 W8A8/INT32，不能称为 FLOP/s。"],
    ["Gelement/s","每秒解码的十亿个逻辑元素；decode-only 不包含 GEMM。"],
    ["GB/s","每秒十亿字节的显式算法流量，不是精确物理 DRAM 带宽。"]
  ],
  en:[
    ["Wall median","Median synchronized host wall-clock sample. GPU paths include submission and completion wait; lower is generally better."],
    ["CV","Coefficient of variation: sample standard deviation divided by mean. Lower is more stable; inspect raw samples too."],
    ["storage / compute / accumulator","Data storage format, actual multiply/compute type, and accumulation type. They are distinct."],
    ["GFLOP/s","Billions of logical floating-point operations per second: achieved throughput for the recorded path, not theoretical peak."],
    ["equivalent GFLOP/s","A 2×M×N×K equivalent rate for decode-compute; it does not imply native INT4, FP4, or IQ instructions."],
    ["G integer op/s","Billions of logical integer multiply/add operations per second for W8A8/INT32; not FLOP/s."],
    ["Gelement/s","Billions of logical elements decoded per second; decode-only excludes GEMM."],
    ["GB/s","Billions of explicitly counted algorithmic bytes per second, not exact physical DRAM bandwidth."]
  ]
};

const platforms = [
  ["Apple Silicon macOS","aarch64-apple-darwin"],
  ["Intel macOS","x86_64-apple-darwin"],
  ["ARM64 Linux","aarch64-unknown-linux-gnu"],
  ["x86-64 Linux","x86_64-unknown-linux-gnu"]
];

let state={language:"zh",data:null,device:0,group:"all"};
const $=selector=>document.querySelector(selector);
function t(key){return copy[state.language][key]||key;}
function formatMemory(bytes){return bytes?`${Math.round(bytes/1073741824)} GiB`:"—";}
function valueOf(observation){if(!observation)return "—";if(observation.status!=="observed")return observation.status||"unknown";if(typeof observation.value==="boolean")return observation.value?(state.language==="zh"?"是":"Yes"):(state.language==="zh"?"否":"No");return observation.value;}
function meta(label,value){return `<div class="meta-item"><span>${label}</span><strong>${value??"—"}</strong></div>`;}
function artifact(tag,target){return `precision-bench-${tag}-${target}.tar.gz`;}
function releaseUrl(tag,target){return `https://github.com/kingfs/PrecisionBench/releases/download/${tag}/${artifact(tag,target)}`;}
function renderDownloads(){const tag=state.data.release;$("#release-downloads").innerHTML=platforms.map(([name,target])=>`<div class="download"><strong>${name}</strong><span>${target}</span><a href="${releaseUrl(tag,target)}">${state.language==="zh"?"下载":"Download"} ↓</a></div>`).join("");const archive=artifact(tag,"aarch64-apple-darwin");$("#install-command").textContent=`curl -LO ${releaseUrl(tag,"aarch64-apple-darwin")}\ntar -xzf ${archive}\ncd ${archive.replace(".tar.gz","")}`;}
function table(cases){return `<div class="table-wrap"><table><thead><tr><th>${t("table.case")}</th><th>${t("table.path")}</th><th>${t("table.type")}</th><th>${t("table.size")}</th><th>${t("table.rate")}</th><th>${t("table.latency")}</th><th>CV</th><th>${t("table.samples")}</th></tr></thead><tbody>${cases.map(item=>`<tr><td>${item.id}</td><td>${item.backend||"—"}<div class="type-line">${item.device_group?.toUpperCase()||""} · ${item.workload||item.category}</div></td><td>${item.storage_datatype||"—"}<div class="type-line">${item.compute_datatype||"—"} → ${item.accumulator_datatype||"—"}</div></td><td class="numeric">${item.workload_size||"—"}</td><td class="numeric">${Number(item.metric_value).toFixed(3)} ${item.metric_unit||""}</td><td class="numeric">${Number(item.median_wall_ms).toFixed(3)} ms</td><td class="numeric">${(Number(item.coefficient_of_variation)*100).toFixed(2)}%</td><td class="numeric">${item.samples}</td></tr>`).join("")}</tbody></table></div>`;}
function render(){if(!state.data)return;const device=state.data.devices[state.device];if(!device)return;renderDownloads();const order=Object.keys(groups).filter(key=>device.cases.some(item=>item.result_group===key));const select=$("#group-select");select.innerHTML=[`<option value="all">${state.language==="zh"?"全部分组":"All groups"}</option>`,...order.map(key=>`<option value="${key}">${groups[key][state.language][0]}</option>`)].join("");select.value=state.group;const context=device.execution_context||{};$("#device-meta").innerHTML=meta(state.language==="zh"?"芯片":"Chip",device.chip)+meta(state.language==="zh"?"内存":"Memory",formatMemory(device.memory_bytes))+meta(state.language==="zh"?"系统":"System",device.operating_system)+meta(state.language==="zh"?"供电":"Power",valueOf(context.power_source))+meta(state.language==="zh"?"低电量模式":"Low Power Mode",valueOf(context.low_power_mode));const visible=order.filter(key=>state.group==="all"||state.group===key);$("#results-groups").innerHTML=visible.map(key=>{const [title,description]=groups[key][state.language];const cases=device.cases.filter(item=>item.result_group===key);return `<section class="result-group"><div class="group-heading"><h3>${title} <span class="type-line">${cases.length}</span></h3><p>${description}</p></div>${table(cases)}</section>`;}).join("");const count=device.cases.filter(item=>state.group==="all"||item.result_group===state.group).length;$("#results-note").textContent=state.language==="zh"?`共展示 ${count} 个已验证 case。原始 JSON 是权威数据。`:`Showing ${count} validated cases. Raw JSON remains authoritative.`;$("#terms-list").innerHTML=terminology[state.language].map(([term,meaning])=>`<dt>${term}</dt><dd>${meaning}</dd>`).join("");}
function setLanguage(language){state.language=language;document.documentElement.lang=language==="zh"?"zh-CN":"en";document.querySelectorAll("[data-i18n]").forEach(node=>node.innerHTML=t(node.dataset.i18n));$("#language").textContent=language==="zh"?"EN":"中文";$("#language").setAttribute("aria-label",language==="zh"?"Switch to English":"切换到中文");render();}
async function start(){try{const response=await fetch("data.json");if(!response.ok)throw new Error(`${response.status}`);state.data=await response.json();$("#device-select").innerHTML=state.data.devices.map((item,index)=>`<option value="${index}">${item.chip} · ${formatMemory(item.memory_bytes)}</option>`).join("");$("#build-info").textContent=`${state.data.release} · ${String(state.data.revision).slice(0,7)}`;$("#device-select").addEventListener("change",event=>{state.device=Number(event.target.value);state.group="all";render();});$("#group-select").addEventListener("change",event=>{state.group=event.target.value;render();});$("#language").addEventListener("click",()=>setLanguage(state.language==="zh"?"en":"zh"));setLanguage("zh");}catch(error){$("#device-meta").innerHTML=`<p class="error">Unable to load benchmark data: ${error.message}</p>`;}}
start();
