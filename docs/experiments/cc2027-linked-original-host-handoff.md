# FusionScope：原 AMD / Intel 主机逐实例关联实验复跑

> 2026-12-02 状态更新：两台原机现均已完成本文件的固定协议。完整结果、控制实验和限制见 [CC-LINK-01 结果](cc2027-linked-original-host-results.md)。以下保留 11 月 30 日原交接说明；其中“尚未推送”“原机尚未运行”等描述属于交接时状态，不代表当前进度。

请在原学校 AMD Threadripper PRO 9975WX 和原公司 Intel Xeon Gold 6426Y 上，各完整运行一次本文件中的 CPU 实验。目标是为每次实际计时的 executable 保存可核验的编译产物关联，同时计时完整请求。无需 GPU；无需重跑整个论文的所有 benchmark。

这是已经完成的本地 VM 补测的原机复跑，包含同样的三个请求、同样的输入、重复次数和判断规则。原机应生成新目录、新时间戳与新实例记录，保留过去的数据。

## 1. 实际要跑的内容

### A. 主实验

| 请求 | 输入与返回内容 | Scoped 目标 | 每进程预热 / 正式轮数 | 新进程数 | 每进程独立编译且计时的实例 |
| --- | --- | --- | --- | ---: | ---: |
| MaxAbs large/heavy | 辅助输入 1536×1024，独立 primary 输入 1536×1024；返回 primary 与逐行绝对值最大值 | 上游 `wrapped_reduce-window` 和已串行的 `wrapped_reduce`，分别 cap=1 | 8 / 32 | 5 | 5 |
| Moments large/heavy | 同样的输入尺寸；返回 primary、逐行和、平方和 | 原有 unique-auxiliary selector 选择的归约，cap=1 | 8 / 32 | 5 | 4 |
| BERT attention s128 | BERT-Tiny，4 个 128-token 序列；完整 token embedding + 两层模型，返回 hidden state 和 8 个 attention counts | 原有 unique-auxiliary selector 选择的归约，cap=1 | 12 / 64 | 5 | 4 |

每个请求都有以下 lanes：

1. **Native**：原生任务分配。
2. **Native-repeat**：相同配置独立重新编译，检查本地编译稳定性。
3. **Pass-off**：全局关闭 `cpu-parallel-task-assigner`。
4. **Scoped**：只把指定 fusion 的任务提案限制为 1，保留其他提案。MaxAbs 有两个单独的 Scoped 实例。
5. **alias-a / alias-b / alias-c**：直接调用同一个 Native executable，用于估计本次计时的经验噪声阈值；不是三个独立编译。

完整主面板是 **15 个新进程、65 个独立编译且计时的实例、4,640 个原始时间样本**：
MaxAbs 1,280 个、Moments 1,120 个、BERT 2,240 个。发现目标和准备模型 reference 的编译另计。

### B. 捕获开关对照

三个请求各再跑 **5 个新进程**，预热与正式轮数与主实验相同。
每个进程独立编译 no-dump Native 和 captured Native，并运行三条 no-dump Native aliases。
检查 captured object 的完整字节也存在于 no-dump executable 的 serialization，再测量 captured minus plain 的完整请求差值。

该面板共 **15 个进程、30 个计时实例、3,200 个原始样本**，单独报告，不能和主面板混算。

### C. 环境预检

正式采集前，入口先运行一次 MaxAbs window cap 预检，确认 cap 确实生效且 terminal 已串行。
这次运行的 3 个实例和 6 个单轮样本不计入上述正式面板。
预检不能用于挑选稳定、效果大的进程。代码审计拒绝会保留；环境补丁无效则停止并报告。

**每台主机完整计划：1 次环境预检 + 15 个捕获对照进程 + 15 个主实验进程。**
两台都完成且均通过时，共 190 个正式计时实例、15,680 个正式样本，另有两次预检。

## 2. 计时与审计规则

- 每个实例只编译一次；保留该 executable 与 runtime handle。
- 保存输入和编译器二进制 hash、StableHLO、优化后 HLO、LLVM、objects、可执行序列化、进程/实例 UUID。
- 验证该实例的每个被审计 object 的完整 payload 存在于其 serialization。
- Scoped 的非目标函数/对象和非目标任务提案必须保持符合审计契约；Native-repeat 与已串行控制必须代码相同。
- 直接调用保留的 executable，并通过 `jax.block_until_ready(executable(*inputs))` 同步所有输出。
- 编译、导出、hash、读取 dump 和准备 reference 都在计时区间之外；输入和参数在请求期间驻留。
- 各轮打乱 lane 次序；每个请求有五个独立 OS 进程。synthetic seed 为 71103–71107，进程内固定。
- 计时后复核 handle、HLO、产物和 affinity。
- reduction 数值比较为 atol=2e-4、rtol=3e-5。BERT native 先与导出的框架 reference 比较，所有 lane 再与经过验证的 native 结果比较；浮点 atol/rtol=3e-4，counts 必须精确一致。

先求每进程每 lane 的 latency median，再求进程内差值，最后求五个进程差值的 median。
局部效应为 Scoped−Native；残差为 Pass-off−Scoped。
分别聚合的 median 不要求相加相等。

Floor 是六组 Native/alias 配对差各自跨进程 median 的绝对值最大值。
主实验的“已分辨效应”需要：每个实例均有相应代码变化、绝对 median 大于 floor、至少 4/5 进程同号。
捕获对照使用同样的时间判据，但不要求代码改变。
完成但未超过判据的结果保留为 unresolved；已串行/代码相同的控制不得当作已分辨任务分配效应。
审计失败的进程不丢弃，不只选择稳定子集，也不把缺失或未分辨结果填为零。

## 3. 环境、输入和代码

优先使用原机已有的 **Python 3.12 + 已应用 cap patch 的 JAX/jaxlib 0.9.0.1 环境**。
普通 pip 发布版 jaxlib 不包含这个补丁，不能代替。

- XLA revision：`bb760b047bdbfeff962f0366ad5cc782c98657e0`。
- 仅应用 `patches/xla/fusion-partition-cap.patch`；不得启用另一 partition-policy patch。
- AMD 默认 affinity：**20,21,22,23**。
- Intel 默认 affinity：**24,25,26,27**。
- 这些编号来自原实验记录。入口会检查 CPU 型号、核是否在线、是否为四个不同物理核、是否同一 socket，并记录实际主机环境。
- 不要求服务器只有四个 CPU，也不要求内存只有 4 GiB。旧 VM 的总 CPU/内存检查只对旧 VM 计划适用。
- 同一主机的本轮采集顺序执行；不要与编译器构建或其他本项目实验并行争用这四个核。共享机器的其他负载条件照实记录。

包内固定输入：

`assets/requests-replication/bert-b4-s128.npz`

SHA-256：
`c9e170b9ca97d970db01ddcb179aaa1fc082ad42ecd14805eee6ca5f5ff744fc`。
它是上轮 VM 补测实际使用的导出，已包含权重、token 和 reference；**运行时不需要 PyTorch、Transformers，也不需要重新下载模型**。
其模型源与历史模型相同，但不是历史 NPZ 的逐字节恢复，因此这次复跑使用该固定文件，不混用旧文件。

若一定要另跑原历史 NPZ，把它作为另一个预先声明的输入 cohort：计划和 sidecar 都要记录实际 SHA-256，并单独输出；不要覆盖本轮输入。
若原核编号不再可分配，先在包外复制并修订 JSON 计划，记录原因和实际核列表，再用 `--plan /absolute/path/amended-plan.json` 运行。不要修改包内文件来绕过 manifest。

## 4. 最短执行命令

把 ZIP 传到两台原机，解压到**新的独立目录**，进入包含 `fusionscope/` 和 `scripts/` 的目录。
下面 `PY` 必须改为原机打过 cap patch 的 Python 绝对路径；不要使用本地 Windows 的 .venv。

AMD：

```bash
PY=/absolute/path/to/original-patched-env/bin/python
"$PY" -B -m scripts.run_cc_linked_original_host --host amd --check-only
"$PY" -B -m scripts.run_cc_linked_original_host --host amd --out ../linked-amd-20261130-r1
```

Intel：

```bash
PY=/absolute/path/to/original-patched-env/bin/python
"$PY" -B -m scripts.run_cc_linked_original_host --host intel --check-only
"$PY" -B -m scripts.run_cc_linked_original_host --host intel --out ../linked-intel-20261130-r1
```

`--check-only` 只检查文件、硬件和配置，不编译和计时。
正式入口自动绑定该进程及其子进程，设置 CPU 后端和线程环境，然后依次运行预检、捕获对照、主实验、离线 replay 和汇总。
若输出目录已存在，程序拒绝覆盖。后续重复用 r2 等新名字。

这些复跑改动尚未推送到 GitHub；**请使用交付 ZIP，不要只拉取远端旧分支**。

## 5. 可选：没有原补丁环境时

包内 `runtime/` 附带上轮成功测量使用的 CPU wheel：
`jaxlib-0.9.0.1.dev0+selfbuilt-cp312-cp312-manylinux_2_27_x86_64.whl`。
仅适用于对应 Python 3.12 / Linux x86_64 平台。优先复用原环境；若采用这个 wheel，实际二进制身份仍会写入新记录。

在独立环境安装，不覆盖原环境：

```bash
python3.12 -m venv ../linked-cpu-env
PY="$(cd ../linked-cpu-env && pwd)/bin/python"
"$PY" -m pip install --no-deps \
  runtime/jaxlib-0.9.0.1.dev0+selfbuilt-cp312-cp312-manylinux_2_27_x86_64.whl \
  jax==0.9.0.1 numpy==2.3.5 scipy==1.18.1 ml_dtypes==0.7.0 opt_einsum==3.4.0
"$PY" -c 'import jax, jaxlib; print(jax.__version__, jaxlib.__version__, jax.default_backend())'
```

这些依赖可从机器的已有 pip cache 或包源获取。真实 wheel 版本含 `dev0+selfbuilt`，
与发布版 JAX 的 pip 依赖表达式存在标签冲突，因此这里显式安装所有固定依赖并使用 `--no-deps`；
不改写版本元数据。JAX 的运行时版本检查和补丁预检仍须通过。这个组合已完成本地 VM 的全部正式测试，不等于已在原机验证。

wheel SHA-256：
`1b4a84b39de62056cf2ccf688d82315899e77d53b0b26bbf42d0aa3dce5b26fe`。
若平台不兼容，保留安装错误，使用原补丁环境或包内固定源码构建脚本；不要换成无补丁 wheel 后继续计时。

## 6. 完成后请返回什么

正式采集启动后，入口会在输出目录旁生成：

```text
linked-amd-20261130-r1.tar.gz
linked-amd-20261130-r1.tar.gz.sha256
linked-intel-20261130-r1.tar.gz
linked-intel-20261130-r1.tar.gz.sha256
```

请把**整个压缩包与校验文件**交回，不只给截图或几个平均时间。
包中包含：`completion.json`、`analysis.json`（能够汇总时）、`launch.json`、`driver.log`、
`raw/plan.json`、源码快照、逐进程日志、所有原始 timing arrays、binding manifests、LLVM/object/HLO 与 executable serialization。
审计拒绝或采集失败也会保留并打包；不要删除这些记录。强制 kill 或机器断电可能来不及打包，此时保留整个输出目录。

正常通过时，`completion.json` 为 `complete`；主面板计数应为 15 / 65 / 4640，捕获对照为 15 / 30 / 3200。
存在代码审计拒绝时，会报告 `collected_with_rejections`，不是自动重试直到“通过”。
系统/配置错误和中断必须保留原因；漏采不算完成，修复后以新目录完整重跑，原失败目录一起保留。

独立复核命令（在解压的代码包目录运行）：

```bash
"$PY" -B -m scripts.run_cc_linked_replication --verify --out ../linked-amd-20261130-r1/raw
"$PY" -B -m scripts.summarize_cc_linked_replication --raw ../linked-amd-20261130-r1/raw --out ../linked-amd-20261130-r1/rechecked-analysis.json
```

Intel 替换相应目录名即可。若返回包已生成，后续检查输出不要当作原 manifest 内的文件；保留原包。

## 7. 本地已经完成的结果，供理解实验

以下是 Intel i5-13420H 上四-vCPU VM 的结果，单位为微秒。它们不是原机应达到的目标值或验收阈值。

| 目标 | Native tasks | Scoped−Native | Pass-off−Scoped | Floor | 状态 |
| --- | ---: | ---: | ---: | ---: | --- |
| MaxAbs window | 2 | 344.5 | 270.3 | 38.0 | 局部减速已分辨 |
| MaxAbs terminal | 1 | 13.6 | 597.0 | 38.0 | 已串行、代码相同控制 |
| Moments | 4 | 1029.1 | 144.8 | 27.5 | 局部减速已分辨 |
| BERT attention | 2 | -17.7 | 842.4 | 56.2 | 局部效应未分辨 |

捕获减 plain 的 median：MaxAbs 3.1、Moments 19.3、BERT -7.6 微秒；对应 floor 为 29.3、17.6、81.8。
Moments 捕获对照超过判据，因此不能假定捕获对所有程序都没有计时影响。
Native-repeat medians 分别为 -1.5、-11.1、-19.2 微秒，均低于对应主面板 floor。

原机结果按各自的实际 native proposal、代码变化和 floor 解释；预期效应方向或数值不作为保留/重跑条件。
本轮复跑覆盖这三个请求和上面的全部对照，不包含完整 NPBench、所有模型、部分 cap 曲线或 GPU 实验。
