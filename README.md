# LLM Serving Regression

**配置改完以后，短请求的尾延迟还能达标吗？** 用同一份长短混合负载对照两组推理服务配置，提交逐轮证据、验收判断和复跑方法。首个案例围绕 vLLM 的 `max_num_batched_tokens`，观察放宽批处理 token 预算后，响应速度、吞吐和错误率如何变化。

> **English.** A reproducible before-and-after acceptance check for LLM serving changes. Run vLLM's serving benchmark on a pinned mixed-length workload, preserve per-request evidence, and decide whether the candidate meets latency, throughput, and error-rate gates.

## 首组实测

单张 DCU、FP16、vLLM 0.21 系版本、固定的 SmolLM2-135M-Instruct 模型。把 `max_num_batched_tokens` 从 **128** 调到 **512**。每个负载点做两轮配对，交换基线和候选的运行次序。每轮使用同一组 96 个合成请求，其中 72 个短请求和 24 个长请求，成功请求都生成 16 个 token。

- **8 请求/秒，通过。** 短请求 P95 首 token 延迟的跨轮中位数约 **412 → 121 毫秒**，低于预设的 500 毫秒验收线。
- **32 请求/秒，未通过。** 输出吞吐约 **173 → 202 token/秒**，提高约 **17%**。短请求 P95 首 token 延迟仍约 **4.09 秒**。

![单卡实测，纵轴为对数刻度。两组配置在 8 请求每秒均低于 500 毫秒，在 32 请求每秒均超过 500 毫秒。](reports/accelerator/latency.png)

[逐轮验收报告](reports/accelerator/report.md) · [逐请求数据](reports/accelerator/runs) · [实测配置](examples/accelerator/study.json)

用已有数据重生成报告和图，Python 本机即可。图需要 Matplotlib。

```console
python regression.py report --study examples/accelerator/study.json --runs reports/accelerator/runs --output out/accelerator.md
python plot.py --study examples/accelerator/study.json --runs reports/accelerator/runs --output out/accelerator.png
```

速率指客户端投放速率。该实验是两档短时负载的验收试验，持续承载能力还需要更长时间和更多负载点验证。

在兼容的 vLLM 0.21 系 DCU 环境中，可使用已下载的[固定模型快照](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/ee72e5415c002e8fc0566a191a07c0b2b708875a)复跑。选择一张空闲卡和可用的回环端口。配置文件固定了标准 GPU worker、每轮请求数和验收阈值。

```bash
python examples/run_study.py --study examples/accelerator/study.json \
  --model /path/to/model/snapshot --output out/accelerator
```

## 快速体验

报告和测试只用 Python 3.10+ 标准库。[样例验收报告](reports/demo/report.md)和[样例图](reports/demo/latency.png)展示通过、失败和阈值的呈现方式。演示使用人工生成的计时数据。

```console
python examples/demo.py out/demo
python -m unittest discover -s tests -v
```

生成的 `out/demo/report.md` 包含逐轮结果和各负载点的判断。绘图需要 Matplotlib，数据直接来自同一批样本。

```console
python plot.py --study out/demo/study.json --runs out/demo/runs --output out/demo/latency.png
```

## 实测方法

1. 在 [study.json](examples/accelerator/study.json) 固定模型、版本、设备、配置差异、到达速率和验收阈值。与验收方约定阈值后开始跑。
2. 生成一份确定性的合成长短请求，同一文件用于基线和候选。用 vLLM 自带的 [`bench serve`](https://docs.vllm.ai/en/stable/cli/bench/serve/) 发送请求。保留输入长度、输出 token 数、首 token 时间和失败标记。端点地址、请求正文、生成内容和错误正文留在采集侧。
3. 每个负载点至少做两轮配对对照，交换运行次序。报告按轮计算短请求的 P95 首 token 延迟（TTFT），再展示跨轮变化。候选同时满足延迟绝对阈值、相对基线的吞吐阈值和失败率上限，才算通过。配对结论矛盾时标为 `INCONCLUSIVE`。

短、长分组按模型 tokenizer 的实际输入 token 数划分。TTFT 包括客户端观察到的等待和首 token 生成，P95 只用成功的短请求，失败率覆盖全部尝试。吞吐按成功请求的输出 token 数除以整轮压测时长。相同随机种子固定计划到达序列，实际到达仍受运行环境影响。

`regression.py report --check` 适合接入验收脚本。各负载点均通过时退出码为 0，失败或无定论时为 1，输入不完整或无法比较时为 2。有效报告在返回验收结果前写入磁盘。

### 单机 CPU 复现

在兼容 Linux 下准备 vLLM 0.19.0 CPU 版及 `bench` 依赖。模型使用 [SmolLM2-135M-Instruct 的固定快照](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/ee72e5415c002e8fc0566a191a07c0b2b708875a)。填入已下载的模型目录和新建的输出目录。

```bash
VLLM_CPU_OMP_THREADS_BIND=0-3 VLLM_CPU_KVCACHE_SPACE=1 python examples/run_study.py \
  --study examples/cpu/study.json --model /path/to/model/snapshot --output out/cpu
python plot.py --study examples/cpu/study.json --runs out/cpu/runs --output out/cpu/latency.png
```

脚本在回环地址启动服务，依次跑两个配置，并在退出时关闭它启动的进程。CPU 包安装方式、OpenMP 依赖与硬件要求见 [vLLM CPU 文档](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/)。`regression.py capture --help` 也支持分别采集已经启动的受测服务。

## 接下来验证

- 在 8 和 32 请求/秒之间加测中间负载，延长观察窗口，并用同配置重复测量估计尾延迟波动。
- 当短请求尾延迟上升时，加入服务端排队与 prefill 指标，检验瓶颈归因。
- 在另一套推理环境复测同一份负载，检查结论能否迁移到其他设备和框架构建。

算子侧的实验与方法见 [Paged KV Cache Lab](https://github.com/rain1311085232-del/paged-kv-lab)。
