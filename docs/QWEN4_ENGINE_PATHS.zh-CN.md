# Qwen4-35B-A3B：strata 与 strata-poly 两条引擎路径及实测

[English version](QWEN4_ENGINE_PATHS.md)

本页比较 Qwen4-35B-A3B（`qwen4exp`）目前存在的两套实现：

- **本分支**（[PR #430](https://github.com/simplexai-labs/PolyStrata/pull/430)，`qwen4-35b` @ `52c562ff0`）：
  将模型适配到既有的 **strata 引擎路径**——以 `-DSTRATA_GEOMETRY=q4_lite` 构建的 `strata` 二进制、
  预处理的 trunk 视图与 native pack、外部 Q8_0 MTP 草稿运行时，以及固定的 `--spec 2` 验证窗口。
  适配本身见 [QWEN4.md](QWEN4.md)。
- **上游 main**（@ `df2c3ff30`）：**strata-poly 引擎**上的原生 Qwen4 实现
  （`engine/src/poly/qwen4.cpp`），直接读取出版的双分片 GGUF，用文件内嵌的 MTP 块做草稿，
  并以自适应策略逐轮选择验证窗口。

两个仓库都包含两套引擎家族；差别在于哪一套服务 Qwen4，以及模型如何为其做准备。本页记录路径差异与同机测量快照，**不宣称任何一条路径更优**。上游实现仍在演进（例如 [#440](https://github.com/simplexai-labs/PolyStrata/pull/440) 的 PLE 逐行 O_DIRECT 读取仍 open，BasinKV 稀疏 KV 卸载已落地），其数字可能变化。本文全部测量均在同一台 RTX 3080 Ti 12 GB（sm_86）、46 GB 内存、Linux、CUDA 12.8 上完成，单请求串行，量化为 Unsloth UD-IQ4_XS——两条路径使用同一份出版 GGUF 文件。

## 两条路径

| 维度 | 本分支（strata 路径） | 上游 main（strata-poly 路径） |
| --- | --- | --- |
| 引擎二进制 | `strata`（`-DSTRATA_GEOMETRY=q4_lite`） | `strata-poly` |
| Qwen4 代码 | `engine/src/program/generate.cpp`、`engine/src/split/`、`engine/src/core/layer.cpp` 适配 | `engine/src/poly/qwen4.cpp` / `.cu`，原生 `qwen4exp` 前向 |
| 模型加载 | 40 层 trunk 视图（`tools/qwen4_split_gguf.py`）→ native pack（`tools/iq_pack.py`），以 `--pack` / `--native` 传入 | 出版双分片 GGUF 直接 mmap（`--model`），无需重打包 |
| 融合投影 | **按量化字节行**拆分为独立张量（不重量化） | 以融合形式原生读取（`attn_qkv_gate`、`ssm_beta_alpha`、`*_down_inject`） |
| PLE n-gram 表 | 出版第二分片单独作为 `--ple-gguf` 传入 | poly 引擎从出版分片读取；[#440](https://github.com/simplexai-labs/PolyStrata/pull/440)（open）将其改为逐行 O_DIRECT 读取 |
| 专家 profile | `tools/make_profile.py --n-layer 40` → `expert-profile.bin` | setup 准备 → `expert-profile.txt` |
| MTP 权重 | 独立 Q8_0 sidecar（`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`，1.87 GiB）→ 草稿运行时（`tools/mtp_qwen4_rt.py`），以 `--mtp` 传入；trunk 词表去重后占 907 MiB VRAM（去重前 1,938 MiB） | 出版 UD 文件内嵌的 `blk.40`：Q5_K 矩阵、F32 norm、BF16 indexer；自动加载，无需开关 |
| MTP attention | indexer/QSA 路径**已实现**——转换 sidecar 的 `blk.40.indexer.*`，块打分 → top-k → 只注意选中单元；`STRATA_MTP_INDEXER=0` 保留稠密近似（[详情](QWEN4.md#the-mtp-drafters-indexer-mtp-qsa)） | 保留 indexer/QSA 路径（`blk.40.indexer.*` 按 trunk attention 块方式加载） |
| 验证窗口 | `--spec 2` 固定上限；`--spec-min-p` 保持 `0.0`；可用 suffix drafter | 不传 `--window` 时引擎为该模型解析出默认上限 **8**（GDN 循环状态；`snaps_spread()` 为 true，因为 `full_snaps_` 只在 DFlash2 路径置位）；自适应 `DraftPolicy` 随后逐轮选择窗口大小 |
| KV / 内存 | `--kv-grow`：仅为实际到达的 cell 分配 KV | `--conversation-cache-mib auto`（8 GiB，本测试最多 4 个驻留会话）；BasinKV 卸载可用，但被测配置未启用 |
| MTP 默认采样 | Qwen4（`pre="qwen4"`）请求未显式指定采样时使用**模型卡**采样（本分支的改动） | #3354 规则：MTP 请求未显式指定采样时保持 **greedy**（`serve/server.py`，`mtp_greedy`） |
| 模型别名 | runner 将 `aliases` 写入运行配置 | serve 支持 `aliases`（#297）；qwen4 setup 不写别名 |

共享部分：出版 GGUF 文件、服务接口（OpenAI 与 Anthropic API），以及逐字节一致的 `engine/include/strata/spec/draft_policy.hpp`——自适应草稿策略及其成本学习器。两条路径的差别在于给该策略的上限、以及喂给它的草稿模型，而非策略代码本身。

## 测量 1：窗口上限（上游内部，受控实验）

同一上游栈、同一 harness sweep（7 个请求，各生成 256 tokens，prompt 为 1,017 / 1,023 / 1,023 / 31,718 / 32,765 / 65,499 / 130,652 tokens，全部冷读），分别以默认窗口和添加 `--window 2` 的变体配置运行。限窗变体记录了两遍。接受率按草稿 token 计，来自 serve 日志的 `drafts accepted X of Y` 行。

| 运行 | 接受率 | 平均 decode | 每轮提交 token 数 | 每 256 token 的验证轮数 |
| --- | ---: | ---: | ---: | ---: |
| 默认（自适应，上限 8） | 942/1281 = **73.5%** | **154.4 tok/s** | ~2.11 | ~121 |
| `--window 2` 第一遍 | 785/955 = **82.2%** | **152.4 tok/s** | ~1.78 | ~144 |
| `--window 2` 第二遍 | 786/923 = **85.2%** | **148.2 tok/s** | ~1.78 | ~144 |

逐请求 decode（tok/s）：

| Prompt tokens | 默认 | w2 第一遍 | w2 第二遍 |
| ---: | ---: | ---: | ---: |
| 1,017 | 148.1 | 146.8 | 124.6 * |
| 1,023 | 170.1 | 167.1 | 170.6 |
| 1,023 | 172.0 | 173.9 | 162.3 |
| 31,718 | 159.7 | 150.4 | 154.6 |
| 32,765 | 165.4 | 160.9 | 161.1 |
| 65,499 | 150.6 | 146.5 | 144.6 |
| 130,652 | 114.9 | 121.4 | 119.6 |

\* 第二遍 1,017-token 请求的 prefill 也比平常慢 14 倍（6,326 ms @ 160.8 tok/s，其余各遍约 450 ms @ 约 2,250 tok/s）。这指向该请求期间的机器级争用，而非窗口设置；该点保留在表中并标注，不静默剔除。

这说明：

- **把窗口上限压到 2，接受率从 ~73.5% 升至 ~82–85%。** 上限把更深、置信度更低的草稿从分母中去掉了；两遍运行的草稿模型是同一个 Q5_K 内嵌块。
- **限窗没有改善 decode——平均反而下降 ~1–4%。** 自适应策略每验证轮提交 ~2.11 个 token，限窗后 ~1.78：轮数多 ~18%，每轮便宜 ~16%（在 1,017-token 请求上为 14.2 ms vs 11.9 ms 每轮）。两个效应几乎抵消，净小幅亏损。
- **在 130,652 tokens 上限窗反而快 ~6%**（114.9 → 121.4/119.6 tok/s）：在超长 KV 上验证深窗口的成本更高，浅窗口在那里获胜。
- 接受率与 decode 吞吐是不同的目标。共享的自适应策略优化的是学习到的每轮成本（tokens/s），而非接受率；更宽上限下更低的接受率，是策略把草稿 token 花在仍然划算的地方。

## 测量 2：跨路径（观察性，非受控 A/B）

本分支自己的 serve 日志，同机、同一份 UD-IQ4_XS 文件、同一 harness 的 prompt 尺寸（那边生成 128 tokens，上面是 256），两边均冷读：

| Prompt tokens | 本分支 prefill | 上游 prefill |
| ---: | ---: | ---: |
| 1,017 | 2,262–2,329 tok/s | 2,181–2,290 tok/s |
| 31,718 | 3,884–3,905 tok/s | 2,357–2,385 tok/s |
| 65,499 | 3,704–3,731 tok/s | 2,094–2,169 tok/s |
| 130,652 | 3,466–3,516 tok/s | 1,819–1,887 tok/s |

Decode：本分支在这些请求上测得 147.4–178.9 tok/s（逐请求接受率 69.9–92.4%）；上游默认窗口 sweep 测得 114.9–172.0 tok/s。在出货的 131,072 上下文下的专家驻留：本分支将 10,240 个 trunk 专家中的 3,305 个保持在 VRAM，另加 1,915 MiB 草稿（见 [QWEN4.md](QWEN4.md)）——这是 **trunk 词表去重之前**的快照，去重后同上下文下草稿已降至 907 MiB、初始驻留升至 3,941；上游日志报告 10,496 个路由专家中的 4,796 个驻留在 7.6 GiB（其计数包含内嵌草稿块），结束时剩余 723 MiB 空闲。

**这些跨路径数字带有真实的 caveat：**

1. **默认验证采样不同。** 本分支对未显式指定采样的 Qwen4 MTP 请求应用模型卡采样；上游让此类请求保持 greedy（#3354）。除非 harness 显式钉住采样，两条路径的接受率与 decode 是在不同验证制度下测得的。prefill 不受采样影响。
2. **生成长度不同**（128 vs 256 tokens）、会话不同；固定成本的摊销方式不同。
3. **单卡、单量化档、单请求串行。** 本文任何结论都不能外推到其他硬件。
4. **没有消融实验。** 把 prefill 差距归因于 native pack 布局与 CPU prefill 分担（`--prefill auto`）对比 poly mmap 路径，是对两条代码路径的静态分析，不是已验证的原因。

长 prompt 下的 prefill 差距（31K–131K 约 1.5–1.9 倍，两边均冷读）是这些观察中最稳健的，因为它不依赖采样制度。decode 与接受率的比较只是方向性参考点，不是同等条件下的裁决。

## 分析

- **两条路径的接受率差距主因是窗口深度，而非草稿精度。** 在上限同为 2 时，上游内嵌 Q5_K 草稿接受率 82–85%（greedy 验证）——与本分支 Q8_0 sidecar 在 `--spec 2` 下的区间相同（其自身 serve 制度下 ~82%；[QWEN4.md](QWEN4.md#speed) 中 teacher-forced greedy 为 0.703）。默认上限下的 73.5% 是自适应策略更深轮次的产物，测量 1 表明它换来的是吞吐而非质量损失。因此本快照**不**支持"Q5_K 内嵌草稿本质上差于 Q8_0 sidecar"的说法。
- **草稿精度与 VRAM 及驻留之间存在权衡。**上面快照中 Q8_0 sidecar 占 1,915 MiB VRAM；trunk 词表去重后已降至 **907 MiB**（改动前同卡同配置实测 1,938 MiB），因此与内嵌 Q5_K 块的差距已比该快照显示的小得多。内嵌块仍然更小（出版文件中其矩阵为 Q5_K）。在 12 GB 卡上，这个差额转化为 trunk 专家驻留。在一切都放得下的卡上，权衡不同。
- **本分支现在也跑 indexer。** sidecar 的 `blk.40.indexer.*` 张量已转换，草稿层跑与 trunk 相同的块打分 / top-k 选择，因此 dense-attention 近似不再是本分支的限制，而是可选项（`STRATA_MTP_INDEXER=0`，或 sidecar 本身没有这些张量）。在同一台机器的 64K 提示下，indexer 写回答比近似**快 10.8%**（[详情](QWEN4.md#the-mtp-drafters-indexer-mtp-qsa)）。上面同上限的接受率是在近似路径下测的，仍作为该配置的数字成立。
- **本分析没有改变任何一边的默认值。** `--window 2` 变体是上游检出上的诊断配置；本分支照旧出货 `--spec 2`。后续另一项工作依据参考实现与同机 A/B 证据把 `--mtp-hnorm` 定为 `stream`（[详情](QWEN4.md#two-defaults-measured)）；`--spec-min-p` 仍为 `0.0`。

### 多轮长提示如何比较

比较完整预填时，要匹配提示哈希、输出长度，并确认两边复用的 token 数都为零（`timings.cache_n == 0`）。
服务在轮次间常驻时，可以从 SSD 恢复同一提示的检查点。在 RTX 3080 Ti 的 UD-IQ4_XS 测试中，
后续一轮标为“40K 首次”的请求复用了 40,962 个输入 token 中的 40,958 个，只需新算 4 个。
汇总时分别列出完整预填、跨轮恢复和同轮立即重复，并标明每组样本数。

## 剩余问题需要什么来验证

- 跨路径运行中由 harness 在两边钉住采样与生成长度，并重复以约束方差，可把测量 2 变成受控比较。
- 在 strata 路径上做 prefill 分担消融（及 poly 上的等价实验），可检验对 prefill 差距的静态分析归因。
- 上游进行中的工作（#440 的 PLE 读取器、BasinKV 配置）落地后应重测；上面的数字是 `df2c3ff30` 处的快照，不是移动靶。

## 维护方向

`qwen4-35b-dev` 仍是本 fork 自己的高性能路线，并按此维护；上面的数字是一次快照，不是跟随上游的承诺。
上游的其他改进可以在值得其代价时有选择地吸收，把上游 Qwen4 路线做成可选后端也值得研究。
本轮这些都没有做：不合并上游、不实现路线选择参数、不设定定期同步任务。任何性能表述都带上其硬件、配置与负载。

## 参考

- [QWEN4.md](QWEN4.md)——本分支的适配、转换链与速度测量。
- [PR #430](https://github.com/simplexai-labs/PolyStrata/pull/430)——本分支的提交（已关闭）。
- [#440](https://github.com/simplexai-labs/PolyStrata/pull/440)——上游 PLE O_DIRECT 读取器（open）。
- [Niko1221/Strata#7774](https://github.com/Niko1221/Strata/pull/7774)——本分支转换工具所遵循的参考实现。
- `df2c3ff30` 处的上游源码：`engine/src/poly/qwen4.cpp`（内嵌 MTP、融合张量、indexer）、`engine/src/poly/engine.cpp`（窗口默认解析）、`terminal/setup.py`（`QWEN4_FAMILIES`）、`terminal/serve/server.py`（`mtp_greedy`，#3354）。