# Qwen4-35B-A3B：trunk 视图、MTP 层与速度

[English version](QWEN4.md)

本页面向在 Strata 项目自有引擎路径上、用 PolyStrata 运行 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
（35B 混合专家，3B 激活，256 个专家，top-8）的读者。GGUF 架构为 `qwen4exp`：40 个 trunk（主干）层，
其中 30 层是循环层（GDN），10 层是带压缩 KV 选择（QSA）的全注意力层，每个块上还有 hyper-connection。
尺寸与内存需求见 [MODELS.md](MODELS.md)。

关于本 strata 引擎适配与上游 main 原生 `strata-poly` Qwen4 实现的关系——路线差异、默认行为与同机测量快照——见
[QWEN4_ENGINE_PATHS.zh-CN.md](QWEN4_ENGINE_PATHS.zh-CN.md)（[English version](QWEN4_ENGINE_PATHS.md)）。

下面的数字在一张 RTX 3080 Ti（12 GB）上测得。这是一次 12 GB 混合模式运行：约三分之一的专家留在显存，
其余通过 PCIe 从内存读取，所以显存更大的卡会更快。

## 本分支如何适配模型

出版的 GGUF 能被 llama.cpp 读取，但本引擎出厂状态下读不了。必须按以下顺序解决四个不匹配，
每一个都是独立、可测试的改动，而不是对模型的补丁：

```
Unsloth 分片 1（41 个块，融合张量）
        │  1. 几何：41 块 = 40 trunk + 1 个文件内嵌 MTP 草稿模型
        │  2. 分词器：pre "qwen4" = qwen35 切分 + ignore_merges
        ▼
40 层 trunk 视图（qwen4_split_gguf.py，量化字节原样不动）
        │  3. 把四个融合投影拆成内核读取的布局
        ▼
native pack + 均匀专家 profile（iq_pack.py --compat-bf16，make_profile.py --n-layer 40）
        │
        ├── 分片 2 不是 trunk 数据：它是 PLE 表，以 --ple-gguf 传入
        └── MTP sidecar → 草稿运行时（mtp_qwen4_rt.py）→ --mtp … --spec 2
        ▼
serve.server + models.json → OpenAI 与 Anthropic API，配合 --kv-grow 支持 131072 tokens
```

**1. 几何是第一个拦路问题。**`read_geometry` 从编译形状出发（`q4_lite` 声明一个 MTP 层），
所以有意丢弃该键的 trunk 视图继承了 `n_mtp_layers = 1`，按 41 层去对只有 40 项的 `compress_ratios` 计数而被拒绝。
修复是在读键前把该字段重置为 0，按 trunk + MTP 校验比例数组（MTP 块是全注意力），并把 `n_mtp_layers` 从内核形状守卫中移除，
因为它描述的是文件布局，不是内核执行的形状。`q4_lite.hpp` 现在注明它匹配的是出版模型，而不是合成目标。

**2. 分词器是正确性问题，不是速度问题。**`pre_tokenizer_kind` 接受 `qwen4` 作为 `qwen35` 切分的别名，
但 `IGNORE_MERGES` 增加了 `qwen4`。不开它，词表中存在的整个 CJK 片段会被合并规则重建而永远对不上；
约 201 个整词 token 因此不可达。见[分词器一节](#the-tokenizer-qwen4-takes-ignore_merges)。

**3. 张量布局的解决不损失任何一位量化信息。**四个融合张量是沿输出行的拼接，
而这里用到的每种块格式沿输入维度都是自包含的。因此拆分器逐字节复制量化行——没有反量化/重量化往返——
并写出一个元数据只描述 trunk 的 GGUF。`iq_pack.py` 随后打包该视图，并*拒绝*未拆分的文件，所以这个错误不会回来。

**4. 速度来自模型自带的 MTP 块，128K 来自按需增长的 KV。**sidecar 与 `blk.40` 是同一份权重，
重新打包为草稿运行时（drafter runtime）；`--spec 2` 是 12 GB 上的实测最优（[原因](#speed)）。
`--kv-grow` 只为请求实际到达的单元分配 KV，而不是一开始就预留 131072 tokens，
这正是长上下文在这张卡上可负担的原因：3,305 个驻留专家，而不是 3,539 个。

服务层不需要改引擎。`terminal/models.json` 补齐引擎路径推导不出的事实（该配置用 `--native` 而非 `--model` 指名 GGUF），
运行配置携带参数与思考预算。旁边的 `*.shared-settings.json` 可以保存默认输出上限，供不发送该值的客户端使用。
服务端确实讲 Qwen4 自己的思考力度词，并在开着 MTP 时应用其模型卡采样——两者都在[运行服务](#serving-it)一节描述。

**有意不做的：**`qsa_pattn` 快速路径现在在 parity 门禁之后支持 16:2（`G = 8`），而不是不加检查地推导 `G`；
但它仍受 SM60 守卫，所以本几何的生产 sm_86 构建不编译它，服务行为不变。DFlash2 tap 工作没有移植。
两者都在[与 PR #7774 的关系](#relationship-to-pr-7774)一节解释。

## 出版文件里有什么

Unsloth 的 [Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 提供三样东西，引擎分别读取：

| 文件 | 内容 |
| --- | --- |
| `UD-IQ4_XS/...-00001-of-00002.gguf` | trunk **和** MTP 块：`block_count` 41，`nextn_predict_layers` 1，所以 `blk.40.*` 是草稿模型，不是 trunk 层。还有融合投影。 |
| `UD-IQ4_XS/...-00002-of-00002.gguf` | 一个张量 `per_layer_token_embd.weight`（PLE），完全没有元数据。 |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 单独的同一份 `blk.40` 草稿模型，Q8_0，1.87 GiB。 |

这对 pack 有两个后果：

- **trunk 视图。**引擎的几何按 `block_count - nextn_predict_layers` 计层数，MTP 块作为草稿模型加载，而不是第 40 层。
  `tools/qwen4_split_gguf.py` 写出分片 1 的 40 层视图：丢弃 `blk.40.*` 与 `per_layer_token_embd.weight`，
  把 `block_count` 设为 40，移除 `nextn_predict_layers`，把 `attention.compress_ratios` 与
  `attention.recurrent_layers` 截断到 trunk，并移除 `split.*` 键。
- **融合投影。**`attn_qkv_gate`、`ssm_beta_alpha` 与 hyper-connection 的 `*_down_inject` 各是一个张量，
  而引擎期望两个或三个。拆分器**按字节行分离，不重量化**：这里每种块格式（Q8_0、Q5_K、Q4_K、IQ4_XS）
  沿输入维度自包含，所以量化字节的一个输出行切片恰好就是矩阵的量化切片。行顺序就是 llama.cpp `qwen4exp`
  加载器读取的顺序：先 qkv 后 gate，先 beta 后 alpha，先 down 后 inject。宽度来自元数据
  （这里 `state` 128、`group` 16、`inner` 4096），不是常量。

`tools/iq_pack.py` 拒绝仍带融合名字的文件并指向拆分器，所以绝不可能意外地用未拆分分片构建 pack。

## 快速开始
<a id="quick-start"></a>

**一条命令，在全新克隆上：**`./qwen4-run.sh` 检查机器、按需构建引擎、幂等地准备四个产物、
写入运行配置并启动服务。Unsloth 文件还不在磁盘上时用 `./qwen4-run.sh --download`（约需下载 32 GiB），
只跑预检用 `--check`。细节与选项在脚本的 `--help` 里。下面四个手动步骤就是它执行的内容，也仍是调试时的参考。

预检在任何下载或构建之前运行：GPU 0 的**空闲**显存（其他负载可能已占用一部分）、可绑定的服务端口、系统内存，
以及将存放模型与 pack 的文件系统上的空闲磁盘。`--check` 只运行这些检查，什么都不改——不建目录、不建 venv、不写配置。
Python 环境安装完整的 `terminal/requirements.txt`（转换工具需要 `regex` 与 `jinja2`，不只是 `numpy`），
引擎构建以检测到的计算能力为目标（`QWEN4_CUDA_ARCH` 可覆盖）。

产物只有**完整**才会被复用：pack 需要 `native_experts.txt`——它的完成标记，由 `iq_pack.py` 在所有选定专家产物之后
最后发布；MTP 运行时需要 `complete.json`——一份对全部四个文件做过尺寸校验的记录，并写明该运行时是否携带草稿层的
indexer。较早的记录可能缺少 `indexer` 字段，即使运行时已经有这组权重。可在 `dense.txt` 核对四个张量
（`indexer.{q_proj,k_proj,q_norm,k_norm}.weight`），或在引擎启动日志中查找 `the draft layer's indexer`。
启动器会重建旧草稿运行时，生成包含 `indexer` 和 `trunk_vocab: true` 的 schema 2 记录。后一个标记表示草稿模型
共用 trunk 的 embedding 和输出 head，草稿运行时省去了这两份副本。中断运行留下的半成品 pack 或草稿模型会被重建，而不是被拿去服务。运行配置原子写入（先临时文件，再改名），已有的 `*.shared-settings.json`
会被合并：保留你的键，只填补缺失的默认值。

四个步骤，然后运行。`M` 是模型目录，`P` 是 pack 目录。第 1 步会自行创建输出目录，
所以在全新的模型目录里第一条命令就能跑。

```sh
# 1. 40 层 trunk 视图（保留量化字节；~20 GB，需要在原文件旁留出空间）
python terminal/tools/qwen4_split_gguf.py \
    --gguf "$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    --out  "$M/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"

# 2. native pack（--compat-bf16 是必需的：小投影必须以 BF16 到达引擎）
python terminal/tools/iq_pack.py --gguf "$M/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf" \
    --out "$P" --compat-bf16

# 3. 均匀专家 profile：40 层 x 256 专家（make_profile.py 默认是 Flash-Next 的 48）
python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out "$P/expert-profile.bin"

# 4. 把 MTP sidecar 转成草稿运行时（可选，但速度就来自这里）。
#    sidecar 顶层的 token_embd/output 不会被复制：草稿模型从绑定的 trunk 读取这两者。
python terminal/tools/mtp_qwen4_rt.py --gguf "$M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$P/mtp-rt"

# 4b. 或者只用原始 UD-IQ4_XS 第一分片（单源，不需要 sidecar）：blk.40 专家保留存储的 Q5_K 字节
#     （528 MiB，sidecar 为 816 MiB）；dense.bin 仍是同一套 Q8_0 布局。
python terminal/tools/mtp_qwen4_rt.py \
    --gguf "$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" --out "$P/mtp-rt-q5"
```

如果选了第 4b 步，下面的命令用 `--mtp "$P/mtp-rt-q5"`。默认 Q8 草稿的命令如下：

```sh
T="$M/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
./build-q4lite/strata --pack "$P" \
    --native "$T" --native-dense-gguf "$T" \
    --ple-gguf "$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
    --expert-profile "$P/expert-profile.bin" \
    --mtp "$P/mtp-rt" --spec 2 --prefill auto \
    --tokens-file prompt.txt --max-new 256 --greedy --vram-reserve-mib 512
```

三件容易做错的事：

- **`--native-dense-gguf` 里也要指名 trunk 视图。**只给 `--native` 时，引擎会把 `--ple-gguf` 文件加进稠密列表，
  分片 2 于是到达两次；加载因重复张量被拒绝。
- **`--ple-gguf` 是分片 2**，即 PLE 文件，不是 trunk 的另一半。
- **`--expert-profile` 实际上不是可选的。**native IQ pack 需要 `--spec T`（T >= 2）与 `--prefill`，
  不带 profile 的服务已被报告会崩溃（[#7777](https://github.com/Niko1221/Strata/issues/7777)）。

这里使用的构建：

```sh
cmake -G Ninja -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
    "-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual" \
    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
cmake --build build-q4lite --target strata -j"$(nproc)"
```

（`86-real;86-virtual` 是实测的 RTX 3080 Ti；`qwen4-run.sh` 则从 GPU 推导架构。）

### 升级已有安装
<a id="upgrading-an-existing-install"></a>

本次去重之前准备的草稿运行时，在 `dense.bin` 里带着 `token_embd.weight` 与 `output.weight`。加载器从不读这两份副本——
它通过绑定的主模型权重表取 embedding 与 head——所以它们只是显存。在 RTX 3080 Ti（12 GB）上搭配 Q8_0 sidecar 与 UD-IQ4_XS trunk 实测：`dense.bin` 从
1,151,024,128 字节降到 70,335,488 字节，省 1,030.625 MiB；同一配置同一提示词下自动专家预算把初始驻留从 3,307 提到
3,941（KV 增长后 3,089 → 3,723），即多 634 个专家。草稿模型其余部分保持原有字节。

升级已有 pack 时，用新版转换器从现有 Q8_0 sidecar GGUF 重建 `mtp-rt/` 即可（上面的第 4 步）。
沿用原有 trunk 视图、native pack 和专家 profile。也可以交给启动器执行。

**单源 Q5 草稿。** 按第 4b 步从原始 UD-IQ4_XS 第一分片生成 `$P/mtp-rt-q5`。256 个路由专家保留原始 Q5_K 字节（528 MiB）。
转换器写出 9 个 Q8_0 投影，将 6 个超连接源矩阵转为 BF16。dense 文件与 Q8 sidecar 转换产物的布局和大小相同
（70,335,488 字节）。30 个张量中有 13 个逐字节一致，包括全部 4 个 indexer 张量，其余 17 个有差异。

在一张 RTX 3080 Ti（12 GB）上，服务模式的 Q5 草稿层占 619 MiB，去重 Q8 占 907 MiB。
自动驻留由 3,941 个专家槽增至 4,118 个。实际 decode 速度随请求而变。

要用 Q5 提供服务，把 `terminal/strata-qwen4-35b-ud-iq4_xs.json` 复制为 `terminal/qwen4-mtp-q5.json`，
在副本里把 `--mtp` 后面的参数改为 `mtp-rt-q5` 的**绝对路径**。如果原配置旁有同名的
`.shared-settings.json`，也复制一份为 `terminal/qwen4-mtp-q5.shared-settings.json`。用副本直接启动：

```sh
cd terminal
.venv/bin/python -m serve.server --engine strata --config qwen4-mtp-q5.json --host 127.0.0.1 --port 8080
```

启动日志应显示 `native Q5_K/Q5_K`。常规启动器 `qwen4-run.sh` 每次都会重新生成自己的 Q8 配置。

**1. 本分支、新代码已就位：`--build-only`。**不涉及任何 git 同步，所以分支不需要 upstream，
已跟踪文件的本地改动也原样保留。显式指名你的目录：

```sh
QWEN4_MODEL_DIR=/path/to/models/Qwen4-35B-A3B-GGUF \
QWEN4_PACK_DIR=/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40 \
    ./qwen4-run.sh --build-only
```

它准备缺失的产物然后退出，不启动服务。引擎、trunk 视图、pack 与 profile 都完整时，剩下的工作只有重转旧的 `mtp-rt`。
**这个入口还会写入运行配置，并给旁边的 `*.shared-settings.json` 填补缺失的默认值**（保留你已有的键）。
想原样保留自己的运行配置，请改用入口 3。

**2. 跟踪自己远端的干净检出：`--update`。**它把本分支快进到其配置的 upstream，然后**把本次运行的剩余部分交给
目标提交里的 runner**，于是产物按新的完成条件判定，而不是沿用合并前旧副本算出的结论。交接是一次 `exec`：
没有第二次 fetch、没有递归，启动/重启只询问一次。`n`、EOF 或除明确 `y` 以外的任何输入都不动服务。
`--check` 从不同步。detached HEAD、没有 upstream 的分支、已跟踪文件有本地改动、无法快进的历史，
各自给出准确的拒绝提示；不会自动 stash，也不会切分支。

```sh
./qwen4-run.sh --update
```

**已发布的旧脚本无法被新提交追溯修复。**如果你检出里的 `qwen4-run.sh` 早于这次交接改动，
那么跨越本版本的一次 `--update` 在该次运行中仍沿用旧副本的判定。跨这个版本的稳妥做法是两步——
自己先把检出快进，再让新版 runner 准备文件：

```sh
git fetch <你的远端> && git merge --ff-only <你的远端>/<你的分支>
./qwen4-run.sh --build-only
```

若已经跑过旧版 `--update`，按下面的办法查 manifest；仍是 schema 1 的记录，补做同一条 `--build-only` 即可。
这不是从真正上游 main 拉取本 fork 实现的办法。

**3. 手工安装、候选分支，或想原样保留运行配置。**自己跑转换器，在仓库根目录执行，
用装好 `terminal/requirements.txt` 的那个 venv。`M` 是放着 `MTP/` 与 `UD-IQ4_XS/` 的模型目录，
`P` 是放着 `mtp-rt/` 的 pack 目录：

```sh
terminal/.venv/bin/python terminal/tools/mtp_qwen4_rt.py \
    --gguf "$M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$P/mtp-rt"
```

其余一概不动：不写配置，不启动也不停止服务。

**启动引擎前先核对结果**（三条入口都一样）：

```sh
terminal/.venv/bin/python - "$P/mtp-rt" <<'PY'
import json, sys
from pathlib import Path
rt = Path(sys.argv[1])
m = json.loads((rt / "complete.json").read_text(encoding="utf-8"))
print("schema", m["schema"], "| trunk_vocab", m.get("trunk_vocab"), "| indexer", m.get("indexer"))
for name, size in m["artifacts"].items():
    actual = (rt / name).stat().st_size
    print(f"{name}: record {size} B, on disk {actual} B, {'ok' if size == actual else 'MISMATCH'}")
names = [line.split()[0] for line in (rt / "dense.txt").read_text(encoding="utf-8").splitlines() if line.split()]
print("top-level vocab tensors:", [n for n in names if n in ("token_embd.weight", "output.weight")] or "none")
PY
```

`schema` 必须是 **2**、`trunk_vocab` 必须是 **true**，四个尺寸都要与记录相符，`dense.txt` 里不得出现顶层
`token_embd.weight` 或 `output.weight`。`indexer` 取决于源 sidecar 的版本：出版的 Q8_0 文件带有四个
`blk.40.indexer.*` 张量，转出 `true`；没有这些张量的旧 sidecar 转出 `false`，草稿层保留稠密注意力。
两种都是有效记录——这个字段说明的是源文件带了什么。启动器自己的复用判据还额外要求 `indexer` 键存在，
且记录里的源文件名与尺寸和磁盘上的 sidecar 相符。

**想保留旧运行时做 A/B**，就把新的写到它旁边而不是覆盖它，只在另一份测试配置里改 `--mtp`：

```sh
terminal/.venv/bin/python terminal/tools/mtp_qwen4_rt.py \
    --gguf "$M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$P/mtp-rt-dedup"
# 在运行配置的副本里： "--mtp", "$P/mtp-rt"  ->  "$P/mtp-rt-dedup"
```

如果原配置旁有 `<配置名>.shared-settings.json`，启动服务前将它按测试配置名复制一份，确保两边的设置一致。
重新使用原配置即可切回基线。

**转换失败后如何重试。**工具一开始就移除旧的 `complete.json`，在输出目录旁的临时目录里转换，
成功后才用 rename 发布四个产物与记录。所以失败的运行**不留完成记录**——旧的 `complete.json` 不会被保留——
即使先前四个文件还在，该目录也不是一套完整产物。再跑一次同一条命令即可发布完整产物集；
绝不要在缺少记录的目录上启动引擎。

**正在运行的引擎会一直用它已加载的权重。**替换文件不会改变在跑的实例，它在你下次加载时才读取新运行时。

## 运行服务
<a id="serving-it"></a>

运行配置是 `terminal/strata-qwen4-35b-ud-iq4_xs.json`；`terminal/models.json` 补齐引擎路径无法从 `--model` 参数
推导的注册事实（该配置用 `--native` 指名文件，由 PolyStrata 引擎的主参数循环读取——`--model` 只被 qwen35moe
家族预扫描识别）。

该配置**不在仓库里**：`.gitignore` 排除 `/terminal/strata-*.json`，因为它记录的是某一台机器上的路径。
把下面内容保存为 `terminal/strata-qwen4-35b-ud-iq4_xs.json`，其中 `/path/to/packs/` 与 `/path/to/models/`
指向上面快速开始里的 `$P` 与 `$M`：

```json
{
  "exe": "build-q4lite/strata",
  "args": [
    "--pack", "/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40",
    "--native", "/path/to/models/Qwen4-35B-A3B-GGUF/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf",
    "--native-dense-gguf", "/path/to/models/Qwen4-35B-A3B-GGUF/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf",
    "--ple-gguf", "/path/to/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "--expert-profile", "/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40/expert-profile.bin",
    "--mtp", "/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40/mtp-rt",
    "--spec", "2", "--prefill", "auto",
    "--max-context", "131072", "--kv-grow", "--vram-reserve-mib", "512"
  ],
  "cwd": ".",
  "tokenizer": "/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40/tokenizer",
  "model_name": "qwen4-35b-a3b-ud-iq4_xs",
  "aliases": ["qwen4", "qwen4-35b", "Qwen4-35B-A3B"],
  "display_name": "Qwen4-35B-A3B UD-IQ4_XS (MTP)",
  "log": "terminal/strata-qwen4-35b-ud-iq4_xs.log",
  "port": 8080,
  "gpu": 0,
  "host": "127.0.0.1",
  "open_browser": false,
  "answer_room": true,
  "reasoning_budget_tokens": 512
}
```

`tokenizer` 必须是 pack 的分词器目录：它必须包含 `vocab.json`，这是 `serve.models.describe()` 读取的文件。
`aliases` 是 OpenAI API 在 `model_name` 之外接受的名字（runner 把同一份列表写入 `terminal/models.json`）。
显存小于 12 GB 的卡，或想给专家留更多显存时，调低 `--max-context`；`--kv-grow` 正是 131072 在这里可负担的原因（见下文）。

如果引擎找不到 CUDA 库，加上 `"lib_dirs": ["/usr/local/cuda/bin", "/usr/local/cuda/lib64"]`（你自己的 CUDA 路径）。
这是可选的——服务端只是把这些目录前置到库搜索路径——但这里实测的运行设置了它，因为 CUDA 12.8 装在
`/usr/local/cuda`，不在默认加载器路径上。

```sh
cd terminal
.venv/bin/python -m serve.server --engine strata \
    --config strata-qwen4-35b-ud-iq4_xs.json --host 127.0.0.1 --port 8080
```

服务端自己会加 `--serve`。它只绑定回环地址，不设 API 密钥；绑定任何其他地址之前先在配置里加 `api_key`。

**上下文：配合 `--kv-grow` 支持 131072 tokens。**12 GB 的卡无法一开始就为 128K tokens 预留 KV，所以配置使用
`--kv-grow`：KV 只占用请求实际到达的单元，其余显存留给专家缓存，上下文增长时逐步让出槽位。它要求单 GPU 与
`--expert-profile`，本配置都已具备。131072 下缓存持有 **3305 个驻留专家，占 5.24 GiB**（8192 下为 3539 / 5.62 GiB），
所以长上下文的代价是约 234 个专家，不是回答质量。`--kv fp16|int8|q4_0|k8v4` 与 `--kv-resident N` 是另外两个调节手段，
用于权衡 KV 精度或从内存流式读取 KV；这里都没有使用。

两个协议都在运行中的服务端上、以 `--max-context 8192` 检查过：

| 请求 | 结果 |
| --- | --- |
| `GET /v1/models` | 列出 `qwen4-35b-a3b-ud-iq4_xs` |
| `POST /v1/chat/completions`，中文，一个词 | `巴黎`，`finish_reason: stop`，0.61 s |
| `POST /v1/messages`（Anthropic），英文，一个词 | `Paris`，`stop_reason: end_turn`，0.42 s |
| `POST /v1/chat/completions`，中文短文 | 344 tokens 用时 2,226 ms = **154.5 tok/s**，`stop`，草稿 166/207 被接受 |

再以出货的 `--max-context 131072 --kv-grow --spec 2` 检查：

| 请求 | 结果 |
| --- | --- |
| 英文故事，`reasoning_budget_tokens: 512`，`max_tokens 900` | 698 tokens，`stop`，969 字符的 `content`，端到端 3.92 s |
| 引擎侧 decode，37-token 提示 | 450 tokens 用时 2,745 ms = **163.9 tok/s**，草稿 190/263 被接受 |
| 中文，"用三句话解释蓝天" | 360 tokens 用时 2,175 ms = **165.5 tok/s**，`stop`，草稿 153/206 被接受，端到端 2.47 s |
| 引擎侧 decode，505-token 提示，复用 486 | 230 tokens 用时 662 ms = 347.5 tok/s，草稿 208/211 被接受 |
| 长提示读取 | **24,282 tokens 用时 8,375 ms = 2,899 tok/s** prefill |

347.5 tok/s 那一行是高度可预测的续写（98.6% 的草稿被接受），不是有代表性的聊天速度；72% 接受率下的 163.9 tok/s 才是。
服务速度与 CLI 的 155.32 tok/s 一致，而且服务端**确实**会在回合结束时停止——下文 CLI `--max-new` 的超量生成
是 harness 差异，不是模型差异。

**思考预算。**这是一个思考模型：回答在 `content` 里，推理在 `reasoning_content` 里。要求精确字数的提示可能把整个预算
花在推理上——要求写 200 词的故事时，它在思考块里逐词计数（"three(8) sentences(9) on(10)…"），用了 700 tokens
还没到 `content`，`finish_reason: length`。这是模型在认真，不是死循环。

配置设置了 **`reasoning_budget_tokens: 512`**，它会礼貌地关闭思考块（收尾，然后 `</think>`，然后回答），而不是硬切。
之前返回空 `content` 的那个 200 词提示，随后产出了 969 字符的故事，`finish_reason: stop`。单次请求的
`reasoning_budget_tokens` 覆盖配置值，Anthropic 的 `thinking.budget_tokens` 映射到它；`0` 或缺省表示不限。
确实需要长时间思考的任务可以调大。

**思考力度：Qwen4 自己的词。**官方档位是 `xhigh`、`high`、`low` 与 `off`，默认 `high`；模板本身没有 `medium`。
服务端接受这些词（外加常见的 off 别名 `none`/`minimal`/`disabled`/`false`，以及 `xhigh` 的 `max`/`maximum`），
客户端传 `medium` 时映射为默认的 `high` 而不是报错，只认通用档位的客户端因此不会中断。
Anthropic 的 `thinking.budget_tokens` 映射为：低于 2048 → `low`，
2048 到 8191 → `high`，8192 起 → `xhigh`。方言由分词器的 `pre="qwen4"` 选定，**不是**由 GGUF 架构选定：
Qwen3.8-Flash-Next 同样使用 `qwen4exp`，仍保留通用 Qwen 词表。同一套方言适用于运行配置、shared settings 与
`POST /settings`，并且分词器在配置的 effort 值被校验之前读取，所以带 `xhigh` 的 Qwen4 配置能加载。

**开着 MTP 时的采样。**对其他模型，未指名采样的 MTP 请求保持 greedy（#3354），这样草稿不会被模型卡默认值静默禁用。
Qwen4 是例外：它的模型卡采样在开着草稿模型时同样适用——思考模式 `temperature 1.0, top_p 0.95, top_k 20`；
非思考模式 `temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5`。显式的请求字段、shared settings
与配置的采样块仍优先于模型卡，显式 `temperature: 0` 仍是 greedy。`GET /props` 报告的就是生成路径使用的同一套默认值。

**`preserve_thinking` 是两件不同的事。**Qwen4 的聊天模板保留*客户端*已经在历史里回传的推理。另外，服务端可以记住
本会话的推理，并在客户端只回传回答文本时恢复它——那是需显式开启（opt-in）的 `preserve_thinking` 运行配置键，
runner **没有**启用它。模板的行为不等于服务端记忆。

**在这台机器上，内存是服务的约束。**引擎持有约 20 GB RSS（16.25 GiB 专家加载进内存，部分为 GPU 锁定）。
同时跑着桌面会话时，`MemAvailable` 降到 12 GB，zram 交换区到 6.6 GB，第一个长请求 decode 只有 **24.7 tok/s**，
而 CPU 专家池读取带宽为 **2.6 GB/s**。同一请求在工作集预热后跑 143.9 tok/s。盯住与
[有效性判据](#the-validity-gate-watch-the-cpu-pools-bandwidth)相同的那条带宽线；在开着其他程序的 46 GB 机器上，
启动后的第一个长回答慢是预期内的。

## 速度
<a id="speed"></a>

> **实测机器：**一张 NVIDIA RTX 3080 Ti 12 GB（CUDA 12.8，sm_86），46 GB 内存，PCIe 链路读取 25.4 GB/s，
> Unsloth UD-IQ4_XS，引擎 `strata 0.1.66`，以 `-DSTRATA_GEOMETRY=q4_lite` 构建。负载：28-token 的故事提示，
> 256 个 greedy tokens，`--prefill auto --vram-reserve-mib 512`，单请求串行。这里引用的每次运行都通过了
> 下文的有效性判据。

**自然 greedy decode**——每个设置生成各自的续写：

| 草稿模型 | Decode | 接受率 | 每轮 token 数 |
| --- | ---: | ---: | ---: |
| 无（`--spec 2`，仅 suffix 草稿） | 106.28 tok/s | 0.056 | 1.06 |
| **MTP `--spec 2`** | **153.35 tok/s** | 0.675 | 1.71 |
| MTP `--spec 3` | 144.07 tok/s | 0.483 | 1.97 |
| MTP `--spec 4` | 126.87 tok/s | 0.374 | 2.12 |

**所有设置使用同一段文本**（`--spec-follow`，对上面 256 tokens 做 teacher-forced）。这才是公平比较：
上面各行不是同一段续写，更宽的窗口看起来更好或更差，部分原因是它恰好生成的文本更容易或更难预测。

| 草稿模型 | Decode | 接受率 | 每轮 token 数 |
| --- | ---: | ---: | ---: |
| 无（`--spec 2`） | 106.12 tok/s | 0.056 | 1.06 |
| **MTP `--spec 2`** | **155.32 tok/s** | 0.703 | 1.74 |
| MTP `--spec 3` | 146.99 tok/s | 0.516 | 2.04 |
| MTP `--spec 4` | 128.33 tok/s | 0.383 | 2.14 |

两者一致：**`--spec 2` 是这张卡上的最佳窗口，比不开 MTP 快约 46%。**更宽的窗口每轮提议更多 token，
但接受的比例更小，而且在 12 GB 上额外的验证要从内存读取更多专家。`--spec-follow` 是诊断工具：
它在接受之前替换输出，所以测的是固定文本上的速度，不是模型本来会说的话。

社区在另一张卡上的运行对窗口结论一致：RTX 3090 24 GB、62 GiB 内存，同一份 UD-IQ4_XS 文件，
实测 `--spec 2` **相对 `--spec 4` 聊天 decode +27%、agent decode +17%**
（[#7780](https://github.com/Niko1221/Strata/issues/7780)）。那台机器 MTP `--spec 2` 聊天 decode 达到 179.6 tok/s，
这里是 155.32——差别在于它能留在显存里的专家。

同一负载下的提示读取：200 到 233 tok/s，首 token 时间 196 到 216 ms。短回答的每 token 速度更慢，
因为固定成本摊不开：不开 MTP 时，32-token 的英文回答 decode 为 79.6 tok/s，64-token 的中文回答为 94.2 tok/s。

**真实 agent 负载，不是基准提示。**一次通过服务 API 的较长会话（117 次请求，提示增长到约 78K tokens，
97% 提示复用）平均 **decode 192.9 tok/s、prefill 1,906 tok/s**，逐请求 decode 在 126.9 到 256.0 tok/s 之间，
专家显存命中率 73-81%。其中一轮产出 1,955 tokens，169.1 tok/s。监控面板显示显存 11.4/12 GB、3,305 个缓存专家、
系统内存 39.5/47 GB。这就是这里出货的配置（131072 上下文，`--kv-grow`，MTP `--spec 2`），
它比上面的短提示数字更快，因为缓存前缀承担了大部分提示处理。

![该会话期间的服务监控面板：decode 192.9 tok/s，prefill 1,906 tok/s，117 次请求，3,305 个缓存专家](media/qwen4-35b-a3b-monitor.png)

**MTP 层的代价。**去重后的运行时占 **907 MiB** 显存（816 个专家、67 个稠密），
去重前是 **1,938 MiB**——差出来的 1,030.6 MiB 是引擎根本不会读取的 trunk embedding 与 head 副本。
在一张 RTX 3080 Ti 上按默认自动驻留实测（131,072 上下文、`--kv-grow`、512 MiB 预留），
省下的显存把初始驻留专家数从 10,240 中的 **3,307 提到 3,941**，长提示 KV 增长后从 3,089 提到 3,723——
两个阶段都多 634 个专家。加速是付出这个代价之后剩下的收益：在全部专家本来就放得下的卡上，权衡不同。

**比了什么、怎么比的。**`dense.bin` 从 1,151,024,128 字节（32 个张量）降到 70,335,488 字节（30 个）：
新版 blob 恰好是旧版的前缀，移除的两个条目是顶层 `token_embd.weight` 与 `output.weight`，各 540,344,320 字节。
`experts.bin` 与 `experts.txt` 逐字节一致，SHA-256 相同。单元测试检查 30 个保留条目的顺序并抽查载荷；
30/30 载荷相等、全部属性与整个 dense 前缀的逐字节对照来自两份真实产物的比较，不是单测得出的。
该机器上每个配置跑两轮，观察到短答平均 decode 158.55 → 166.90 tok/s、长提示 decode 180.95 → 191.10 tok/s
（+5.27%、+5.61%）。两臂文本并未完全一致，所以这只是该负载上的本机观察，不作为对外发布的涨幅，
也没有因此改动任何默认值。

### MTP 草稿模型的 indexer（MTP QSA）
<a id="the-mtp-drafters-indexer-mtp-qsa"></a>

`mtp_qwen4_rt.py` 转换 sidecar 的 `blk.40.indexer.{q_proj,k_proj,q_norm,k_norm}`，引擎运行草稿层自己的
indexer/top-k KV 选择（QSA）——与 trunk 运行的计算相同：投影 indexer 键，在每个块完成时池化并旋转，
给每个块打分，取 top-k，注意选中的单元。没有这些张量的 sidecar，或 `STRATA_MTP_INDEXER=0`，
保留原先对保留单元的**稠密注意力近似**。

- 无论哪条路径，目标模型都会校验每个草稿，所以被接受的 token 是目标模型自己的。这条路径改变的是草稿分布
  与接受率，不是被接受 token 的正确性。
- 有了 indexer，草稿模型读取一个有界选择（2,048 个单元加尾部），而不是每个保留单元，
  所以它的每轮成本不再随上下文增长。
- 草稿模型没有轮次检查点，所以会话快照连同 K/V 携带它的整个 indexer 块。借用前缀会结束在某个块中间：
  尾部被清空，备用行接管失效的键，与检查点恢复的做法一样。于是那一个池化键最多有 `idx_block - 1` 个单元是近似的——
  32K 前缀下是 8,192 中的一个块，2,048 单元以下则完全没有。trunk 在这里是精确的，因为它的检查点存在。

**长上下文：indexer 对比稠密近似。**64K 提示（65,570 tokens 的真实仓库文本，在半深处拼接一个 needle），
256 个 greedy tokens，`--spec 2`，2,000 个专家缓存槽位使驻留专家集合一致，`STRATA_PREFILL_CPU_SHARE=0`。
每个组读取带宽 72.6-80.4 GB/s，都在下文有效性判据之内。

| 草稿模型 | Decode | 接受率 | ms/轮 |
| --- | ---: | ---: | ---: |
| 稠密近似 | 125.51 tok/s | 0.814 | 1.050 |
| **indexer** | **139.03 tok/s** | 0.697 | 0.983 |
| 编译进 indexer，`STRATA_MTP_INDEXER=0` | 125.01 tok/s | 0.814 | 1.049 |

indexer 用接受率换更便宜的一轮，在 decode 上获胜（**+10.8%**）。`STRATA_MTP_INDEXER=0` 组精确复现稠密运行时
发出的 ids，所以对保留近似的人来说，近似行为不变。

32K 与 128K 下，两条路径的接受率在本机重复运行波动范围内重叠，而且**每个组在 128K 下都正确检索到 needle**——
在测试过的最长上下文下，选择仍能找到正确的块。那两批读取带宽为 52-72 GB/s，所以不引用其 decode 计时；
接受率计数与 needle 检查则照常引用。

这个波动是真实的，在读本文任何接受率数字之前值得先知道：*同一*配置的两次运行（`--mtp-q4 proj` 与 `--mtp-q4 all`，
在这个 pack 上二者相同，因为 head 子集不存在）测得接受率 0.733 与 0.826、135.5 与 127.1 tok/s。
自然 greedy decode 在本引擎上不是逐位可复现的——自适应显存分层与 CPU 专家池的归约顺序随时间变化。

#### step 记录的宽度：随上下文增长的溢出

`qsa_block_topk` 读取 `step[kStepWidth]`，把 `n_kv <= width` 当作「全部选中」：然后写入 `n_kv` 个升序 ids 并返回。
ids 缓冲区每个查询容纳 `cap` 个 ids。稠密路径填充 `n_kv`，而 `window_ids` 会用窗口自己的计数覆盖它
（且其 `cap` 本来就按上下文尺寸分配）；indexer 路径没有这种覆盖，其 `cap` 是固定的选择宽度，
所以在那里填充 `n_kv` 会让 kernel 走恒等分支，越界写入 `n_kv - cap` 个 ids。

这就是为什么最初的 indexer 运行在 32K 下看起来健康、在 64K 下崩溃：溢出随上下文增长。
实测接受率 32K 下 0.715，**64K 下两次都是 0.217**，而同一运行时关闭 indexer 时为 0.76-0.89。
现在全部五个主机端填充点都经过 `MtpDrafter::fill_step`：indexer 路径由它调用 `qsa_step_fill`——四元组的唯一写入者——
稠密路径保留旧算术。修复后 64K 接受率为 0.697 / 0.660，128K 下 needle 能找到。

`mtp_step_test` 是对应的回归测试：无设备时检查算术，有设备时在带守卫的 ids 缓冲区上运行真实选择。
对旧填充做 fail-first，**16 项检查失败**，32,802 单元的上下文测得越界 30,751 个 ids，65,570 单元测得 63,519 个。

### 两个默认值，实测
<a id="two-defaults-measured"></a>

**`--mtp-hnorm` 现在默认 `stream`。**它此前冻结在 `pooled`，等待同机 A/B；该测量已完成，结构性问题已有定论。
`pre_fc_norm_hidden.weight` 宽 8192 = 4 x 2048，参考实现都**对每个 hyper-connection 流单独归一化**，
按该流对应的权重切片缩放：

- 上游的 `q4_mtp_eh_concat_kernel` 每个 (token, stream) 启动一个 block，只在 `n_embd` 上求平方和，
  读取 `w_hnorm + c * n_embd`；
- llama.cpp 的 `qwen4exp` MTP 图做法相同；
- `tools/mtp_qwen4_rt.py` 把转换记录为「按 hc 流应用于 `hnorm(h)`」。

`pooled`——对全部四个流做一个 RMS——与它们都不符。本机 32K 下，各跑两次：

| `--mtp-hnorm` | 接受率 | Decode | 每轮 token 数 |
| --- | ---: | ---: | ---: |
| `pooled`（旧默认） | 0.679, 0.679 | 138.73, 137.56 tok/s | 1.71 |
| **`stream`（新默认）** | **0.815, 0.852** | **142.30, 137.78 tok/s** | 1.90 |

两次 `pooled` 运行逐位一致；两次 `stream` 运行都接受更多、所需轮数更少，而且尽管读取带宽*更低*
（60.0 / 52.1 GB/s 对 62.2 / 65.2），decode 都更快。DGX Spark 上的一次运行独立记录到 `stream` **+4.3% decode**
（[DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md)）。`pooled` 仍保留为 opt-out 选项。

**`--spec-min-p` 保持 `0.0`。**在 indexer 路径 32K 下扫描，每个取值跑一次：0.05 给出接受率 0.777、146.74 tok/s，
0.10 给出 0.678 / 139.01，0.20 给出 0.748 / 137.71，0.40 给出 0.837 / 134.22，对照 0.0 基线的 0.679 / ~138.1。
排序不单调，差异落在上面测得的重复运行波动范围内，所以每个取值一次运行无法定论。0.40 呈现预期的权衡——
接受率最高、decode 最低，因为低于阈值的草稿会终止链条。改这个默认值需要在无争用的机器上对每个取值多次重复。

**`--mtp-q4` 保持关闭，而且在这里并不省显存。**Q4_0 副本是*额外叠加*的：prompt 路径的批量 K/V 通路保留 Q8_0 原件。
这张卡上 11 个投影转 Q4_0 花费 **+566 MiB**（1,989 -> 2,555 MiB），挤掉 26 个驻留专家（3,000 -> 2,974 槽位）。
接受率上升（0.733 / 0.826），decode 没有（135.5 / 127.1 tok/s，基线 135.4）。没有草稿头子集
（`rt/draft_vocab.bin` 或 `--mtp-draft-vocab`）时，`head` 以及 `all` 的 head 部分不起作用；
引擎会明说，而不是静默地在完整 head 上草稿。在专家已经放得下的卡上权衡不同——DGX Spark 上的一次运行记录到
`--mtp-q4 all` **+3.5% decode**（[DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md)）。12 GB 上的结果是驻留结果，
不是对 Q4_0 草稿的定论。

### 有效性判据：盯住 CPU 专家池的带宽
<a id="the-validity-gate-watch-the-cpu-pools-bandwidth"></a>

CPU 专家池必须从内存读取权重。当内存压力把这些页挤进 zram 交换区时，池改为解压它们，这次运行就没有意义——
不是硬件慢，而是测量被污染。要检查的行在每次运行的统计里：

```
pool multi   gate/up 0.930  quantize 0.016  down 0.498 ms/round; 66.3 GB/s over the rows phases
```

本机健康的运行读取 **60 到 70 GB/s**。同一 `--spec 4` 设置的两次运行，一次在 66.5 GB/s 下测得 126.87 tok/s，
另一次在 **1.2 GB/s** 下测得 23.74 tok/s；第二次有 8.9 GB zram 交换区在用，`allocstall_movable` 持续攀升。
这不是 `--spec 4` 的性能悬崖。任何低于大约 50 GB/s 的数字都应在机器平静后重测，
而连续的大运行正是制造这种压力的原因。

## 分词器：`qwen4` 要开 `ignore_merges`
<a id="the-tokenizer-qwen4-takes-ignore_merges"></a>

GGUF 的 `tokenizer.ggml.pre` 是 `qwen4`。它使用与 `qwen35` 相同的预分词模式，但**开启 `ignore_merges`**，
与上游 llama.cpp 一致（`src/llama-vocab.cpp` 的 `qwen4` 分支设置
`pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35; ignore_merges = true;`）。`qwen35` 分支不设置它。

这不是细枝末节。开启 `ignore_merges` 后，词表中存在的完整片段保持为一个 token，而不是由合并规则重建：
`俱乐部` 编码为单个 token 104328。该词表中约 201 个整词 CJK token 根本无法由合并路径复现，
这是支持该 flag 的证据，而不是反对它的。

仅用英文的 oracle 对照无法区分两者——英文文本不含这些片段——所以回归测试直接断言该 flag，
并增加一个在没有合并规则时区分两条规则的用例。

## 限制

- **CLI 不会在回合结束时停下。**`--max-new N` 会越过 `<|im_end|>` 与 `<|endoftext|>` 继续生成，
  所以短探测的尾部是垃圾。这是基准 harness 的行为，不是模型的：停止由服务端负责。
  判断正确性看第一个结束标记之前的文本。
- **`qsa_pattn` 现在支持这个几何，但这里的生产路径仍不使用它。**reduce-scatter 与 `px_head` 排列以 G（8 或 12）
  为模板参数，所以 16:2 不再触发头数检查。kernel 仍受 `STRATA_EXPERIMENTAL_SM60` 门控，出货的 `q4_lite` 构建
  将其关闭：sm_86 上 prefill 仍像以前一样回退到 decode 循环，G=8 的工作在这张卡上不带来加速。
  它通过任意架构 parity 入口来验证，该入口只绕过计算能力门控。见下文[分歧](#relationship-to-pr-7774)。
- **12 GB 是混合模式。**出货的 131072 上下文下，10,240 个专家中 6,935 个不在显存（3,305 驻留，5.24 GiB）；
  8192 下是 6,701 个。无论哪种，回答速度都取决于 PCIe 链路与内存带宽。prefill CPU 分担默认开启，
  可能轻微改变文本（引擎会打印它预期的平均 KL）。
- **greedy 文本在不同投机宽度下不是逐位稳定的。**带 `--spec` 时验证窗口一次计算多个位置，改变归约顺序；
  接近平局的 argmax 于是以不同方式打破。同一提示的两次运行在第 52 个 token 处分歧，之后都继续为连贯文本。
  用 `--spec-follow` 在同一段文本上比较设置，用 `--window-hashes` 加 `--adapt-every 0` 比较两个构建的算术。
  **比较 `--window-hashes` 时，先固定专家布局与 CPU/GPU 分工，用同一 runtime 重跑作对照，然后按 position 与 width
  对齐窗口。**自动探测的 PCIe 分担比例与 prefill 的 CPU 分担都会在运行之间变化，按行号直接比较就会把并非算术差异的
  东西报成差异。在 `--expert-cache 3307 --adapt-every 0 --pcie-frac 0.55` 与 `STRATA_PREFILL_CPU_SHARE=0` 下，
  一张 RTX 3080 Ti 上串行跑旧/新/新/旧四轮，每轮都是 MTP 58/70、71 个窗口，四份完整窗口文件逐字节相同。
  这个开关是配置受控时的细粒度诊断手段，不是通用的相等性判据。
- 原始分片和 sidecar 以不同量化格式存储同一个草稿层。用 `--mtp` 指向转好的 Q8 或 Q5 目录即可启用草稿，trunk 视图只包含主模型的 40 层。
- **草稿模型的 indexer 已实现；快照的一处角落仍是近似。**借用前缀结束在 indexer 块中间，所以那一个池化键
  最多 `idx_block - 1` 个单元从续写位置重建（见上文）。其余都是模型自己的选择。本文每个数字都来自一张 RTX 3080 Ti。

## 测试

```sh
cd terminal
.venv/bin/python -m unittest tools.test_strata_tokenizer tools.test_qwen4_split_gguf \
    tools.test_qwen4_intake tools.test_make_profile tools.test_iq_pack \
    tools.test_mtp_qwen4_rt tools.test_qwen4_run
```

150 个测试，4 个跳过（跳过项需要不在场的分词器 fixture）。

| 测试 | 检查内容 |
| --- | --- |
| `test_qwen4_split_gguf.py` | 元数据截断与 F32 字节；**Q8_0 块字节经拆分后原样保留**；行数与元数据不符会被拒绝；失败或中断的写入保留先前输出，不留临时文件；首次安装输出到尚不存在的目录时会先创建它（含多级父目录）再写任何临时文件，所以快速开始的第一条命令在全新模型目录里就能跑。 |
| `test_strata_tokenizer.py` | `qwen4` 是带 `ignore_merges` 的 `qwen35` 规则，含一个区分两条规则的用例；英文 oracle；真实 GGUF → `extract()` → `from_dir()` 往返，覆盖空合并集、CJK 整词、组合记号、emoji 与控制字符。 |
| `test_make_profile.py` | `--n-layer` 与不变的 48 层默认；完整 40 层 CLI 路径及其重读校验。 |
| `test_qwen4_intake.py` | `pre="qwen4"` 集合能构建并探测（用例 A）；草稿模型报告对 Qwen4 指向 `tools/mtp_qwen4_rt.py`，对 Flash-Next 保留 `tools/mtp_pack.py`。 |
| `test_iq_pack.py` | `native_experts.txt` 最后发布：中断的运行不留完成标记，续跑不依赖它，完整的旧 pack 能在之后中断的索引写入中幸存。 |
| `test_mtp_qwen4_rt.py` | 四个草稿产物只在转换成功后发布，附带尺寸校验过的 `complete.json`；转换失败时保留已有数据文件，并清除完成记录。indexer 张量按其真实 kind、行数与逐字节精确的载荷转换；`--plus-one-norms` 覆盖 indexer norm；没有 indexer 的旧 sidecar 仍能转换，且不携带任何此类张量；完成记录在两种情形下都如实写明 indexer 是否存在。trunk 的 `token_embd.weight` 与 `output.weight` 不被复制进运行时，二进制 blob 以最后一个参与计算的张量结尾，检查全部保留张量的顺序，并抽取载荷逐字节核对，路由专家不受影响，完成记录在有无 indexer 两种情形下都标明已去重的布局。原始第一分片可单源转换：Q5_K 专家逐字节保留、dense 与 sidecar 路径同一套 Q8_0 布局、indexer 保留，Q5_K 超连接矩阵转为 BF16；后续分片、trunk 视图与不支持的专家类型都会被拒绝并给出具体原因。 |
| `test_qwen4_run.py` | 启动器，用假硬件与工具离线运行：`--check` 什么都不改，空闲显存不足与端口被占在准备之前被拒绝，构建使用检测到的架构与完整 requirements，不完整的 pack/草稿模型被重建，完成记录缺少 `indexer` 字段时重转草稿运行时而当前记录被复用，shared settings 合并不丢用户键。对着临时本地 bare 远端：跨越完成条件变更的 `--update` 快进后把本次运行交给目标提交的 runner，由它重转旧运行时并且只询问一次重启；无可快进时 `--update` 沿用当前判定、不做交接；没有配置 upstream 且已跟踪文件有本地改动时，`--build-only` 仍能迁移 schema-1 运行时，trunk/pack/profile 不被重建，再跑一次五个草稿文件都不重写。拒绝提示（无 upstream、脏树）指向 `--build-only`，而不是要求 stash。 |

服务侧改动有自己的回归测试——`serve.test_effort_paths` 与 `serve.test_model_card_sampling`
（34 个测试：三条 API 路径上的 Qwen4 effort 方言，config/shared/settings，以及带显式覆盖的 Qwen4+MTP
模型卡默认值）——并与周围更大的服务套件一起重跑（19 个模块，覆盖前端、models、settings、安全、reasoning
与 thinking 路径）：826 个测试，3 个跳过，全部通过。
effort 方言把客户端的 `medium` 映射为 `high`（模板本身没有 `medium`，直接传会抛错）：更新后的 `Qwen4EffortPaths`
回归先在旧代码上失败——19 个测试，13 个失败、2 个错误，全部落在 `medium` 路径——在前端词表与 shared settings
校验器加入映射后通过。

引擎侧工作有自己的回归测试，在 GPU 构建（`build-q4lite-tests`，sm_86）上运行：

| 测试 | 检查内容 |
| --- | --- |
| `mtp_step_test` | step 四元组契约：算术填充在每个单元数下都与 `qsa_step_fill` 一致；32K/40K/64K/128K 下带守卫的真实选择只写入容量之内，选择宽度以下的单元保持恒等。对旧代码 fail-first：16 项失败，65570 KV 下最多 63519 个越界 ids。 |
| `conversation_snapshot_test` | 4639 项检查，含新增的 `draft_indexer_roundtrip`：block-span 布局逐字节精确往返，过期前缀重置，借用前缀让块粒度近似保持如实。 |
| CTest（GPU 构建） | 448 个中 426 个通过。22 个失败是既有集合加两个已归因的：`native_i8_parity` 在 indexer 改动 stash 后仍 3/3 失败（随机性 carved-tm parity 校验，既有问题），`poly_bell_test` 在机器空闲时通过（对负载敏感的计时偶发失败）。两者都不被本工作触及。 |

## 与 PR #7774 的关系
<a id="relationship-to-pr-7774"></a>

[Niko1221/Strata#7774](https://github.com/Niko1221/Strata/pull/7774) 是这个模型的参考实现。
拆分器、MTP 运行时工具、`--n-layer`、`qwen4` 分词器规则与几何改动都遵循它。三处有意的差异：

1. **`qsa_pattn.cu` 以 G（8 或 12）为模板参数，而不是不加检查地从几何推导。**PR 从几何推导 `G`，
   对 `q4_lite` 得到 8，但它的归约在 `s` 最大到 5 时读 `r[s + 6]`（8 元素数组的第 8 到 11 槽），
   并把 `h0` 最大到 11 的 `sp[h0]` 写进 `[G][CHUNK]`；PR 自己的评审线程指出了同样的越界读取与 `px_head` 排列问题。
   这里排列推广为 `P_L(i) = HALF*((i/HALF)^b3) + ((i%HALF + QUARTER*b2)%HALF)`，其中 `HALF=G/2`、`QUARTER=G/4`，
   归约保留 `warp_sum_x` 的 xor 嵌套（16,8,4,2,1），使每个部分和以相同顺序相加，third-quarter 的 lane 折叠
   只存在于 G=12（`if constexpr`）。parity 校验区分「未构建」与「几何拒绝」，并让两种头比例跑同一组 468 个用例：
   G=8 **0 处差异**（19,644,888 个非零输出），G=12 **0 处差异**（29,724,792）——G=12 路径逐位保持不变。
   对旧 kernel fail-first：468/468 差异。kernel 仍受 SM60 门控，所以生产 sm_86 服务不变。
2. **`gguf_reader.hpp` 在读键前重置 `g.n_mtp_layers = 0`。**`read_geometry` 从 `g = core::kCompiledGeometry` 出发，
   而不是默认构造的几何，所以在 `q4_lite` 声明一个 MTP 层时，*没有* `nextn_predict_layers` 的文件继承了 1，
   按 41 层去对 40 项的 `compress_ratios` 计数。trunk 视图被拒绝。键缺失必须意味着没有 MTP 块。
   Flash-Next 不受影响（其编译值本来就是 0）。`compiled_geometry_mismatch` 也不再比较 `n_mtp_layers`，
   所以声明该层的构建与不携带它的 trunk 视图互相接受。
3. **DFlash2 tap 工作没有移植。**`core/tap_plan.hpp`、`verify.*` 改动与 `generate.cpp` 里的 `--draft-tap` 选项
   服务于 `--draft dflash2` 的块输入 tap，是另一种草稿模型。它们由 `STRATA_HAVE_DFLASH2` 守卫，默认保持旧行为。
   MTP 路径不需要它们，而且 PR 自己的说明写道：12 GB NVIDIA 卡上，除 code 外的每个上限下 DFlash2 都比 MTP 慢。

除上述之外从 PR 移植的：`qsa_prompt_attn.cu` 里的 WMMA wave pin（只有半个 wave 通过的 store 守卫不能把 WMMA
拉进该分支，这在 gfx11/gfx12 上 G <= 8 时很重要），以及 `qsa_prompt_attn_parity.cpp` 里的非有限输出计数
（NaN 会静默地让后续所有比较失败）。

## 还没做的事（TODO）

- **setup 菜单集成。**准备这个模型仍意味着运行上面四条命令（或 `qwen4-run.sh`）；它还不是安装器里的选项。
  这项工作是一个知道必须有 trunk 视图的 setup 入口——普通家族入口会提供出版分片 1 然后失败——
  外加 pack 尺寸、内存与磁盘指引。先做服务是有意的；这是一块独立、边界清晰的工作。
- **16:2 下 QSA 进生产。**G=8 归约树与 `px_head` 排列已完成并有 parity 门控（见上文），但 kernel 仍受 SM60 门控。
  为 sm_86 prefill 启用它需要单独实测，不是拨一个 flag。
- **`--spec-min-p`。**仍为 `0.0`：扫描差异落在本机重复运行波动范围内，改默认值前需要在无争用的机器上
  对每个取值多次重复（见上文）。`--mtp-hnorm` 已定，现在默认 `stream`。
- **IQ4_NL 草稿模型。**社区方向是 ~780 MiB 的 IQ4_NL sidecar，对比这份 Q8_0 的 2,194 MiB。尚未实现：
  本转换链接受 Q8_0 sidecar 或原始第一分片（Q5_K 专家），而且实测机器上既没有 IQ4_NL sidecar 也没有 Qwen4 MTP 的 HF 权重，所以这里没有任何对它的测量。
  `--mtp-q4` 是另一回事（Q8_0 投影的 Q4_0 副本），在这里花费显存而不是节省（见上文）。
- **视觉没有接入。**模型目录附带 `mmproj-F16.gguf`；本适配只做文本。
- **并发与其他卡没有实测。**所有数字都是一张 RTX 3080 Ti 上单请求串行。多槽位批处理、AMD/Intel 路径
  与显存更大的卡，需要各自实测之后才能下任何结论。