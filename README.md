# vector_mind_proto

> **实验记录 / 研究原型，不是产品。** 接口、参数与快照格式会随实验变化，不提供稳定性或兼容性承诺。`data/` 下的语料因版权与体积原因不入库，请自备。License: MIT（见 [LICENSE](LICENSE)）。

纯 C++17、无第三方库（CUDA 版仅用 toolkit 自带 CCCL）的“持续向量个体”最小原型。它不是一个每轮清空的函数：状态常驻，stdin 中的词逐个流入，被扰动后继续演化。三层结构：入口（宽感官边界）-> 内部（大脑）-> 输出边界层（脊髓/运动神经，只产出槽位激活，不做解码）。

## 结构

- 入口层（默认 256 个单位）：宽感官边界。一个词按固定扰动模式作用于其中若干入口单位；入口激活会暂留并随 tick 衰减，后续词叠加其上。
- 内部层（默认 2048 个单位）：每个单位有一个 32 维 float 向量、激活标量以及衰减/恢复参数；每个单位默认 10 条稀疏出边，入口到内部也是稀疏连接。
- 词表只是临时路由：内置 我/你/好/不/记忆/性格/等待/输入，未登录词用哈希落到入口；进入内部后不存文本。
- 每个词之后默认跑 8 个 tick：邻居影响汇总（经余弦相似度调制）-> 激活更新 -> 组内相对侧抑制/阈值与软饱和 -> 向量部分恢复/衰减 -> 可塑连接更新。
- 权重学习：共同激活时向权重上限加深，长期不共同激活时缓慢变淡，并 clamp 在 [0, 1]。
- 防止饱和：软饱和 x/(0.2+x)、每 tick 只保留 top-K、组内相对抑制、向量每 tick 归一化。
- 输出只打印摘要：内部总激活、能量、入口总激活、top 内部/入口活跃单位、top-5 的 `dup/min_gap`，输出层 top-3 槽位 `out_top=[idx:act,...]` 与 `out_dup/out_gap`，以及情绪方向 top-2 `emo=[标签:带符号proj,...]`（`--debug` 显示全部 8 个与 `e_ma`；`--emotion-zone 0` 不输出 emo 段）。
- `--state PATH` 可把状态存入定长二进制快照（v4，魔数 `VMIND004`，带版本、端序、拓扑计数、分段长度与 CRC32 校验；临时文件 + fsync + rename，权限 0600），下次加载后续跑。旧 v1/v2/v3 档明确报 `old snapshot version 1/2/3 not supported` 退出 1，不半读。

## 构建

```sh
cmake -S . -B build -G Ninja && cmake --build build
```

CUDA 版是可选的：CMake 用 `find_package(CUDAToolkit QUIET)` 检测，找到 CUDA toolkit（含 nvcc）才额外编出 `build/vector_mind_gpu`（sm_86，静态链接 cudart）；找不到时只编 CPU 版 `build/vector_mind`，不影响原有构建。

## GPU 版

`vector_mind_gpu` 是独立二进制，命令行参数与 CPU 版基本一致（`--steps-per-token`、`--seed`、`--state`、`--quiet`、各规模参数、`--out-count`、`--out-top-k`、`--out-fanout`、`--reflect-degree`、`--reflect-scale`、`--sim-refresh-mode`、`--sim-eps`、`--sim-refresh-interval`、`--need-*`、`--emotion-*`、`--fatigue-*`、`--word-vectors`、`--vocab`、`--synonyms`、`--entry-topk`、`--entry-power`、`--entry-scale`、`--webui`、`--webui-port`、`--webui-every`、`--webui-exit-on-eof`），并支持与 CPU 版相同的 v4 `--state PATH` 快照。语义入口（词向量路由）与 WebUI 均已与 CPU 对齐：`--word-vectors` 读同一份 `data/word_vectors.tsv`，映射逻辑同为与入口 base 余弦 top-32 连续权重 + 入口 v 混入 0.15，OOV 退回哈希；`--webui` 同默认 8765 端口、同 `/api/state` 字段、复用 `src/webui_page.h`。GPU WebUI 开销约 +3%（20 token 0.250s→0.258s，--webui-every 1）。

```sh
printf 'a b\n' | ./build/vector_mind_gpu --steps-per-token 8
printf 't1 t2 t3 t4 t5\n' | ./build/vector_mind_gpu --quiet --inner-count 65536 --group-count 64 --steps-per-token 8
```

说明：

- 邻居汇总用 in-CSR 顺序累加（无原子、确定性），topK 用 CUB 稳定基数排序（同值按编号升序），同 seed 运行两次输出逐字节一致。
- GPU 版与 CPU 版数值不逐位一致，属浮点归约顺序差异（warp/树形求和、CUB 排序）；单 tick 时二者摘要一致，差异随多 tick 累积在 1e-2 量级。
- GPU 版暂不支持 `--debug`（传入明确报错退出 2）；`--quiet` 行为与 CPU 版一致（0 字节输出）。
- 快照：与 CPU 版共用同一 v4 魔数/版本/端序/计数/CRC32 与 payload 布局（含 out 单位、反射弧边与汇聚边、e_ma、need 与情绪方向矩阵；旧 v1/v2/v3 档明确拒绝）；GPU 版只在 token 结束后一次性 D2H 打包写盘（临时文件 + fsync + rename，0600），加载时一次性 H2D，并从边表重建 in-CSR（in-CSR 不存快照）。同进程自洽：GPU 存档续跑与连跑逐字节一致。CPU↔GPU 可互读（各方向均实测可加载续跑），但跨实现数值因浮点归约顺序不逐位一致（2048 规模下 inner_act 差约 0.01~0.06）。存一次盘开销：2048 规模约 0.11s/次（v4 快照 1756360 字节），随规模线性增长。
- 实测（RTX 3050 Laptop 4096 MiB）：5 token/40 tick 下 65536 约 0.5s（峰值显存约 114 MiB）、262144 约 1.6s（约 208 MiB）、1048576 约 7.3s（约 604 MiB）。

## 运行

```sh
echo "我 好" | ./build/vector_mind --steps-per-token 8
printf 'a b\n' | ./build/vector_mind --steps-per-token 8
printf 'b a\n' | ./build/vector_mind --steps-per-token 8
```

持久化示例：

```sh
printf 'a b\n' | ./build/vector_mind --state /tmp/vm.state --debug
printf 'c d\n' | ./build/vector_mind --state /tmp/vm.state --debug
```

命令行参数：

- `--steps-per-token N`：每个词之后的 tick 数，默认 8。
- `--seed S`：初始化随机种子，默认 20250101；相同种子可复现。
- `--state PATH`：快照路径；不存在则新建，存在则加载续跑，每个 token 后保存。
- `--entry-count N`：入口单位数，默认 256。
- `--inner-count N`：内部单位数，默认 2048。
- `--dim N`：向量维度，默认 32，要求不小于 8（8 个簇基）。
- `--group-count N`：内部分组数，默认 64，需整除 inner-count。
- `--inner-out-degree N`：内部每单位出边数，默认 10。
- `--entry-out-degree N`：入口每单位出边数，默认 8。
- `--top-k N`：每 tick 保留的活跃单位数上限，默认 128。
- `--out-count N`：输出槽位数，默认 256。
- `--out-top-k N`：每 tick 保留的活跃输出槽位数，默认 8。
- `--out-fanout N`：每个输出槽位汇聚的内部单位数，默认 256。
- `--reflect-degree N`：每个入口单位的反射弧出边数，默认 4。
- `--reflect-scale F`：反射弧权重缩放，0 关闭反射弧，默认 0.45（现役 3 个 seed 1/42/20250101 上 out 侧稳定分化后选定）。
- `--emotion-zone N`：out 的 [0,N) 作为情绪方向区，0 关闭情绪读数与疲劳（默认 32）。
- `--emotion-dirs N`：情绪方向数，默认 8（平静/警觉/兴奋/低落/亲近/回避/疲惫/好奇）。
- `--emotion-sparsity N`：每个方向在情绪区内的非零槽位数，默认 12。
- `--emotion-drift F`：方向漂移系数，预留、默认 0（静态方向）。
- `--fatigue-ema F`：外部输入能量 x_t = entryActSum / entryCount 的 EMA 系数，默认 0.01；空输入时 entry 衰减使 x_t→0，e_ma 回落（恢复）。
- `--fatigue-gain F`：疲劳收紧增益，默认 10.0（范围 [0,100]）；fold = min(2, 1+gain*e_ma) 作用于 out 的 threshold 与软饱和分母 kSoftSat。默认 10 是为了在 entry 能量 EMA 稳态仅约 0.01 的量级下产生可观测抑制，又不会把 out 压到全 0。
- `--need-rise F`：安静（x_t≈0）时需求 d 向 1 的上升速率，默认 0.002；空跑 200/800 tick 后 d≈0.33/0.80。
- `--need-decay F`：有输入时 d 按输入强度下降的速率，默认 0.05：d *= (1 - needDecay * min(1, x_t/needXRef))。
- `--need-gain F`：需求增益，默认 0.5；need 只放大入口注入量 ×(1+needGain*d)（受 kEntryMaxAct 截断），不影响 out 阈值；设 0 关闭需求信号（与无需求层输出逐字节一致）。
- `--need-xref F`：输入强度参考值，默认 0.05。
- `--idle-ticks N`：输入结束后空跑 N tick 再打印一行 (idle) 摘要，默认 0（用于测疲劳恢复）。
- `--word-vectors PATH`：加载词向量 TSV（每行 `词<TAB>32个浮点`，由 `tests/build_word_vectors.py` 从 `data/corpus_tokens.txt` 生成：窗口 ±5 共现、每上下文词确定性 hash 种子稀疏随机投影到 32 维、L2 归一化；参数 `--min-count` 默认 3、`--seed` 默认 20250101；同一语料可复现出同一 `word_vectors.tsv`）。当前语料 24217 句，`data/word_vectors.tsv` 3422 个中文词（出现 ≥3 次）；不传该参数时沿用内置 8 词 + 哈希路由，输出逐字节不变。命中词表时按词向量与入口 base 余弦取 top-32 连续权重（`--entry-topk` 32、`--entry-power` 2、`--entry-scale` 0.95），并混入词向量；未命中词退回哈希路由。
- `--vocab PATH`：词表文件（可选）。
- `--synonyms PATH`：近义词对 TSV（测试用，可选）。
- `--dump-inner PATH`：运行后把 entry/inner 激活写入文件（仅测试用）。
- 快照仍为 v4，不携带词表/词向量（运行时输入文件）；跨机续跑需带上同一份 `--word-vectors` 文件。
- 情绪读数 proj_e = Σ dir_e[i]*outAct[i]（保留负值），按 |proj| 降序显示 top-2；疲劳 e_ma 是外部输入能量（entry 平均激活）的 EMA，v4 快照存的是该语义下的 e_ma 与 need d；`--emotion-drift` 预留、未实现（方向静态）。
- 输出层两条通路：反射弧 entry→out（稀疏、初值 [0.15,0.35]）+ 皮层汇聚 inner→out（按 out 建 in-CSR gather，初值 [0.05,0.25]）；out 激活用组内 max 侧抑制 + 软饱和 + top outTopK WTA，v 仍只衰减+归一化，两类边权可塑。
- `--sim-refresh-mode full|incremental`：边余弦缓存刷新模式，默认 incremental。
- `--sim-eps E`：incremental 模式下单位判脏的 act/向量变化阈值，默认 1e-4。
- `--sim-refresh-interval N`：每 N 个全局 tick 做一次全量刷新，默认 4（增量与全量共用）。
- `--debug`：在摘要行尾追加 alive/mean_sim/sim_range/tick 统计。
- `--webui`：开启本地只读 WebUI（默认端口 8765，详见 WebUI 小节）。
- `--quiet`：不打印每个词后的状态摘要。
- `--help`：显示帮助。



## WebUI（CPU 版，可选）

默认关闭，不影响既有输出、快照与回归。只绑 `127.0.0.1`，只读，不写状态、不改动力学；轮询方式（前端 500ms 拉取），SSE 暂未实现。

```sh
printf 'a b c\n' | ./build/vector_mind --webui --webui-port 8765 --quiet
# 浏览器打开 http://127.0.0.1:8765/
```

- `--webui`：开启本地只读 WebUI（默认端口 8765）；`--webui-port 0` 关闭。
- `--webui-port N`：端口，默认 8765，仅 127.0.0.1。
- `--webui-every N`：每 N tick 采样一次，默认 1；环形缓冲最近 512 个样本（约 1MB 内存），不落盘。
- `--webui-exit-on-eof`：stdin EOF 后退出；默认 EOF 后继续提供服务，Ctrl-C 结束。
- 路由：`GET /`（内嵌页面，无 CDN）；`GET /api/state?since=N`（tick、inner_act_sum、energy、entry_act、top_inner 20、top_out 8、emo 8 方向、need、e_ma、hist 16 桶）；`GET /api/meta`；`GET /api/unit?id=N`（只读实时 v/base/act）；`POST /api/pause` / `POST /api/resume`（仅暂停/继续 tick 推进，不改动力学）。
- 页面（`src/webui_page.h` 内联，暗色、无 CDN、窄屏自适应）：顶部状态条（tick/token/inner_act/energy/need/e_ma/连接状态/暂停-继续按钮）；左栏折线 canvas（inner_act/energy/need/e_ma，带 y 轴刻度与图例，hover 显示数值）+ emo 8 方向正负双向条形 + 最近输入列表；右栏 top-20 inner 条形（点击切换单位）+ out top-8 条形 + hist 16 桶小柱状 + 单位 32 维向量（v 与 base 双色条形，可输入任意 id）。
- 安全：只绑 127.0.0.1；请求行上限 4KB；极简 GET/POST 解析；未知路径 404。

## 已知限制

- 这是机制原型，不做语言理解或训练；状态只在显式使用 `--state` 时落盘，否则进程退出即丢失。
- 输出只是边界投影，摘要不能还原全部内部向量与连接。
- 未登录词共享哈希入口，哈希碰撞会让不同词共享入口扰动。
- 稀疏连接与参数是手工设定的，长期稳定性未做理论证明。
- 输入按空白切分（按 UTF-8 字节串处理），词表很小，不做分词、标点归一化或大小写折叠。
- 规模扩大后主要耗时在缓存的边余弦相似度全量刷新（O(E*dim)）；16k/64k 单位下的每 tick 开销随规模近似线性上升。
- 说明：`--sim-refresh-mode incremental` 与 `full` 的耗时基本相当（实测差距约 ±5%）。原因是每 4 个 tick 必做一次全量刷新，而每 tick 判脏的单位约 100 个（2048 规模），其入边/出边重算加上周期全量把增量收益抵消；增量模式仅作为语义对照保留，不应宣传为瓶颈优化。
- 快照与当前运行参数必须完全一致（拓扑不匹配即拒绝加载）；v4 与 v1/v2/v3 不兼容，旧档明确报 `old snapshot version 1/2/3 not supported` 退出 1。
- 当前限制（GPU 版）：无 `--debug`（报错退出 2）；与 CPU 版数值不逐位一致（浮点归约顺序差异，单 tick 一致、多 tick 累积约 1e-2；跨 GPU/CPU 读档同样只保证同进程自洽）；每次进程启动约 250ms 一次性固定开销（CUDA context 初始化）；GPU 存档/续跑每 token 增加约 0.11s（2048 规模）；实测每 tick 约 2048 近 0、65536 约 4.7ms、1048576 约 43~77ms（加输出层后 65536 20tok/160ticks 约 0.8~1.0s，显存峰值约 116 MiB）。