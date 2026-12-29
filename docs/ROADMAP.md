# Hermes-Net 发展规划路线图（Post-v1.0.0 Roadmap）

> **定位**：面向分布式多智能体系统与边缘智能的通用、安全、可观测、**通信/网络理论友好型语义网络底层运行时**（Rust + Python）。
> **当前基线**：`v1.1.1`（已冻结 [SPEC-v1.md](SPEC-v1.md) 线协议与 SemVer `1.x` 兼容承诺，Rust crates.io 与 Python PyPI 均已发布）。
> **核心纪律**：严格坚持 **Mechanism vs. Policy（机制与策略分离）** 与 **长期前沿文献跟进**——所有能力升级均面向通用通信/网络机制，绝不将特定学术论文的场景启发式或数据集逻辑耦合进核心 crate。

---

## 一、长期愿景与演进哲学

传统计算机网络建立在“比特等价、语法正确即交付、流间独立、丢包即重传”等隐含假设之上；在多智能体语义通信与具身协同场景下，这些经典假设系统性破裂。

`Hermes-Net` 的长期目标，不是成为某篇论文的一次性仿真脚本，而是持续演进为**通信与网络理论研究者的真实系统实验床（Theory-Friendly Systems Substrate）**：
1. **把理论模型里“常假设已知、但真实网络测不准”的底层状态暴露出来**（突发丢包结构、排队时延、分片级存活率、全链路阶段时间戳）；
2. **把核心传输与控制策略全面 Trait 化**（像 Linux `tcp_congestion_ops` 一样热插拔拥塞、FEC、恢复、多播与中继策略）；
3. **让理论假设能在真实 OS UDP / QUIC / SHM / `tc netem` 上以比特级确定性复现**，打通“通信理论 ↔ 真实系统”的最后一公里；
4. **严守 `v1.0.0` 工程边界**：任何新增特性均通过 `SPEC-v1` 兼容扩展、独立可选 Trait 或 `OpaqueControl` 复用实现，不破坏已发布协议与核心 API。

---

## 二、分阶段技术演进路线（`v1.1.0` → `v1.3.0`）

> **执行节奏说明**：近期主线优先配合上层研究项目（如 `Kairos-Net`）收束，不盲目扩张 `Hermes-Net` 需求范围；`v1.1.0` 优先沉淀已在一线真实多进程 UDP 实测中暴露出的底层观测与信道标定痛点。

### 1. `v1.1.0` / `v1.1.1` — 观测精度、信道标定、策略插拔基座与热路径补强（✅ 已发布）

聚焦解决通信/网络理论在真实运行时落地时最痛的三个底层问题：**测不准、复现偏差、策略难插拔**（详见 [v1.1.0-plan.md](v1.1.0-plan.md) 与 [CHANGELOG.md](../CHANGELOG.md)；`v1.1.1` 进一步完成了零中间分配 AEAD 直封/就地解密、GF(2⁸) 256×256 LUT 加速与安全补强）。

| 模块 | 规划能力 | 解决的真实痛点 |
| :--- | :--- | :--- |
| **全链路阶段打点 (`hermes-core`)** | 扩展 `DeliveryMeta` 与发送记录钩子，支持统一单调时钟下 `enqueue → fragment → wire_tx → wire_rx → reassemble → deliver` 的微秒级阶段时间戳与包序号关联 | 精确区分“排队延迟 / 传输延迟 / 重组超时 / 错过上层融合截止窗”，支撑严谨的系统归因 |
| **在线突发与排队估计 (`hermes-core`)** | 在 `telemetry.rs` 中新增 `BurstLossEstimator`（在线估计平均突发长度、条件连续丢包率 $\hat{p}_{B\mid B}$）与 `min_rtt` 基准排队时延估计（`queueing_delay = srtt - min_rtt`） | 打破“只看平均丢包率”的盲区，区分 10% 随机丢包与 10% 突发丢包对 RS-FEC 的截然不同影响 |
| **理论校验级确定性信道库 (`hermes-transport`)** | 统一 `ChannelSimTransport` 内部三态马尔可夫核状态转移语义并内置**稳态丢包率与滞后自相关数学自检**；原生支持外生时间索引信道回放（`iid_packet_v2`、`iid_slot_v2`、`markov_v1`），内置防种子平移碰撞派生 | 杜绝不同模块间马尔可夫核定义漂移与伪随机流重叠，使模拟与实测具备顶刊级统计严谨性 |
| **核心策略 Trait 化 (`hermes-core`)** | 抽象可插拔 `FecPolicy`、`PacingPolicy`、`RecoveryPolicy` Trait（默认保留现有稳健实现，零破坏兼容） | 上层研究无需 fork `hermes-core`，即可自由替换静态/自适应 FEC、截止时间抢占或自定义速率控制 |

### 2. `v1.2.0` — 截止时间感知、分片级归因与真机 `tc netem` 标定

聚焦“传统可靠传输与周期实时控制假设破裂”的底层机制补强。

- **剩余截止时间感知原语（Time-to-Deadline Hooks）**：在发送调度器中支持携带融合周期锚点与剩余时间窗（`remaining_budget_ms`），暴露可插拔的发前前缀自适应/主动跳过回调，避免明知会迟到 10 ms 的长分片帧挤占瓶颈。
- **分片级全链路追踪与归因遥测**：支持通过可选轻量追踪钩子（默认关闭、零开销）关联单次逻辑发送的所有数据分片与 FEC 校验片的入队、队列尾丢、信道擦除、RS 解码成败及重组超时事件，直接对接 OpenMetrics / JSONL 导出。
- **`hermes-cli` 真机弱网标定套件**：增加 `hermes-cli calibrate-netem` 子命令，在 Linux `tc tbf + netem gemodel` 环境下自动测量实际暴露丢包率、突发长度分布与队列延迟并与理论模型比对。

### 3. `v1.3.0` — 异构语义多播、零知识可编程中继与码本演进原语

聚焦“传统多播、透明中继与静态版本协商假设破裂”的底层机制补强。

- **认证明文路由头 + AEAD 密文载荷边界增强**：在不泄露任何特征明文的前提下，使零知识 `RelayServer` 能基于经过 AEAD AAD 认证的轻量头字段（`priority`、前缀层级、TTL、码本版本）执行可编程转发与拥塞丢弃。
- **可插拔中继转发策略 Trait（`RelayForwardPolicy`）**：支持按订阅者异构链路/能力在密文分片层级执行安全前缀裁剪与覆盖分位数反馈聚合，缓解多播“最慢接收者”瓶颈。
- **双版本码本平滑过渡窗口（Dual-Version Grace Window）**：在 `SemanticProfile` 热重握手基础上提供可配置的过渡期与漂移指标上报通道，降低动态码本演化期间的控制面风暴。

---

## 三、前沿文献持续跟进机制（Literature Tracking Workflow）

语义网络与多智能体通信在 2025–2026 年演进极快，为了既不错过前沿共识、又不被论文噱头带偏，`Hermes-Net` 保持制度化的文献跟踪流程：

### 1. 追踪频率与目标来源
- **节奏**：每 **2–4 周**进行一次增量扫描与精读更新，每篇高价值文献按统一 6 段模板沉淀至 [docs/papers/](papers/README.md)（当前已归档 `01–23` 篇）。
- **核心关注渠道**：
  - 顶会/顶刊：`IEEE INFOCOM`、`IEEE TMC`、`IEEE/ACM ToN`、`ACM MobiSys`、`ACM CoNEXT`、`ACM SIGCOMM`、`IEEE JSAC`、`IEEE TWC`、`IEEE TCOM`、`IEEE GLOBECOM / ICC`；
  - 预印本：`arXiv cs.NI`、`cs.RO`、`cs.MA`、`cs.CR`、`eess.SP`。

### 2. 六大前沿追踪雷达
1. **数字叠加层语义传输协议**：语义 ABR、渐进前缀交付、超时抢占、排队论耦合（如 `SPAT`、`ResiGLC`、`ProSemComVLM`、`CAPS-TDPC`、`Queue-Aware SemCom`）；
2. **多智能体与具身团队协同通信**：免重训练价值/截止时间调度、VLM-VLA 协同控制面（如 `GoAgentNet`、`GOSC`、`DuoMind`、`ComVLA`、`ESC Tutorial`）；
3. **车路协同与真实弱网系统实测**：OPV2V / V2X-Sim 真实 C-V2X 约束、高丢包特征恢复与联合调度（如 `Where2comm`、`JigsawComm`、`LR-V2X`、`R'CV2X`）；
4. **知识库对齐与动态码本演化**：广播语义瓶颈、在线漂移检测与同步代价权衡（如 `Semantic Channel Theory`、`MetaCom`、`DeKAP`、`DA-AoM`）；
5. **语义通信安全与零知识中继**：拜占庭特征投毒、窃听隐私边界、密文域路由/转发（如 `Secure SemCom Survey`、`Relay SemCom Security`）；
6. **开源基础设施与零拷贝生态**：Rust 异步网络、QUIC Datagram、DLPack / GPU Direct / 边缘推理通信中间件。

### 3. 机制吸纳准入标准（Anti-Bloat Gate）
一篇前沿论文的方法，必须同时满足以下 **3 条门槛** 才允许转化为 `Hermes-Net` 的新特性：
- **模型无关性**：不要求重写或联合重训练用户的神经网络；
- **场景通用性**：至少适用于 2 类以上不同场景（如协同感知 + MARL/VLA）；
- **协议与开销纪律**：保持 AEAD 安全边界完整，且在默认配置下对无需该特性的用户保持零或可忽略开销。

不满足上述门槛的特定场景算法，一律留在独立研究仓库中验证，不进入 `Hermes-Net`。

---

## 四、版本质量与长期维护底线

- 每次 minor 版本发布前必须通过：`cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo deny check`、跨语言 `SPEC-v1` 黄金测试向量校验，以及 Python `hermes-py` 绑定测试。
- 所有性能与延迟声明均由仓库内可复现基准（`benches/`、`examples/hermes_bench.rs`、`examples/v090_chaos_mesh_bench.rs`）背书。
