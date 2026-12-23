# 23. Resource-Efficient Semantic Communication for Heterogeneous Agentic Teams (GOSC)

## 1. Metadata
- **Title**: Resource-Efficient Semantic Communication for Heterogeneous Agentic Teams
- **Authors**: Farhad Rezazadeh (UPC / BrainOmega), Hatim Chergui (i2CAT), Lingjia Liu (Virginia Tech), Merouane Debbah (Khalifa University)
- **Venue / Year**: arXiv preprint (`cs.NI`, Sep 2026)
- **arXiv Link**: [https://arxiv.org/abs/2609.39477](https://arxiv.org/abs/2609.39477)

---

## 2. Problem & Motivation
- Multi-agent and LLM-driven teams (UAVs, rescue robots, heterogeneous planners) must coordinate over scarce, fading, shared wireless channels under strict mission **deadlines** ($d_s \sim U[60, 180]$ slots).
- Existing designs treat *what* to send (semantic representation), *when* to send (AoI/VoI gating), and *how reliably* to send (UEP/rate control) in isolation, and often assume expensive end-to-end joint neural training that breaks when mixing heterogeneous planners and LLMs.

---

## 3. Architecture, Formulation & Algorithms
- **Training-Free Closed-Loop Co-Design (GOSC)**: Completely decoupled from each agent's cognitive core (classical BDI planner or LLM); operates over compact typed semantic records (`CONFIRM` 18b, `INTENT` 18b, `EVIDENCE` 34b vs. ~1,480b natural language).
- **Unified Value-vs-Cost Decision Rule (Theorems 1 & 2)**:
  - Transmits a candidate message iff its expected team value $V$ exceeds delivery price $\lambda c^\star(\bar{\gamma})$;
  - Automatically assigns more robust transmission rates (higher protection) to higher-value messages;
  - Per-slot Lagrangian scheduler is **exact** whenever radio budget stays slack (held in `95.2%–95.8%` of logged slots; heuristic exact in `99%`).
- **Common-Knowledge Broadcast Loop (Proposition 1)**: Edge coordinator broadcasts fused shared state $\ell_E$ so each agent knows $\ell_k = \ell_E + \delta_k$ and never re-sends already-known facts.
- **Value Error Robustness (Proposition 2)**: Proves mathematically and empirically that **coarse semantic value estimates suffice**—retaining efficiency even under `7×` estimation errors (rank correlation $\ge 0.89$), whereas content-blind scheduling fails.

---

## 4. Experimental Setup & Quantitative Findings
- **Tasks**: Multi-agent Search and Deadline-Constrained Rescue (`N=32` grid, Rayleigh block fading + finite-blocklength errors + `16–64 bit` packet overhead + lossy/delayed downlink + shared uplink) plus heterogeneous LLM–planner teams (`Qwen2.5-3B`, `Llama-3.2-3B`, `Qwen2.5-7B`).
- **Efficiency Gains**:
  - **`1.2–8.5×` fewer uplink channel uses** than tuned periodic semantic baselines at identical mission completion targets;
  - Up to **`16.6×` fewer uplink channel uses** and **`13.8×` lower total uplink+downlink cost** under realistic packet overheads;
  - **`3.2–3.5×` fewer channel uses** across all three heterogeneous LLM backbones;
  - Outperformed tuned periodic schedules in **`20 / 24`** value-estimator configurations even with order-of-magnitude noise.

---

## 5. Critical Assessment & Limitations
- Evaluated in discrete-slot grid simulations assuming reliable HARQ acknowledgements and centralized edge coordinator broadcasts rather than live multi-process UDP/SHM/relay meshes with peer churn and adversarial packet corruption.
- Strongly validates **training-free, model-agnostic communication layers** where application-level coarse priority/value signals (`SendOptions::priority` + `ttl` + `SemanticGate`) drive transport-layer scheduling and UEP.

---

## 6. Protocol & Systems Takeaways for Hermes-Net (`v0.9.0`)
1. **Validates Hermes-Net's Core Architecture**: Proves rigorously that a **training-free overlay transport** accepting coarse application priorities/deadlines (`SendOptions::priority` + `with_ttl`) and coupling them with event-triggered gating (`SemanticGate`) + Prefix UEP-FEC achieves near-optimal team efficiency across heterogeneous LLM/VLA/planner agents.
2. **Pre-1.0 Multi-Agent Chaos & Deadline Benchmark (`v090_chaos_mesh_bench.rs`)**: Motivates testing 16-node heterogeneous meshes under shared bandwidth caps, ResiGLC burst loss, dynamic peer churn, and tight per-frame deadlines to verify bounded memory, deadline-miss reduction, and stability before freezing `v1.0.0`.
