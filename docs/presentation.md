# Diffusion World Model (`diffusion-wm`) — Presentation Guide

A complete technical reference for presenting how `diffusion-wm` works, its inputs and outputs, model architecture, Rectified Flow + Diffusion Forcing formulation, Model Predictive Control (MPC) loop, and local Mac / HTML demo results.

---

## 1. High-Level Overview (The "30-Second Pitch")

Traditional Reinforcement Learning (RL) learns a direct policy ("image → action") through millions of online trial-and-error simulator steps. **Diffusion World Model (`diffusion-wm`)** instead learns a **latent physics simulator** offline from recorded demonstrations, then plans actions at test time by imagining future outcomes in latent space.

The system consists of three modular components:

1. **The Eyes — Frozen Pretrained SD-VAE (`SDVAEWrapper`, 83.7M params, NOT trained)**
   Compresses `128×128×3` RGB frames ($8\times$ spatial downsampling) into compact `4×16×16` spatial latents (`48×` smaller), preserving spatial geometry while letting training focus 100% on dynamics.
2. **The Brain — Spatio-Temporal Causal DiT (`SpatioTemporalDiT`, 24.0M trainable params)**
   The **only** trained component. Given past context latent(s), current proprioception, and candidate action chunks, it predicts a **Rectified Flow velocity field** to denoise future latent frames and agent proprioception.
3. **The Planner — Closed-Loop MPC (`WorldModelPolicy` + `GradientSolver` / `CEMSolver`)**
   At test time, rolls out candidate action sequences for $K=4$ fast Euler ODE steps, measures latent + proprioception MSE against a target Goal image, optimizes the action sequence (via backpropagation through the ODE or elite sampling), executes the first `receding_horizon=2` macro-steps, and replans.

```mermaid
flowchart LR
    Obs["Env RGB Obs<br/>(128x128x3)"] --> VAE_E["Frozen SD-VAE Encoder<br/>(8x downsample)"]
    Goal["Target Goal RGB<br/>(128x128x3)"] --> VAE_E
    VAE_E -->|"ctx_vis (4x16x16)"| Planner
    VAE_E -->|"goal_vis (4x16x16)"| Cost
    Prop["Proprioception<br/>4-D: x, y, vx, vy"] --> Planner

    subgraph Planner["MPC Loop (GradientSolver / CEMSolver)"]
        Cand["Candidate Actions<br/>(N=32, H=5, dim=10)"] --> ODE["4-Step Euler ODE Rollout<br/>via SpatioTemporalDiT"]
        ODE -->|"pred_vis, pred_proprio"| Cost["Goal Cost:<br/>MSE(vis) + 0.02 MSE(proprio)"]
        Cost -->|"backprop / elite update"| Cand
    end

    Cand -->|"First 2 macro-steps<br/>(10 raw env steps)"| Env["Push-T Simulator<br/>(swm/PushT-v1)"]
    Env --> Obs
```

---

## 2. Inputs & Outputs Across Every Stage

### 2.1 Environment & Data Representation (Push-T vs. Visual AntMaze)

| Property | Push-T (`swm/PushT-v1`) — **Demoed Locally** | Visual AntMaze (`swm/OGBAntMaze-v0`) |
| :--- | :--- | :--- |
| **Raw RGB Input** | `128 × 128 × 3` (`49,152` values/frame) | `64 × 64 × 3` (`12,288` values/frame) |
| **VAE Latent Shape** | `4 × 16 × 16` (`1,024` values/frame) | `4 × 8 × 8` (`256` values/frame) |
| **Patch Size & Grid** | `patch_size = 2` → `8 × 8 = 64` visual tokens (`patch_dim = 16`) | `patch_size = 1` → `8 × 8 = 64` visual tokens (`patch_dim = 4`) |
| **Raw Action (`action_dim`)** | `2-D` (`dx, dy` agent delta) | `8-D` (8-DoF joint torques) |
| **Macro-Step (`frameskip=5`)** | `10-D` stacked action (`2 × 5`) | `40-D` stacked action (`8 × 5`) |
| **Proprioception (`proprio_dim`)** | `4-D` (`agent_x, agent_y, vx, vy`) | `27-D` (`qpos[2:] + qvel`) |
| **DiT Tokens per Frame** | `66` (`64` visual + `1` proprio + `1` action token) | `65` (`64` visual + `1` proprio) |

*Note: All continuous non-pixel columns (`action`, `proprio`, `state`) are z-score normalized using training statistics saved in `normalizer.pt`.*

---

### 2.2 Stage A — Offline Training (`diffusion_wm/train.py`)

**Inputs per batch (`num_steps = 8`, `frameskip = 5`, `history_size = 3`):**
- **Visual clip**: `pixels` `(B, 8, 3, 128, 128)` (or precomputed FP16 `vae_latents` `(B, 8, 4, 16, 16)`).
- **Stacked actions**: `action` `(B, 8, 10)` — temporally shifted so frame `0` receives a learned `null_action_emb`, and frame `t >= 1` receives `action_embed(a_{t-1})` (the action transitioning $x_{t-1} \rightarrow x_t$).
- **Proprioception**: `proprio` `(B, 8, 4)`.
- **Per-frame flow times** $\tau \in [0, 1]$ `(B, 8)` sampled by `_sample_training_tau`:
  - Context length `c_len` is spread evenly across `1, 2, 3` (`1..min(history_size, seq_len - 1)`), so the model learns both 1-frame evaluation starts and multi-frame context windows.
  - Context frames ($t < c_{\text{len}}$) receive near-clean flow times $\tau_t \sim \mathcal{U}(1 - 0.10, 1.0) = [0.90, 1.0]$ (`ctx_noise_std=0.10`) for robustness against rollout drift.
  - Future frames ($t \ge c_{\text{len}}$) are split **50/50** between synchronized $\tau$ (supporting parallel rollouts) and independent per-frame $\tau_t$ (supporting autoregressive rollouts).
- **Linearly interpolated noisy inputs**:
  $$z_{\text{vis}}(\tau) = (1 - \tau)\,\epsilon_{\text{vis}} + \tau\,z_{\text{vis}}^*, \qquad z_{\text{p}}(\tau) = (1 - \tau)\,\epsilon_{\text{p}} + \tau\,p^*$$

**Outputs & Loss:**
- Model outputs velocity predictions `v_vis` `(B, 8, 4, 16, 16)` and `v_proprio` `(B, 8, 4)`.
- **Rectified Flow velocity MSE** computed only on future (non-context) frames:
  $$\mathcal{L} = \mathcal{L}_{\text{vis}}\big(\hat{v}_{\text{vis}},\, z_{\text{vis}}^* - \epsilon_{\text{vis}}\big) + 1.0 \cdot \mathcal{L}_{\text{proprio}}\big(\hat{v}_{\text{p}},\, p^* - \epsilon_{\text{p}}\big)$$

---

### 2.3 Stage B — Imagination / Rollout (`DiffusionWorldModel.rollout`)

**Inputs:**
- Context latent `ctx_vis` `(N, H_ctx, 4, 16, 16)` and context proprio `ctx_proprio` `(N, H_ctx, 4)` (at eval `H_ctx = 1`).
- Candidate action sequence `actions` `(N, T_plan, 10)` (up to `horizon = 5` macro-steps = `25` raw simulator steps).
- Initial future state `init_vis` at $\tau = 0$:
  - **Deterministic zeros** (`rollout_noise_scale = 0.0`) during MPC planning for stable, low-variance gradients.
  - **Gaussian noise** $\mathcal{N}(0, I)$ (`sigma = 1.0`) in interactive diffusion/counterfactual visualizations.

**Outputs:**
- Full trajectory `predicted_embed_0` `(B, S, H_ctx + T_plan, 4, 16, 16)` and `predicted_proprio_0` `(B, S, H_ctx + T_plan, 4)` after integrating the learned ODE $\frac{dz}{d\tau} = v_\theta(z, \tau, a)$ from $\tau = 0 \to 1$ in $K = 4$ Euler steps ($\Delta\tau = 0.25$).
- Decoded RGB images `(..., 3, 128, 128)` via the frozen SD-VAE decoder **only** when rendering GIFs, storyboards, or the HTML/Jupyter demos.

---

### 2.4 Stage C — Closed-Loop MPC Planning (`diffusion_wm/planning_eval.py`)

**Inputs at each replanning step:**
- Current RGB observation (`128×128×3`), current `4-D` proprioception, and target Goal RGB (`128×128×3`) + Goal `4-D` proprioception.

**Optimization (`pusht_gd.yaml`):**
- `GradientSolver` optimizes `num_samples = 32` candidate action plans (`horizon = 5`) for `n_steps = 25` AdamW steps (`lr = 0.1`, `min_its = 10`), backpropagating directly through the 4-step Euler ODE (with single-level rollout gradient checkpointing).
- **Planning Cost (`criterion`)** summed over the last `cost_last_n = 2` predicted steps:
  $$\text{Cost} = \sum_{t = T-1}^{T} \Big(\text{MSE}(z_{\text{pred}, t},\, z_{\text{goal}}) + 0.02 \cdot \text{MSE}(p_{\text{pred}, t},\, p_{\text{goal}})\Big)$$

**Outputs:**
- The lowest-cost action sequence; the policy executes the first `receding_horizon = 2` macro-steps (`2 × 5 = 10` raw simulator steps) in `PushT`, then re-observes and replans (up to `eval_budget = 45` macro-steps).
- **Success Criterion (`PushT.eval_state`)**: L2 distance over `[agent_x, agent_y, block_x, block_y]` in `512×512` coordinates `< 20 px` **and** block angle error `< 20°` ($\pi/9$).

---

## 3. Model Architecture Details

### 3.1 Exact Parameter Breakdown (Measured on `pusht_dwm_object.ckpt`)

| Module | Parameters | Trainable? | Role |
| :--- | ---: | :---: | :--- |
| **`SDVAEWrapper` (Total)** | **83,653,863** | Frozen | Pretrained `stabilityai/sd-vae-ft-mse` |
| ↳ VAE Encoder | 34,163,592 | Frozen | RGB `128×128×3` → `4×16×16` latent (`× 0.18215`) |
| ↳ VAE Decoder | 49,490,179 | Frozen | Latent `4×16×16` → RGB `128×128×3` (viz only) |
| **`SpatioTemporalDiT`** | **23,799,956** | **Trained** | Factorized Spatio-Temporal Causal DiT backbone |
| **`action_embed` + `null_action_emb`** | **152,448** | **Trained** | Stacked action MLP (`10 → 384 → 384`) + frame-0 token |
| **Total Trainable** | **23,952,404** | **22.3%** | Only dynamics & conditioning are learned |
| **Total Model** | **107,606,267** | — | Complete world model checkpoint (`431 MB`) |

### 3.2 `SpatioTemporalDiT` Internal Dataflow (`diffusion_wm/models/dit.py`)

```mermaid
flowchart TB
    Z["Noisy Visual Latent<br/>(B, T, 4, 16, 16)"] -->|Patchify p=2 + Linear| VT["64 Visual Tokens<br/>(B, T, 64, 384)"]
    P["Noisy Proprio (B, T, 4)"] -->|MLP| PT["1 Proprio Token<br/>(B, T, 1, 384)"]
    A["Shifted Action Emb (B, T, 384)"] -->|MLP| AT["1 Action Token<br/>(B, T, 1, 384)"]

    VT & PT & AT -->|Concat along token dim| TOK["66 Tokens per Frame<br/>+ spatial_pos_embed + temporal_pos_embed"]

    TAU["Flow Time tau (B, T)"] -->|Sinusoidal + MLP| COND["Per-Frame Conditioning c<br/>(B, T, 384)"]
    A -->|action_cond_proj| COND

    TOK & COND --> BLK["6x SpatioTemporalDiTBlock<br/>(depth=6, hidden=384, heads=6, dim_head=64)<br/>1. Bidirectional Spatial Attn (B*T, 66, 384)<br/>2. Causal Temporal Attn (B*66, T, 384)<br/>3. Pointwise MLP (384 -> 1536 -> 384)<br/>All modulated by AdaLN-Zero (9 params from c)"]

    BLK --> VH["vis_head (FinalAdaLNHead)<br/>-> Unpatchify -> v_vis (B, T, 4, 16, 16)"]
    BLK --> PH["proprio_head (FinalAdaLNHead)<br/>-> v_proprio (B, T, 4)"]
```

**Why Factorized Spatio-Temporal Attention + Diffusion Forcing?**
- **Factorization** reduces attention cost from $O((T \cdot N)^2)$ to $O(T \cdot N^2 + N \cdot T^2)$ while separating within-frame scene physics (spatial) from across-frame dynamics (causal temporal).
- **Spatial Action Token (`use_action_token=True`)** lets every visual patch directly attend to the push action vector inside spatial self-attention alongside global AdaLN-Zero modulation, strengthening action sensitivity.
- **Rectified Flow Straight Lines** enable $K = 4$ ODE steps instead of $50\text{–}1000$ DDPM steps, making backpropagation through the rollout fast enough for real-time gradient-based MPC.

---

## 4. Training Metrics & Local Mac / HTML Results

### 4.1 Kaggle Training Run (`outputs/kaggle_pusht_latest/...`)
- **Schedule:** 15 epochs, `batch_size = 32`, `limit_train_batches = 2500`, `16-mixed`, AdamW (`lr = 2e-4`, cosine decay + 5% warmup), `2h 17m 30s` training time.
- **Convergence (`lightning_logs/version_0/metrics.csv`):**
  - `train/loss_epoch`: `0.6792` (epoch 0) → `0.0795` (epoch 14)
  - `val/loss`: `0.2798` (epoch 0) → `0.0890` (epoch 14)
  - `val/ode_vis_mse`: `0.0721` (epoch 0) → `0.0380` (epoch 14)
  - `val/ode_proprio_mse`: `0.0039` (epoch 0) → `0.0002` (epoch 14)

### 4.2 Local Mac MPS & Standalone HTML Demo (`notebooks/local_mac_pusht.ipynb` & `outputs/local_mac/diffusion_wm_demo.html`)
- **Runtime:** Loaded `431 MB` checkpoint onto Apple Silicon `mps:0` in `0.9s`.
- **10-Episode Closed-Loop Benchmark (`goal_offset_25_midpush_val.pt`, `pusht_gd`, `num_samples=32`, `eval_budget=45`):**
  - Recorded in [rollout_results.json](file:///Users/hanriman/Documents/github/prod/ai/wm/diffusion-wm/outputs/local_mac/visualizations/rollout_results.json) and embedded in [diffusion_wm_demo.html](file:///Users/hanriman/Documents/github/prod/ai/wm/diffusion-wm/outputs/local_mac/diffusion_wm_demo.html) (`25.3 MB`):
  - **Solved 3 / 10 episodes (30%)**:
    - **Episode 0**: **Solved** in `25` steps
    - **Episode 4**: **Solved** in `16` steps
    - **Episode 7**: **Solved** in `21` steps
    - *(Remaining 7 episodes hit the `45`-step timeout; mean steps on solved episodes = `20.7`)*

### 4.3 How to Present the Interactive HTML Demo (`diffusion_wm_demo.html`) & Notebook Sliders
1. **Tab 1 — Closed-Loop MPC (Plan & Act):**
   - Scrub **Real Env Step $t$**, **Imagined Future Step $k$** (`+1..+5`), and **Diffusion ODE Step $\tau$** (`0.00 → 1.00`).
   - Shows three panels side-by-side: **Real Environment** (with red action vector HUD), **WM Imagined Future** (what the world model predicted for that plan), and **Target Goal**.
2. **Tab 2 — Diffusion & Counterfactual Dreams:**
   - Switch between action presets (**`EXPERT`**, **`UP`**, **`DOWN`**, **`LEFT`**, **`RIGHT`**) and **Gaussian Noise ($\sigma=1.0$)** vs **Deterministic Flow ($\sigma=0.0$)**, animating $\tau = 0 \to 1$ to demonstrate that the world model genuinely reacts to different actions and scores lower planning cost for goal-directed actions.
3. **Static Slide Visuals (`outputs/local_mac/visualizations/`):**
   - `training_curves.png` — Training/validation velocity loss & 4-step ODE rollout MSE curves.
   - `world_model_dreams_ep*.png` — 4-row comparison: Ground Truth, SD-VAE Reconstruction, Diffusion WM Dream, and `|GT - Dream|` error map.
   - `rollout_storyboard_ep*.png` & `rollout_ep*.gif` — Closed-loop MPC rollout storyboards and animations.
