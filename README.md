# 🔒 TrustFed
### Privacy-Preserving Federated Learning for Financial Fraud Detection

TrustFed is a modular, decoupled **Federated Learning (FL) framework** that enables decentralized financial institutions (banks) to collaboratively train a PyTorch fraud-detection model **without sharing raw transaction data**. Privacy is implemented as **client-side DP-SGD** (per-example gradient clipping, calibrated Gaussian noise, Poisson batch sampling, and an Opacus RDP privacy accountant) applied on each client node before any update leaves the institution.

> **Scope note:** TrustFed is a research/teaching prototype. Pairwise-masking **Secure Aggregation (SecAgg)** is implemented behind `SECAGG_ENABLED`, but the reference deployment still has no TLS and is not hardened for production. See [Threat Model & Limitations](#threat-model--limitations) for what SecAgg hides from the honest-but-curious aggregator and what remains out of scope.

---

## Architecture Overview

```
┌────────────────────────────────────────────────────────────────────┐
│                     TrustFed Architecture                          │
│                                                                    │
│   ┌──────────┐   register/fetch   ┌──────────────────────────┐   │
│   │  Bank A  │ ──────────────────▶│                          │   │
│   │  (Node)  │ ◀────────────────── │   FastAPI Orchestrator   │   │
│   └──────────┘   DP + masked update │                          │   │
│                                    │  • Weighted FedAvg       │   │
│   ┌──────────┐                     │  • Pairwise-mask SecAgg  │   │
│   │  Bank B  │ ◀──────────────────▶│  • Straggler Watchdog    │   │
│   │  (Node)  │                     │  • SQLite Persistence    │   │
│   └──────────┘                     │  • .pt Checkpointing     │   │
│                                    │  • REST + Export API     │   │
│                                    └──────────────────────────┘   │
│   ┌──────────┐                              │                      │
│   │  Bank C  │ ◀────────────────────────────┘                     │
│   │  (Node)  │                                                     │
│   └──────────┘                                                     │
│                                                                    │
│          ┌────────────────────────────────────┐                    │
│          │  Dashboard (CLI + Web Monitor)     │                    │
│          │  Chart.js curves, Non-IID shards,  │                    │
│          │  JSON/CSV session report download  │                    │
│          └────────────────────────────────────┘                    │
└────────────────────────────────────────────────────────────────────┘
```

### Secure Aggregation (optional, `SECAGG_ENABLED=1`)

When enabled, each client masks its sample-weighted update before upload and the orchestrator only ever sees masked tensors:

1. **Masking.** Client `i` derives pairwise masks `m_ij` with every other round participant from `SECAGG_SHARED_SECRET` (plus an optional zero-sum self-mask `r_i`). It uploads `n_i·x_i + Σ m_ij + r_i`; individual updates are no longer visible to the server.
2. **Aggregation.** With all clients present, `+m_ij` and `-m_ji` cancel, self-masks sum to zero, and the server recovers `Σ n_i·x_i` then divides by `Σ n_i` for weighted FedAvg.
3. **Two-phase dropout recovery.** If clients miss the round deadline, the server pauses aggregation and advertises the dropped set and surviving clients via `/session/status`. Survivors submit **mask-cancellation shares for the dropped peers only** through `POST /model/secagg/recovery`; masks shared among survivors remain secret. Aggregation resumes once every survivor has contributed, or the session fails cleanly after the recovery timeout.
4. **Backward compatibility.** With `SECAGG_ENABLED=0` (the default), the original plaintext update path and plain FedAvg aggregation are unchanged.

> SecAgg hides individual updates from an honest-but-curious aggregator, but it is **not** a complete production protocol: the shared secret is bootstrapped out-of-band, there is no per-pair key agreement or verifiable secret sharing, and an actively malicious server can still manipulate/deny the protocol. See [Threat Model & Limitations](#threat-model--limitations).

---

## Project Structure

```
minor project/
├── trustfed/
│   ├── config.py                   # Centralised configuration (FL, DP, SecAgg, Data, Server)
│   ├── models/fraud_net.py         # BatchNorm/ReLU/Dropout MLP for tabular fraud classification
│   ├── data/partitioner.py         # Non-IID Dirichlet partitioner + Dataset class
│   ├── privacy/dp_engine.py        # Per-sample clipping, Gaussian noise, Opacus RDP accounting
│   ├── privacy/secagg.py           # Pairwise masks, zero-sum self-masks, dropout recovery
│   ├── client/
│   │   ├── node.py                 # ClientNode engine (register → fetch → train → DP → upload)
│   │   └── run_client.py           # CLI runner (supports --drop-after-round for dropout demos)
│   ├── server/
│   │   ├── aggregator.py           # Weighted FedAvg aggregation + .pt checkpointing
│   │   ├── database.py             # SQLAlchemy ORM (sessions, nodes, round_logs, checkpoints)
│   │   ├── orchestrator.py         # FastAPI orchestrator, straggler watchdog, export API
│   │   └── run_server.py           # Uvicorn server entrypoint
│   └── benchmarks/
│       └── compare_baselines.py    # Centralised vs. FL vs. TrustFed (3 DP noise regimes)
├── dashboard/monitor.py            # Live Rich CLI + Chart.js web monitor (:8080)
├── scripts/demo_secagg_dp.py       # In-process DP-SGD + SecAgg demo with dropout recovery
├── tests/
│   ├── test_trustfed.py            # Unit tests (FedAvg, DP, partitioner, FraudNet)
│   └── test_integration.py         # Integration tests (3-node lifecycle, dropout, benchmarks)
├── artifacts/benchmarks/           # Generated JSON, CSVs, and Matplotlib PNG figures
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Quickstart (3+ Bank Nodes, Windows PowerShell & Bash)

### 1. Install Dependencies

```powershell
# Activate virtual environment (Windows PowerShell)
.\env\Scripts\Activate.ps1
# Or create one: python -m venv env ; .\env\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

### 2. Start the FastAPI Orchestrator Server

Open **Terminal 1**:
```powershell
python -m trustfed.server.run_server
```
Swagger API docs will be available at **http://127.0.0.1:8000/docs**.

### 3. Launch 3 Bank Client Nodes (Non-IID Partitions)

Open **3 separate terminals** (one per bank):

**Terminal 2 (Alpha Bank — Non-IID Shard 0):**
```powershell
python -m trustfed.client.run_client --client-id bank_A --client-idx 0 --name "Alpha Bank"
```

**Terminal 3 (Beta Bank — Non-IID Shard 1):**
```powershell
python -m trustfed.client.run_client --client-id bank_B --client-idx 1 --name "Beta Bank"
```

**Terminal 4 (Gamma Bank — Non-IID Shard 2):**
```powershell
python -m trustfed.client.run_client --client-id bank_C --client-idx 2 --name "Gamma Bank"
```

> **Optional Dropout / Straggler Demo:** To simulate `bank_C` crashing mid-session after Round 2 while `bank_A` and `bank_B` continue after the round deadline, set a shorter timeout (e.g., `$env:FL_ROUND_TIMEOUT=15` on the server terminal) and launch Bank C with:
> ```powershell
> python -m trustfed.client.run_client --client-id bank_C --client-idx 2 --name "Gamma Bank" --drop-after-round 2
> ```

### 4. Start a Federated Training Session

**Terminal 5 (Windows PowerShell):**
```powershell
Invoke-WebRequest -Uri "http://127.0.0.1:8000/session/start" `
  -Method POST `
  -Headers @{"X-API-Key"="trustfed-secret-2024"} `
  -ContentType "application/json" `
  -Body '{"name":"fraud_v1","num_rounds":10}' | Select-Object -ExpandProperty Content
```

*(macOS / Linux / Git Bash)*:
```bash
curl -X POST http://127.0.0.1:8000/session/start \
  -H "X-API-Key: trustfed-secret-2024" \
  -H "Content-Type: application/json" \
  -d '{"name":"fraud_v1","num_rounds":10}'
```

### 5. Monitor Live Telemetry (`localhost:8080`)

The web dashboard is a **separate process** from the orchestrator. Keep the
orchestrator running in one terminal, then start the dashboard in another:

**Terminal 6 (Web Dashboard with Chart.js & JSON/CSV Export):**
```powershell
python -m dashboard.monitor
```
This starts **http://127.0.0.1:8080** by default (`--host 0.0.0.0` to expose it
on the LAN, `--web-port 8091` for another port). Open that URL in your browser
to view:
- Live Loss, Accuracy, F1-Score, and Cumulative $\varepsilon$ growth charts
- Active vs. Dropped/Timed-out client status and latest `.pt` checkpoint path
- Non-IID bank shard sizes & fraud ratios
- **Download JSON Report** / **Download CSV Report** buttons

*(Or run the live Rich terminal view)*:
```powershell
python -m dashboard.monitor --cli --interval 3
```

### 6. Run Baseline & Privacy–Utility Benchmarks

```powershell
python -m trustfed.benchmarks.compare_baselines --rounds 8 --num-clients 3
```

This evaluates **Centralised (Pooled)** vs. **FL (`FedAvg`, no DP)** vs. **TrustFed (`FedAvg` + client-side DP-SGD)** across three noise multipliers ($\sigma \in \{0.6, 1.1, 2.0\}$ at $\delta = 10^{-5}$), with Opacus RDP accounting and an optional multi-seed sweep.

Reports include accuracy, precision, recall, F1, ROC-AUC, **AUPRC (average precision)**, and confusion-matrix counts (**TP / FP / TN / FN**). By default each method runs over **3 consecutive seeds** (`--seed`, `--seed+1`, `--seed+2`) and artifacts report the **mean ± standard deviation** across seeds; use `--num-seeds` or `--seeds` to change this.

Exports:
- `artifacts/benchmarks/baseline_comparison.json` (includes `seeds`, `per_seed`, and `*_std` fields)
- `artifacts/benchmarks/baseline_comparison.csv` (mean and std columns per metric)
- `artifacts/benchmarks/round_metrics.csv` (per-round mean/std metrics)
- `artifacts/benchmarks/accuracy_f1_rounds.png`
- `artifacts/benchmarks/privacy_utility_tradeoff.png`

### 7. Run the DP + SecAgg End-to-End Demo

`scripts/demo_secagg_dp.py` runs a complete **in-process** 3-bank consortium with both **DP-SGD and Secure Aggregation enabled**—no running orchestrator or separate client processes required. It trains each bank locally with the real `DPEngine`, masks each sample-weighted update with pairwise masks, runs normal rounds where the masks cancel, then simulates `bank_C` dropping mid-round so the server pauses and requests mask-cancellation shares from `bank_A` and `bank_B`. The script prints a round-by-round table showing active vs. dropped clients, SecAgg recovery status, cumulative worst-case $\varepsilon$, and final AUPRC / ROC-AUC.

```powershell
python scripts/demo_secagg_dp.py
```

Common options:

```powershell
# Longer run with more local DP-SGD steps per round
python scripts/demo_secagg_dp.py --rounds 4 --samples 2400 --steps-per-round 6

# Reproducible run without the summary table (useful in CI)
python scripts/demo_secagg_dp.py --seed 7 --quiet
```

The demo forces `SECAGG_ENABLED=1` for its lifetime, uses a temporary SQLite database and checkpoint directory, and restores all configuration and global state when it exits.

### 8. Run Automated Unit & Integration Tests

```powershell
python -m pytest tests/ -v --tb=short
```

---

## Threat Model & Limitations

TrustFed is a **research and teaching prototype**. The guarantee below is only meaningful under the stated assumptions; it is not a production privacy certification.

### 1. Trust assumptions

| Component | Assumed trust | Notes |
|---|---|---|
| **Bank / client node** | Trusted to enforce its own local data boundary and run the DP code correctly | A compromised client device can read raw records, skip clipping/noise, or poison its update. DP cannot protect data from the device that already holds it. |
| **Central orchestrator** | **Honest-but-curious** | Follows the protocol but may inspect message metadata, participant lists, sample counts, timings, evaluation metrics, and checkpoint data. With `SECAGG_ENABLED=1` it receives only masked updates and dropped-peer recovery shares; with SecAgg disabled it sees each client's individual update. |
| **Network** | **Untrusted** | Calls use a shared `X-API-Key` header, but the reference deployment runs over **plain HTTP**; there is no TLS or transport encryption. |
| **Other clients** | Semi-honest / not trusted with raw data | Clients only exchange model updates (masked under SecAgg) through the orchestrator. |

**Secure Aggregation is optional and disabled by default.** When `SECAGG_ENABLED=1`, the server does **not** see individual model updates: clients upload sample-weighted pairwise-masked tensors, masks cancel across survivors, and the server only recovers the aggregate. It still sees participant identities, sample counts, timing, dropped-client status, and (only for clients that actually dropped) mask-cancellation shares. With `SECAGG_ENABLED=0`, the server sees each client's individual noise-protected update before FedAvg, as in the original design.

**SecAgg bootstrap caveat:** all clients share a configured `SECAGG_SHARED_SECRET` and derive pairwise mask streams from it. The server does not know this secret, but the secret must be distributed out-of-band and rotated. This is a prototype simplification, not authenticated per-pair key agreement or verifiable secret sharing.

### 2. What the privacy guarantee covers

Training uses **example-level DP-SGD** inside each client:

1. Poisson-sampled mini-batches (`DPDataLoader`) with rate $q = \text{batch\_size}/n_k$.
2. Per-example gradient clipping to $L_2$ norm $C$ (`DP_MAX_GRAD_NORM`).
3. Calibrated Gaussian noise $\mathcal{N}(0, \sigma^2 C^2 I)$ added to the clipped sum.
4. Privacy accounting by the **Opacus RDP accountant** (`DPEngine.record_steps`), converted to $(\varepsilon, \delta)$ at the configured $\delta$.

Under the honest-but-curious-server assumption, this bounds what an adversary can learn about any **single training example** from the released model updates — including membership-inference and gradient-inversion style attacks — by an $(\varepsilon, \delta)$ budget. Cumulative $\varepsilon$ is tracked per client; the orchestrator enforces the worst-case (maximum) client spend, because one client's update can reveal that client's data.

The accounting is only valid if the DP-SGD implementation is used as intended (Poisson sampling, correct sampling rate, clipping before noise, and no batch normalization statistics that couple examples). The model uses `BatchNorm1d`; `DPEngine.prepare_model` freezes it in evaluation mode so per-example gradients are well defined.

**SecAgg is orthogonal to DP.** DP-SGD bounds what can be inferred from released values; SecAgg hides the individual masked update from the server during aggregation. With `SECAGG_ENABLED=1`, the server sees only the aggregate (and dropped-peer mask shares), so it cannot run per-client gradient-inversion or update-inspection attacks. DP still matters because the aggregate itself is released and may be trained on sensitive records over many rounds.

### 3. What it does **not** protect against

- **A compromised client device or insider.** Anyone who can read the bank's raw records, steal `SECAGG_SHARED_SECRET`, or modify the training loop is outside the DP/SecAgg threat model.
- **A malicious (not merely curious) aggregator.** The server can drop or reorder updates, return a poisoned global model, or deny service. SecAgg does not provide input validation, verifiable aggregation, integrity, or availability; a malicious server can also deviate from the masking protocol.
- **A leaked or weak `SECAGG_SHARED_SECRET`.** Anyone holding the shared secret can derive the pairwise masks and recover individual updates. There is no per-pair authenticated key agreement or forward secrecy in this prototype.
- **Side-channel and metadata leakage.** Update size, submission timing, round participation, client IDs, dropped-client status, and recovery requests remain visible. Traffic analysis is not addressed.
- **Unencrypted transport.** The default deployment is plain HTTP with a static API key; an on-path attacker can read or modify updates or recovery shares. Deploy behind TLS and rotate credentials for any real use.
- **Unbounded repeated queries.** The $(\varepsilon, \delta)$ guarantee degrades with more rounds/steps. Very large $\varepsilon$ (or small $\delta$ reported without careful accounting) provides weak practical protection.
- **Model misuse or memorisation outside the DP release.** Downstream copies, logs, or exported checkpoints are not automatically protected once released.
- **Formal verification.** The accountant follows Opacus' RDP implementation and the configured sampling assumptions; this repository does not include an independent privacy or SecAgg audit.

### 4. Known limitations

- **Synthetic / tabular data scale.** Benchmarks use generated tabular transactions (`generate_synthetic_transactions`, optionally cached as Parquet), not production bank data. Dataset size, feature count, and fraud ratio are small enough for CPU runs.
- **Simulated multi-client orchestration.** `compare_baselines.py` runs clients sequentially in one process; the FastAPI orchestrator coordinates separate client processes but is still a local demo, not a real cross-institution deployment.
- **Server visibility depends on configuration.** With `SECAGG_ENABLED=1`, individual updates are hidden from the honest-but-curious server, but metadata and dropped-peer recovery shares remain visible. With SecAgg disabled, the server sees each individual noise-protected update before aggregation.
- **SecAgg bootstrap and recovery assumptions.** Pairwise masks are derived from one shared client-side secret. There is no per-pair key agreement, no verifiable secret sharing, and no protection if the secret is leaked. Dropout recovery assumes at least two surviving clients and that survivors honestly submit the requested shares.
- **Checkpoint metadata is plaintext.** Model weights are saved with `torch.load(..., weights_only=True)` and metadata is written to a JSON sidecar; neither is encrypted at rest.
- **Static shared API key.** The reference server uses one API key for all clients; there is no per-client authentication, authorization, or key rotation. Empty/whitespace API keys are rejected by the server.
- **DP hyperparameters are static defaults.** $\sigma$, $C$, and $\delta$ come from configuration/environment variables; they are not tuned per dataset or audited automatically.
- **Benchmark randomness.** Multi-seed runs reduce variance in reported metrics, but the default 3 seeds are a demonstration, not a statistical guarantee.

---

## Production Deployment (TLS & Key Management)

The reference server binds to `127.0.0.1:8000` over plain HTTP and reads a shared API key from `FL_API_SECRET`. For any real deployment:

1. **Terminate TLS in front of the orchestrator.** Prefer a reverse proxy (Caddy, nginx, Traefik) that handles certificates and forwards only HTTPS traffic to the FastAPI app. Example nginx location:
   ```nginx
   location / {
       proxy_pass http://127.0.0.1:8000;
       proxy_set_header Host $host;
       proxy_set_header X-Forwarded-Proto https;
   }
   ```
   Or run Uvicorn directly with certificates:
   ```powershell
   $env:FL_API_SECRET = "<long-random-secret>"
   python -m uvicorn trustfed.server.orchestrator:app `
     --host 0.0.0.0 --port 8443 `
     --ssl-keyfile /etc/ssl/private/trustfed.key `
     --ssl-certfile /etc/ssl/certs/trustfed.crt
   ```
2. **Use strong, per-environment secrets.** Set `FL_API_SECRET` and `SECAGG_SHARED_SECRET` from a secret manager or environment file; never commit them or reuse the development defaults. Empty/whitespace API keys are rejected by the server.
   ```bash
   export FL_API_SECRET="$(openssl rand -base64 48)"
   export SECAGG_SHARED_SECRET="$(openssl rand -base64 48)"
   export SECAGG_ENABLED=1
   ```
   On Windows PowerShell:
   ```powershell
   $env:FL_API_SECRET = -join ((1..48) | ForEach-Object { [char](Get-Random -InputObject (48..122)) })
   $env:SECAGG_SHARED_SECRET = -join ((1..48) | ForEach-Object { [char](Get-Random -InputObject (48..122)) })
   $env:SECAGG_ENABLED = "1"
   ```
3. **Restrict network exposure.** Bind the app to a private interface, require TLS at the proxy, and limit which client hosts can reach `/client/register`, `/model/update`, and `/model/secagg/recovery`.
4. **Rotate and scope credentials.** The prototype uses one shared API key; production should use per-client credentials, rotation, and audit logging. Rotate `SECAGG_SHARED_SECRET` per deployment/session and distribute it out-of-band.

---

## Viva Technical Notes

### 1. Why Apply Differential Privacy Locally at the Client Before Transmission?
In standard Federated Learning without DP, sharing raw local model weights or unperturbed gradients still leaks sensitive information about the underlying training records. An adversary eavesdropping on the wire—or an **honest-but-curious orchestrator server**—can mount **gradient inversion / reconstruction attacks** or **membership inference attacks** (determining whether a specific high-value customer transaction was in a bank's training batch).

TrustFed instead runs **per-example DP-SGD** inside each bank node: Poisson sampling, per-example $L_2$ clipping to $C$, and calibrated Gaussian noise $\mathcal{N}(0, \sigma^2 C^2 I)$ are applied **before serialization and HTTP upload**. Raw gradients and raw records never cross institutional boundaries. Under the threat model in [Threat Model & Limitations](#threat-model--limitations), each released update is subject to an $(\varepsilon, \delta)$ bound, which limits what the server or an eavesdropper can infer about any single training example. This does **not** protect a compromised client device, plain-HTTP transport, or metadata/timing side channels.

### 2. Why Is a Neutral Orchestrator Needed When Training Runs Locally at Each Bank?
Competing financial institutions cannot expose customer records, internal network topologies, or direct peer-to-peer endpoints to each other. A neutral orchestrator solves four systems problems without seeing raw data:
1. **Decoupled Coordination & Discovery:** Banks only authenticate with one central API endpoint (`X-API-Key`), eliminating $O(N^2)$ peer trust/mesh management.
2. **Round Synchronization & Weighted `FedAvg`:** Ensures all participating nodes train from a consistent global state $w_t$ and computes sample-weighted averaging $w_{t+1} = \sum_k \frac{n_k}{N_t} w_{t+1}^{(k)}$.
3. **Fault Tolerance & Straggler Watchdog:** Handles real-world institutional dropouts cleanly—if a bank stalls past `FL_ROUND_TIMEOUT`, the server checks `min_client_fraction` quorum, marks the straggler dropped, and advances safely without stalling the consortium.
4. **Central Checkpointing & Privacy Auditing:** Persists `.pt` global checkpoints, per-round evaluation metrics, and cumulative $\varepsilon$ expenditure in SQLite/PostgreSQL for regulatory compliance and reproducibility.

### 3. Exact Privacy Budget ($\varepsilon, \delta$) Accounting Method
TrustFed does **not** hand-roll a composition formula. Each client records every DP-SGD step with the **Opacus RDP accountant** in [`trustfed/privacy/dp_engine.py`](trustfed/privacy/dp_engine.py):

- Sampling rate $q = \text{batch\_size} / n_k$ (matching the `DPDataLoader` Poisson sampler).
- Noise multiplier $\sigma$ and clipping norm $C$ from `DPConfig` (`DP_NOISE_MULTIPLIER`, `DP_MAX_GRAD_NORM`).
- Failure probability $\delta = 10^{-5}$ (`DP_DELTA`).

`PrivacyBudget.record_steps(...)` calls the accountant once per Poisson batch and converts the accumulated RDP loss to $(\varepsilon, \delta)$ via `get_epsilon(delta=...)`. Cumulative privacy spend is therefore the RDP bound over **all local DP-SGD steps across all federated rounds**, not a per-round analytic approximation. The orchestrator enforces the **worst-case (maximum) cumulative $\varepsilon$ across clients**, and `DP_MAX_EPSILON` acts as a hard cap for a session.

*(The older `compute_round_epsilon` / `record_round` helpers remain for backward compatibility and tests, but the training paths in `ClientNode` and the benchmark runner use `record_steps`.)*

---

## Configuration Reference

All defaults in [`trustfed/config.py`](trustfed/config.py) are overridable via environment variables:

| Variable | Default | Description |
|---|---|---|
| `FL_NUM_ROUNDS` | `10` | Total federated rounds |
| `FL_LOCAL_EPOCHS` | `3` | Local epochs per round |
| `FL_BATCH_SIZE` | `64` | Local mini-batch size |
| `FL_MIN_CLIENT_FRACTION` | `0.5` | Minimum quorum fraction for straggler rounds |
| `FL_ROUND_TIMEOUT` | `120` | Seconds before straggler watchdog triggers |
| `FL_NUM_CLIENTS` | `3` | Number of non-IID bank partitions |
| `DP_MAX_GRAD_NORM` | `1.0` | Gradient clipping norm $C$ |
| `DP_NOISE_MULTIPLIER` | `1.1` | Gaussian noise multiplier $\sigma$ |
| `DP_DELTA` | `1e-5` | Privacy failure probability $\delta$ |
| `DP_MAX_EPSILON` | `10.0` | Hard cumulative $\varepsilon$ budget cap |
| `DATA_DIRICHLET_ALPHA` | `0.5` | Non-IID Dirichlet skew (lower = more skewed) |
| `SECAGG_ENABLED` | `0` | Enable pairwise-masking Secure Aggregation |
| `SECAGG_SHARED_SECRET` | dev default | Client-side secret for deriving pairwise masks (must be strong in production) |
| `SECAGG_SELF_MASK` | `1` | Add zero-sum per-client self-masks |
| `SECAGG_MIN_CLIENTS` | `2` | Minimum surviving clients required for SecAgg aggregation |
| `FL_API_SECRET` | dev default | Shared API key; empty/whitespace values are rejected |

---

## License

MIT License.
