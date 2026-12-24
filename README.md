# RAN Multi-Agent Control Room (Zindi ITU AI Agents for RAN Challenge)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Zero Paid APIs](https://img.shields.io/badge/External%20APIs-None%20(%240)-brightgreen.svg)](#)

An autonomous, closed-loop, multi-agent 5G/LTE Radio Access Network (RAN) fault diagnosis, optimization, and safety guardrail framework built for the [Zindi ITU AI Agents for RAN Challenge](https://zindi.world/competitions/ai-agents-for-ran-challenge) (EUR 30,000 prize pool, deadline 5 Feb 2027).

The entire stack runs locally with **Python 3 standard library only**, zero external paid APIs, deterministic reproducibility, explicit simulation-budget tracking (matching the official GiuliaAPI efficiency tie-breakers), and a standalone interactive HTML5 judge dashboard.

## Architecture

```text
                    +-------------------------------------------+
                    |     24-Cell Urban / Suburban 5G RAN       |
                    |   Simulator (8 gNodeB Sites x 3 Sectors)  |
                    |   + SimulationBudget Tracker (GiuliaAPI)  |
                    +---------------------+---------------------+
                                          |
                          Cell KPIs + 3GPP Alarms (t)
                                          v
                    +-------------------------------------------+
                    |      1. TelemetryMonitorAgent             |
                    |  Z-score + Seasonal Baseline (Day/Night)  |
                    |  + 3GPP Alarm Correlation                 |
                    +---------------------+---------------------+
                                          |
                                     Anomalies
                                          v
                    +-------------------------------------------+
                    |         2. RootCauseAgent                 |
                    |  Rule & Neighbor-Graph 3GPP Localization  |
                    |  + Confidence Score + Cited Evidence      |
                    +---------------------+---------------------+
                                          |
                                 RootCauseDiagnosis
                                          v
                    +-------------------------------------------+
                    |      3. OptimizationPlannerAgent          |
                    |  Tilt, TX Power, CIO, HO Hysteresis/TTT,  |
                    |  PCI Reassignment, Carrier Sleep Mode     |
                    +---------------------+---------------------+
                                          |
                                  OptimizationPlan
                                          v
                    +-------------------------------------------+
                    |       4. SafetyGuardrailAgent             |
                    |  eCall Drop <= 0.15%, Max 4 deg/step,     |
                    |  Dry-Run SLA Check, Rollback Plan, HITL   |
                    +---------------------+---------------------+
                                          |
                        Approved Actions / Auto-Rollback
                                          v
                    +-------------------------------------------+
                    |            5. Orchestrator                |
                    |  Closed-Loop Execution + Post-Apply Audit |
                    +-------------------------------------------+
```

## Six Realistic 3GPP Fault Scenarios

1. **`sleeping_cell`**: Urban cell `CELL-04` enters silent radio lockup (near-zero UEs, -18 dB RSRP drop, neighbor PRB spillover, `3GPP-RAN-001`).
2. **`stadium_prb_surge`**: Urban cluster `CELL-01..03` hits >94% PRB congestion during a stadium event; Mobility Load Balancing offloads traffic to spare neighbors `CELL-07..09`.
3. **`pci_collision`**: Suburban neighbors `CELL-14` and `CELL-17` share `PCI=128`, causing SINR collapse and handover failure spikes (`3GPP-SON-014`).
4. **`backhaul_jitter`**: Suburban transport ring `CELL-19` and `CELL-20` experiences 44 ms F1-U/Xn jitter (`3GPP-TN-008`); agents offload user traffic via RF parameters and flag a NOC human-in-the-loop transport escalation.
5. **`antenna_mistilt`**: Urban sector `CELL-06` drifts to 15 deg electrical down-tilt (`3GPP-RET-003`); bounded by the `<= 4 deg/step` safety guardrail, recovery completes safely across 2 closed-loop steps.
6. **`night_energy_saving`**: At 03:00 local, suburban secondary sectors sit below 9% PRB; batched deep carrier sleep with anchor coverage compensation saves 26.75% RAN power with zero SLA breach.

## Verified Benchmark Results

Reproduced directly from `python3 benchmark.py` (`results/benchmark_report.json`):

| Metric | Baseline (No Agent) | Multi-Agent Closed-Loop |
| --- | --- | --- |
| Scenarios SLA Healthy | 0/6 | **6/6** |
| Fault Detection F1 (cell-level) | 0.0000 | **1.0000** |
| Root-Cause Accuracy | 0.0% | **100.0%** |
| Mean SLA Recovery Time | Never | **20.0 s (1.33 steps)** |
| Mean Network Throughput Gain (24-cell avg, 5 fault scenarios) | 0.00% | **+3.74%** |
| Mean Affected-Cell Throughput Gain (5 fault scenarios) | 0.00% | **+1815.86%** |
| Night-Time Energy Saved | 0.00% (0.00 kWh/day) | **26.75% (45.91 kWh/day)** |
| Safety Violations (Emergency Call Drop / Bounds) | N/A | **0** |
| Simulation Budget Used | 0 | **22/72 (30.6%)** |

### Per-Scenario Breakdown

| Scenario | Root Cause | F1 | SLA Recovered | Steps | 24-Cell TP Gain | Energy Saved | Max eCall Drop | Sims Used |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sleeping_cell` | `sleeping_cell` (OK) | 1.00 | Yes | 1 | +4.54% | +0.12% | 0.030% | 3/12 |
| `stadium_prb_surge` | `prb_congestion` (OK) | 1.00 | Yes | 1 | +4.81% | -1.38% | 0.030% | 3/12 |
| `pci_collision` | `pci_conflict` (OK) | 1.00 | Yes | 1 | +5.16% | +0.00% | 0.030% | 3/12 |
| `backhaul_jitter` | `backhaul_jitter` (OK) | 1.00 | Yes | 1 | +1.57% | -0.98% | 0.030% | 3/12 |
| `antenna_mistilt` | `coverage_hole_mistilt` (OK) | 1.00 | Yes | 2 | +2.60% | +0.01% | 0.030% | 5/12 |
| `night_energy_saving` | `energy_waste_night` (OK) | 1.00 | Yes | 2 | +2.62% | +26.75% | 0.030% | 5/12 |

## Quick Start

```bash
# 1. Run full unit & integration test suite (14 tests)
python3 -m unittest discover -s tests -v

# 2. Run benchmark and regenerate results/benchmark_report.json & .md
python3 benchmark.py

# 3. Open the standalone interactive Control Room dashboard
#    (works directly via file:// or any static server)
python3 -m http.server 8080 --directory docs
```

## GiuliaAPI & Qwen3.6-35B-A3B Integration Path

For official Zindi Stage 1-3 submissions using `GiuliaAPI` and `Qwen3.6-35B-A3B`, `RANSimulator` exposes the exact `simulate()`, `apply_actions()`, `snapshot()`, `restore()`, and `SimulationBudget` interface needed to swap in a thin `GiuliaAPI` adapter while keeping the deterministic `SafetyGuardrailAgent` and simulation-budget discipline intact.

## License

MIT License. See [LICENSE](LICENSE).
