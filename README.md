# DRL-Based Network Slicing — Campus Network FYP

> Autonomous bandwidth management for a university campus network using
> Deep Reinforcement Learning (PPO), Mininet, and Ryu SDN Controller.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Requirements](#2-system-requirements)
3. [Installation](#3-installation)
4. [Project Files](#4-project-files)
5. [Running the Project](#5-running-the-project)
6. [Testing & Verification](#6-testing--verification)
7. [Training the Agent](#7-training-the-agent)
8. [Useful Commands](#8-useful-commands)
9. [Host Naming Reference](#9-host-naming-reference)
10. [Slice & SLA Reference](#10-slice--sla-reference)
11. [Troubleshooting](#11-troubleshooting)
12. [What's Left](#12-whats-left)

---

## 1. Project Overview

This project simulates a university campus network with 5 isolated network
slices (VLE, Student Portal, Admin, IoT, General Traffic). A PPO-based Deep
Reinforcement Learning agent dynamically allocates bandwidth across slices to
satisfy Service Level Agreement (SLA) targets under varying traffic conditions.

```
PPO Agent (Stable-Baselines3)
      ↕  action (bandwidth allocations)
      ↕  observation (latency, loss, utilisation, queue)
NetworkSlicingEnv (Gymnasium)
      ↕  GET /slicing/stats
      ↕  POST /slicing/meters
Ryu SDN Controller (REST API + OpenFlow)
      ↕  OFPFlowMod / OFPMeterMod (OpenFlow 1.3)
Mininet Topology (19 switches, 250 hosts, 5 slices)
```

---

## 2. System Requirements

- **OS**: Ubuntu 20.04 / 22.04 / 24.04 (Linux only — Mininet requires Linux kernel)
- **RAM**: 4 GB minimum, 8 GB recommended
- **Disk**: 10 GB free space
- **Python**: 3.10 or higher
- **Network**: Internet connection for initial installation only

---

## 3. Installation

### 3.1 System Packages

```bash
sudo apt update
sudo apt install mininet openvswitch-switch iperf python3-pip git -y
```

### 3.2 Ryu Virtual Environment

```bash
# Create project folder and virtual environment
mkdir ~/ryu-project && cd ~/ryu-project
python3 -m venv venv
source venv/bin/activate

# Install Ryu SDN framework
pip install ryu eventlet
```

> **Important:** You must run `source venv/bin/activate` in every new
> terminal before using any Python commands in this project.

### 3.3 ML & Training Dependencies

```bash
# Activate venv first
source ~/ryu-project/venv/bin/activate

# Redirect pip temp dir to avoid /tmp quota issues
export TMPDIR=~/tmp && mkdir -p ~/tmp

# Install PyTorch (CPU version — no GPU needed)
pip install torch --index-url https://download.pytorch.org/whl/cpu --break-system-packages

# Install RL and training libraries
pip install stable-baselines3 gymnasium tensorboard tqdm rich --break-system-packages
```

> **Why CPU-only PyTorch?**
> The GPU version is 900MB+. The CPU version (~180MB) is identical in
> functionality for this project — our neural network is tiny (20→64→64→5)
> and trains in minutes on CPU.

### 3.4 Copy Project Files

Copy these 4 files into `~/ryu-project/`:

```
campus_topology.py   — builds the Mininet network
ryu_controller.py    — SDN controller application
slicing_env.py       — Gymnasium RL environment
train_agent.py       — PPO training script
```

```bash
cp campus_topology.py ~/ryu-project/
cp ryu_controller.py  ~/ryu-project/
cp slicing_env.py     ~/ryu-project/
cp train_agent.py     ~/ryu-project/
```

---

## 4. Project Files

| File | Purpose |
|------|---------|
| `campus_topology.py` | Creates the 3-tier Mininet topology: 1 core switch, 3 distribution switches, 15 access switches, 250 hosts. Sets bandwidth limits via OpenFlow meters. |
| `ryu_controller.py` | Ryu SDN app. Handles packet forwarding (L2 learning switch), ARP, meter-based rate enforcement, stats collection, and exposes a REST API for the DRL agent. |
| `slicing_env.py` | Custom Gymnasium environment. Reads network state from Ryu REST API, converts it to a 20-dim observation vector, applies actions (bandwidth allocations) via meter updates, and computes the composite reward signal. |
| `train_agent.py` | PPO training script using Stable-Baselines3. Runs 100,000 training steps, saves checkpoints every 10,000 steps, logs to Tensorboard. |

---

## 5. Running the Project

> **Always run in this order: Ryu first, then Mininet.**

### Terminal 1 — Start Ryu Controller

```bash
cd ~/ryu-project
source venv/bin/activate
python3 -m ryu.cmd.manager ryu_controller.py --observe-links
```

You should see:
```
Campus slicing controller started – REST on :8080
Switch ready: dpid=0000000000000001
Switch ready: dpid=0000000000000002
... (19 switches total)
```

### Terminal 2 — Start Mininet Topology

```bash
# Always clean up first
sudo mn -c

# Start topology
sudo python3 ~/ryu-project/campus_topology.py
```

You should see all 6 build stages complete and drop into the Mininet CLI:
```
mininet>
```

### Terminal 3 — Verify Everything Works

```bash
# Check REST API is live
curl http://localhost:8080/slicing/stats | python3 -m json.tool

# Check meters are installed
sudo ovs-ofctl -O OpenFlow13 dump-meters cs1
```

---

## 6. Testing & Verification

Run these from inside the **Mininet CLI** (`mininet>` prompt):

```bash
# Test 1: Same-slice ping (VLE host zone1 → VLE host zone2)
s1z1n1 ping -c3 s1z2n1
# Expected: ~30-40ms RTT, 0% packet loss

# Test 2: Cross-slice ping (VLE → Portal)
s1z1n1 ping -c3 s2z1n1
# Expected: ~30ms RTT, 0% packet loss

# Test 3: Throughput test
iperf s1z1n1 s1z2n1
# Expected: ~9.5 Mbits/sec (limited by 10Mbps access link)

# Test 4: Check flow rules on core switch
sh ovs-ofctl -O OpenFlow13 dump-flows cs1

# Test 5: Check all nodes are present
nodes
# Expected: 19 switches + 250 hosts listed
```

### Quick Sanity Check (Terminal 3)

```bash
# All 5 slices should return stats with meter_rate_kbps values
curl http://localhost:8080/slicing/stats | python3 -m json.tool

# Manually push a meter update (test the API)
curl -X POST http://localhost:8080/slicing/meters \
  -H "Content-Type: application/json" \
  -d '{"1": 25000, "2": 12000, "3": 13000, "4": 5000, "5": 5000}'
```

---

## 7. Training the Agent

### Step 1 — Test without live network (fast check)

```bash
cd ~/ryu-project && source venv/bin/activate

# Test the environment standalone
python3 slicing_env.py

# Test the training loop (no network needed, finishes in ~1 min)
python3 train_agent.py --dry-run
```

### Step 2 — Real training (Mininet + Ryu must be running)

```bash
cd ~/ryu-project && source venv/bin/activate
python3 train_agent.py
```

Training runs for **100,000 steps** (~2–3 hours). Checkpoints save automatically.

### Step 3 — Watch training live (optional, Terminal 4)

```bash
source ~/ryu-project/venv/bin/activate
tensorboard --logdir ~/ryu-project/logs
# Open browser: http://localhost:6006
```

### Step 4 — Resume from checkpoint (if interrupted)

```bash
python3 train_agent.py --resume models/ppo_slicing_50000_steps
```

### Step 5 — Evaluate trained model

```bash
python3 train_agent.py --evaluate models/best/best_model
```

---

## 8. Useful Commands

### Mininet CLI Commands

| Command | What it does |
|---------|-------------|
| `nodes` | List all switches and hosts |
| `net` | Show all links |
| `dump` | Show IP addresses of all hosts |
| `pingall` | Ping every host pair (slow with 250 hosts) |
| `s1z1n1 ping -c3 s1z2n1` | Ping between two specific hosts |
| `iperf s1z1n1 s1z2n1` | Throughput test between two hosts |
| `sh <command>` | Run a shell command on the host machine |
| `exit` | Stop Mininet and clean up |

### OVS / OpenFlow Commands (run with `sh` prefix in Mininet, or directly in Terminal)

```bash
# Show all flow rules on core switch
sudo ovs-ofctl -O OpenFlow13 dump-flows cs1

# Show bandwidth meters on core switch
sudo ovs-ofctl -O OpenFlow13 dump-meters cs1

# Show all OVS bridges (switches)
sudo ovs-vsctl list-br

# Show ports on a switch
sudo ovs-ofctl -O OpenFlow13 show cs1

# Clean up everything (run before restarting)
sudo mn -c
```

### Ryu REST API

```bash
# Get stats for all 5 slices
curl http://localhost:8080/slicing/stats

# Get stats for one slice (1=VLE, 2=Portal, 3=Admin, 4=IoT, 5=General)
curl http://localhost:8080/slicing/stats/1

# Update meter rates (kbps) — values should sum to ~60000
curl -X POST http://localhost:8080/slicing/meters \
  -H "Content-Type: application/json" \
  -d '{"1": 20000, "2": 15000, "3": 15000, "4": 5000, "5": 5000}'
```

### Python / Training Commands

```bash
# Activate virtual environment (run in every new terminal)
source ~/ryu-project/venv/bin/activate

# Test imports
python3 -c "import torch; import stable_baselines3; import gymnasium; print('OK')"

# Check PyTorch version
python3 -c "import torch; print(torch.__version__)"

# Test environment
python3 slicing_env.py

# Dry run (no network)
python3 train_agent.py --dry-run

# Full training
python3 train_agent.py

# Resume training
python3 train_agent.py --resume models/ppo_slicing_50000_steps

# Evaluate model
python3 train_agent.py --evaluate models/best/best_model

# Launch Tensorboard
tensorboard --logdir ~/ryu-project/logs
```

---

## 9. Host Naming Reference

Host names follow the pattern: `s<slice>z<zone>n<number>`

| Part | Values | Meaning |
|------|--------|---------|
| `s1` | slice 1 | VLE — IPs: 10.10.x.x |
| `s2` | slice 2 | Student Portal — IPs: 10.20.x.x |
| `s3` | slice 3 | Admin Systems — IPs: 10.30.x.x |
| `s4` | slice 4 | IoT — IPs: 10.40.x.x |
| `s5` | slice 5 | General Traffic — IPs: 10.50.x.x |
| `z1` | zone 1 | Academic zone |
| `z2` | zone 2 | Admin zone |
| `z3` | zone 3 | Residential zone |
| `n1..n18` | host number | Individual host in that zone |

**Examples:**
- `s1z1n1` = VLE slice, Academic zone, host 1, IP = 10.10.1.1
- `s2z3n5` = Portal slice, Residential zone, host 5, IP = 10.20.3.5
- `s5z2n16` = General slice, Admin zone, host 16, IP = 10.50.2.16

**Zone 1 has 18 hosts per slice, Zones 2 & 3 have 16 hosts per slice.**

---

## 10. Slice & SLA Reference

| Slice | VLAN | Priority | Max Latency | Max Loss | Min Throughput |
|-------|------|----------|-------------|----------|----------------|
| VLE | 10 | 5 (highest) | 50ms | 1% | 2 Mbps |
| Student Portal | 20 | 4 | 100ms | 2% | 512 Kbps |
| Admin Systems | 30 | 4 | 100ms | 1% | 1 Mbps |
| IoT | 40 | 2 | 200ms | 5% | 64 Kbps |
| General Traffic | 50 | 1 (lowest) | 500ms | 10% | best-effort |

**Initial meter rates (before DRL takes over):**

| Slice | Initial Rate |
|-------|-------------|
| VLE | 20 Mbps |
| Student Portal | 15 Mbps |
| Admin Systems | 15 Mbps |
| IoT | 5 Mbps |
| General Traffic | 5 Mbps |

**Total link capacity: 60 Mbps** (DRL allocations must sum to this)

---

## 11. Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `ryu-manager: command not found` | venv not activated | `source ~/ryu-project/venv/bin/activate` |
| `Error creating interface pair: name not valid ifname` | Host name >15 chars | Already fixed — use latest `campus_topology.py` |
| `OFPMMFC_METER_EXISTS` | Topology tried to add meters Ryu already created | Harmless — ignored automatically |
| `Destination Host Unreachable` | Ryu not running or no flow rules | Start Ryu before Mininet |
| `Network is unreachable` | Wrong subnet mask on hosts | Already fixed — hosts now use /8 |
| `Disk quota exceeded` | pip using /tmp which has small quota | `export TMPDIR=~/tmp && mkdir -p ~/tmp` |
| `sch_htb: quantum is big` | Linux traffic shaper warning | Harmless — does not affect functionality |
| Same dpid appearing multiple times in Ryu | DPID collision between switches | Already fixed — explicit dpid= on all switches |
| `ImportError: tensorboard not installed` | Missing package | `pip install tensorboard --break-system-packages` |
| `ImportError: tqdm and rich required` | Missing packages | `pip install tqdm rich --break-system-packages` |
| Ping works first time, then fails | ARP flow rules expired | Increase idle_timeout in ryu_controller.py |
| Training crashes mid-way | Any reason | `python3 train_agent.py --resume models/ppo_slicing_XXXXX_steps` |

---

## 12. What's Left

| Task | Status |
|------|--------|
| Campus topology (Mininet) | ✅ Done |
| SDN Controller (Ryu) | ✅ Done |
| Gym environment + reward function | ✅ Done |
| PPO training (100k steps) | ⏳ In progress |
| Baseline comparison scripts | 🔲 Next |
| Results plotting scripts | 🔲 Next |
| Report — Implementation chapter | 🔲 TODO |
| Report — Results & Evaluation chapter | 🔲 TODO |

### Next steps after training finishes:

1. Run `baselines.py` — measures static and rule-based allocation performance
2. Run `plot_results.py` — generates all graphs for the report
3. Write report chapters using the graphs and numbers produced

---

## Quick Start (TL;DR)

```bash
# Terminal 1 — Ryu
cd ~/ryu-project && source venv/bin/activate
python3 -m ryu.cmd.manager ryu_controller.py --observe-links

# Terminal 2 — Mininet
sudo mn -c && sudo python3 ~/ryu-project/campus_topology.py

# Terminal 3 — Train
cd ~/ryu-project && source venv/bin/activate
python3 train_agent.py

# Terminal 4 — Monitor (optional)
source ~/ryu-project/venv/bin/activate
tensorboard --logdir ~/ryu-project/logs
# Open http://localhost:6006
```

---

*FYP Group Project — University Campus Network Slicing with DRL*
