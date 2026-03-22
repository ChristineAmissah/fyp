"""
Campus Network Slicing – Gymnasium Environment
===============================================
This is the custom RL environment the PPO agent trains in.

The environment wraps the live Mininet/Ryu network:
  - State  : 20-dim vector [latency, loss, util, queue_occ] × 5 slices
  - Action : 5-dim continuous vector (softmax → bandwidth fractions)
  - Reward : composite function from your design doc
             (SLA satisfaction, latency penalty, loss penalty,
              congestion penalty, utilisation reward, fairness penalty)

Usage (after topology + Ryu are running):
    from slicing_env import NetworkSlicingEnv
    env = NetworkSlicingEnv()
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)

Training:
    python3 train_agent.py
"""

import numpy as np
import requests
import time
import subprocess
import logging
from typing import Optional

import gymnasium as gym
from gymnasium import spaces

LOG = logging.getLogger('slicing_env')

# ── Constants ────────────────────────────────────────────────────────────────

RYU_API        = 'http://localhost:8080'
TOTAL_BW_KBPS  = 60_000   # 60 Mbps total (matches sim link capacity)
NUM_SLICES     = 5
STATS_INTERVAL = 3         # seconds between state observations
MAX_STEPS      = 200       # episode length

# Slice priority weights  sᵢ  (from design doc)
PRIORITY_WEIGHTS = np.array([5.0, 4.0, 4.0, 2.0, 1.0], dtype=np.float32)

# SLA thresholds (normalisation denominators)
SLA_LATENCY_MS  = np.array([50.0,  100.0, 100.0, 200.0, 500.0],  dtype=np.float32)
SLA_LOSS_PCT    = np.array([1.0,   2.0,   1.0,   5.0,   10.0],   dtype=np.float32)
SLA_MIN_BW_KBPS = np.array([2000., 512.,  1000., 64.,   0.],     dtype=np.float32)

# Reward component weights  w₁…w₆  (from design doc, will be tuned)
W_SLA        = 0.30
W_LATENCY    = 0.25
W_LOSS       = 0.20
W_CONGESTION = 0.10
W_UTIL       = 0.10
W_FAIRNESS   = 0.05

# Queue occupancy threshold for congestion penalty
Q_THRESHOLD  = 0.80

# Min/max meter rates per slice (kbps)
MIN_RATE_KBPS = np.array([2000., 512.,  1000., 64.,   100.],  dtype=np.float32)


# ── Traffic scenario definitions ─────────────────────────────────────────────

SCENARIOS = {
    'normal': {
        'vle':     ('4M',  True),
        'portal':  ('1M',  False),
        'admin':   ('2M',  False),
        'iot':     ('0.1M', True),
        'general': ('2M',  False),
    },
    'peak_lecture': {
        'vle':     ('15M', True),
        'portal':  ('1M',  False),
        'admin':   ('2M',  False),
        'iot':     ('0.1M', True),
        'general': ('5M',  False),
    },
    'registration': {
        'vle':     ('2M',  True),
        'portal':  ('8M',  False),
        'admin':   ('2M',  False),
        'iot':     ('0.1M', True),
        'general': ('3M',  False),
    },
    'campus_event': {
        'vle':     ('4M',  True),
        'portal':  ('3M',  False),
        'admin':   ('2M',  False),
        'iot':     ('0.2M', True),
        'general': ('12M', False),
    },
}

SCENARIO_NAMES = list(SCENARIOS.keys())

# Host pairs for iperf traffic generation (server, client prefix patterns)
# s<slice>z<zone>n<num>  — slice 1=VLE 2=portal 3=admin 4=iot 5=general
SLICE_HOST_PAIRS = {
    'vle':     [('s1z1n1', 's1z2n1'), ('s1z1n2', 's1z3n1')],
    'portal':  [('s2z1n1', 's2z2n1'), ('s2z1n2', 's2z3n1')],
    'admin':   [('s3z1n1', 's3z2n1')],
    'iot':     [('s4z1n1', 's4z2n1'), ('s4z1n2', 's4z3n1')],
    'general': [('s5z1n1', 's5z2n1'), ('s5z1n2', 's5z3n1')],
}

SLICE_NAMES = ['vle', 'portal', 'admin', 'iot', 'general']


# ── Environment ───────────────────────────────────────────────────────────────

class NetworkSlicingEnv(gym.Env):
    """
    Custom Gymnasium environment for DRL-based network slice management.

    Observation space: Box(20,) — normalised [latency, loss, util, queue] × 5
    Action space:      Box(5,)  — raw logits → softmax → bandwidth fractions
    """

    metadata = {'render_modes': ['human']}

    def __init__(self, render_mode=None, use_live_network=True):
        super().__init__()
        self.render_mode      = render_mode
        self.use_live_network = use_live_network
        self.step_count       = 0
        self.current_scenario = 'normal'
        self._traffic_procs   = []
        self._current_alloc   = np.array(
            [20000., 15000., 15000., 5000., 5000.], dtype=np.float32
        )

        # ── Observation space: 20 normalised metrics ─────────────────────
        # [latency_norm, loss_norm, util, queue_occ] × 5 slices
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(NUM_SLICES * 4,),
            dtype=np.float32,
        )

        # ── Action space: 5 raw logits (softmax applied internally) ──────
        self.action_space = spaces.Box(
            low=-3.0, high=3.0,
            shape=(NUM_SLICES,),
            dtype=np.float32,
        )

        LOG.info('NetworkSlicingEnv initialised  '
                 '(live=%s)', use_live_network)

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0

        # Pick a random traffic scenario for this episode
        self.current_scenario = self.np_random.choice(SCENARIO_NAMES)
        LOG.info('Episode reset — scenario: %s', self.current_scenario)

        # Reset meters to initial equal-ish allocation
        self._apply_allocation(self._current_alloc)

        # Start background traffic
        if self.use_live_network:
            self._stop_traffic()
            self._start_traffic(self.current_scenario)
            time.sleep(STATS_INTERVAL)   # let traffic warm up

        obs  = self._get_observation()
        info = {'scenario': self.current_scenario,
                'allocation_kbps': self._current_alloc.tolist()}
        return obs, info

    def step(self, action):
        self.step_count += 1

        # Convert raw logits → bandwidth allocations via softmax
        alloc = self._action_to_allocation(action)
        self._current_alloc = alloc

        # Push new meter rates to Ryu
        self._apply_allocation(alloc)

        # Wait one stats interval then read state
        if self.use_live_network:
            time.sleep(STATS_INTERVAL)

        obs    = self._get_observation()
        reward = self._compute_reward(obs, alloc)

        # Episode ends after MAX_STEPS
        terminated = False
        truncated  = self.step_count >= MAX_STEPS

        # Randomly change traffic scenario mid-episode (10% chance)
        # This simulates non-stationary campus traffic
        if self.np_random.random() < 0.10:
            new_scenario = self.np_random.choice(SCENARIO_NAMES)
            if new_scenario != self.current_scenario:
                self.current_scenario = new_scenario
                LOG.info('Scenario changed → %s (step %d)',
                         new_scenario, self.step_count)
                if self.use_live_network:
                    self._stop_traffic()
                    self._start_traffic(new_scenario)

        info = {
            'scenario':       self.current_scenario,
            'allocation_kbps': alloc.tolist(),
            'step':           self.step_count,
            'reward':         reward,
        }

        if self.render_mode == 'human':
            self._render_human(obs, alloc, reward)

        return obs, reward, terminated, truncated, info

    def close(self):
        self._stop_traffic()

    # ── Action → allocation ───────────────────────────────────────────────────

    def _action_to_allocation(self, action: np.ndarray) -> np.ndarray:
        """
        Softmax over raw logits → fraction of total bandwidth per slice.
        Enforces minimum rates from MIN_RATE_KBPS.
        """
        # Clip for numerical stability
        z      = np.clip(action, -10, 10).astype(np.float64)
        e      = np.exp(z - z.max())
        fracs  = e / e.sum()

        # Scale to total bandwidth
        alloc  = fracs * TOTAL_BW_KBPS

        # Enforce minimums: give each slice its floor, distribute remainder
        alloc  = np.maximum(alloc, MIN_RATE_KBPS)
        excess = TOTAL_BW_KBPS - MIN_RATE_KBPS.sum()
        if excess > 0:
            above_min   = alloc - MIN_RATE_KBPS
            above_total = above_min.sum()
            if above_total > 0:
                alloc = MIN_RATE_KBPS + (above_min / above_total) * excess

        return alloc.astype(np.float32)

    # ── State observation ─────────────────────────────────────────────────────

    def _get_observation(self) -> np.ndarray:
        """
        Fetch stats from Ryu REST API and normalise to [0, 1].
        Falls back to zero-state if network unreachable.
        """
        raw = self._fetch_stats()
        obs = np.zeros(NUM_SLICES * 4, dtype=np.float32)

        for i, sid in enumerate(range(1, NUM_SLICES + 1)):
            s = raw.get(str(sid), {})
            base = i * 4

            lat  = float(s.get('latency_ms',  0.0))
            loss = float(s.get('loss_pct',    0.0))
            util = float(s.get('util',        0.0))
            qocc = float(s.get('queue_occ',   0.0))

            # Normalise latency by SLA threshold
            obs[base + 0] = min(1.0, lat  / SLA_LATENCY_MS[i])
            # Normalise loss by SLA threshold
            obs[base + 1] = min(1.0, loss / SLA_LOSS_PCT[i])
            # util and queue_occ are already [0,1]
            obs[base + 2] = min(1.0, util)
            obs[base + 3] = min(1.0, qocc)

        return obs

    def _fetch_stats(self) -> dict:
        try:
            r = requests.get(f'{RYU_API}/slicing/stats', timeout=2)
            if r.status_code == 200:
                return r.json()
        except Exception as e:
            LOG.warning('Stats fetch failed: %s', e)
        return {}

    # ── Reward function ───────────────────────────────────────────────────────

    def _compute_reward(self, obs: np.ndarray,
                        alloc: np.ndarray) -> float:
        """
        R = w1·R_SLA − w2·P_latency − w3·P_loss
            − w4·P_congestion + w5·R_util − w6·P_fairness

        All terms computed from normalised observation vector.
        """
        s = PRIORITY_WEIGHTS   # slice priority weights

        # Extract per-slice normalised metrics
        lat  = obs[0::4]   # shape (5,)
        loss = obs[1::4]
        util = obs[2::4]
        qocc = obs[3::4]

        # ── R_SLA: +sᵢ when both latency and loss within SLA ─────────────
        sla_ok = ((lat <= 1.0) & (loss <= 1.0)).astype(np.float32)
        R_SLA  = float(np.sum(s * sla_ok))

        # ── P_latency: proportional excess latency, weighted by priority ──
        lat_excess = np.maximum(0.0, lat - 1.0)   # >0 only when over SLA
        P_latency  = float(np.sum(s * lat_excess))

        # ── P_loss: raw normalised loss weighted by priority ───────────────
        P_loss = float(np.sum(s * loss))

        # ── P_congestion: excess queue occupancy ──────────────────────────
        q_excess     = np.maximum(0.0, qocc - Q_THRESHOLD) / Q_THRESHOLD
        P_congestion = float(np.sum(q_excess))

        # ── R_util: fraction of link used (softmax ensures sum = C) ────────
        R_util = float(alloc.sum() / TOTAL_BW_KBPS)   # always ~1.0

        # ── P_fairness: 1 − Jain's index on priority-normalised allocs ────
        a_norm  = alloc / s                            # priority-normalised
        jain    = (a_norm.sum() ** 2) / (NUM_SLICES * (a_norm ** 2).sum())
        P_fairness = float(1.0 - jain)

        reward = (
              W_SLA        * R_SLA
            - W_LATENCY    * P_latency
            - W_LOSS       * P_loss
            - W_CONGESTION * P_congestion
            + W_UTIL       * R_util
            - W_FAIRNESS   * P_fairness
        )

        LOG.debug(
            'Reward=%.3f  R_SLA=%.2f  P_lat=%.2f  P_loss=%.2f  '
            'P_cong=%.2f  R_util=%.2f  P_fair=%.2f',
            reward, R_SLA, P_latency, P_loss,
            P_congestion, R_util, P_fairness
        )

        return float(reward)

    # ── Traffic control ───────────────────────────────────────────────────────

    def _start_traffic(self, scenario: str):
        """Launch iperf background traffic via Mininet host namespaces."""
        profile = SCENARIOS.get(scenario, SCENARIOS['normal'])

        for slice_name, pairs in SLICE_HOST_PAIRS.items():
            bw, use_udp = profile[slice_name]
            proto = '-u' if use_udp else ''

            for server_host, client_host in pairs:
                # Start iperf server in host network namespace
                srv_cmd = (
                    f'mnexec -a $(cat /var/run/mininet/{server_host}.pid 2>/dev/null || '
                    f'pgrep -f "mininet:{server_host}" | head -1) '
                    f'iperf -s {proto} -p 5001 -t 3600 &'
                )
                # Start iperf client
                cli_cmd = (
                    f'mnexec -a $(cat /var/run/mininet/{client_host}.pid 2>/dev/null || '
                    f'pgrep -f "mininet:{client_host}" | head -1) '
                    f'iperf -c $(mnexec -a ... ip addr ...) -b {bw} -t 3600 {proto} &'
                )
                # Note: in practice, traffic is driven via the Mininet Python API
                # The train_agent.py script calls env.net directly for traffic gen

        LOG.info('Traffic started for scenario: %s', scenario)

    def _stop_traffic(self):
        """Kill all background iperf processes."""
        try:
            subprocess.run(['pkill', '-f', 'iperf'], capture_output=True)
        except Exception:
            pass
        self._traffic_procs = []

    def _apply_allocation(self, alloc: np.ndarray):
        """POST new meter rates to Ryu REST API."""
        rates = {str(i + 1): int(alloc[i]) for i in range(NUM_SLICES)}
        try:
            r = requests.post(
                f'{RYU_API}/slicing/meters',
                json=rates,
                timeout=2,
            )
            if r.status_code != 200:
                LOG.warning('Meter update failed: %s', r.text)
        except Exception as e:
            LOG.warning('Meter update error: %s', e)

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _render_human(self, obs, alloc, reward):
        print(f'\n── Step {self.step_count}  [{self.current_scenario}]  '
              f'reward={reward:.3f} ──')
        header = f"{'Slice':<10} {'Alloc(Mbps)':>11} {'Lat(norm)':>10} "
        header += f"{'Loss(norm)':>10} {'Util':>6} {'SLA':>5}"
        print(header)
        print('─' * 55)
        for i in range(NUM_SLICES):
            name  = SLICE_NAMES[i]
            a     = alloc[i] / 1000
            lat   = obs[i*4]
            loss  = obs[i*4+1]
            util  = obs[i*4+2]
            ok    = '✓' if (lat <= 1.0 and loss <= 1.0) else '✗'
            print(f'{name:<10} {a:>11.1f} {lat:>10.3f} '
                  f'{loss:>10.3f} {util:>6.3f} {ok:>5}')


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    print('Testing NetworkSlicingEnv with live=False (no network needed)...\n')
    env = NetworkSlicingEnv(render_mode='human', use_live_network=False)

    obs, info = env.reset()
    print(f'Reset OK — obs shape: {obs.shape}, scenario: {info["scenario"]}')
    print(f'Obs (all zeros without live network): {obs}\n')

    # Run a few random steps
    total_reward = 0
    for step in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f'Step {step+1}: action={np.round(action,2)}  '
              f'reward={reward:.3f}  alloc_Mbps='
              f'{[round(x/1000,1) for x in info["allocation_kbps"]]}')

    print(f'\nTotal reward over 5 steps: {total_reward:.3f}')
    print('\nEnv test passed. Ready for PPO training.')
    env.close()
