"""
PPO Training Script
===================
Trains the PPO agent on the NetworkSlicingEnv.

Usage:
    # With live Mininet network running:
    python3 train_agent.py

    # Dry run (no network — tests the training loop only):
    python3 train_agent.py --dry-run

    # Resume from checkpoint:
    python3 train_agent.py --resume models/ppo_slicing_50000_steps

Requirements:
    pip install stable-baselines3 gymnasium torch --break-system-packages
"""

import argparse
import os
import time
import numpy as np
import logging

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from slicing_env import NetworkSlicingEnv

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(name)s  %(levelname)s  %(message)s'
)
LOG = logging.getLogger('train')

# ── Hyperparameters (from your design doc — tune empirically) ─────────────────

PPO_CONFIG = {
    'learning_rate':  3e-4,
    'n_steps':        512,      # steps per rollout buffer
    'batch_size':     64,
    'n_epochs':       10,
    'gamma':          0.99,     # discount factor
    'gae_lambda':     0.95,     # GAE lambda
    'clip_range':     0.2,      # PPO clip ε
    'ent_coef':       0.01,     # entropy bonus (encourages exploration)
    'vf_coef':        0.5,
    'max_grad_norm':  0.5,
    'policy_kwargs':  {
        'net_arch': [64, 64],   # 2-layer MLP, 64 units each
    },
}

TOTAL_TIMESTEPS  = 100_000    # increase to 500k+ for real training
CHECKPOINT_FREQ  = 10_000
EVAL_FREQ        = 5_000
EVAL_EPISODES    = 3
MODEL_DIR        = 'models'
LOG_DIR          = 'logs'


# ── Custom callback: print reward every N steps ───────────────────────────────

class RewardLogCallback(BaseCallback):
    def __init__(self, log_freq=1000, verbose=0):
        super().__init__(verbose)
        self.log_freq   = log_freq
        self._ep_rewards = []

    def _on_step(self) -> bool:
        # Collect episode rewards from Monitor wrapper
        infos = self.locals.get('infos', [])
        for info in infos:
            if 'episode' in info:
                ep_r = info['episode']['r']
                self._ep_rewards.append(ep_r)
                if self.num_timesteps % self.log_freq < self.n_calls:
                    mean_r = np.mean(self._ep_rewards[-20:])
                    LOG.info('Step %7d  ep_reward=%.3f  mean20=%.3f',
                             self.num_timesteps, ep_r, mean_r)
        return True


# ── Training entry point ──────────────────────────────────────────────────────

def train(dry_run=False, resume_path=None):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR,   exist_ok=True)

    live = not dry_run
    LOG.info('Starting training  live_network=%s  timesteps=%d',
             live, TOTAL_TIMESTEPS)

    # ── Create environments ──────────────────────────────────────────────
    def make_env():
        env = NetworkSlicingEnv(
            render_mode=None,
            use_live_network=live,
        )
        return Monitor(env, LOG_DIR)

    train_env = DummyVecEnv([make_env])

    # Separate eval env (same settings)
    eval_env = DummyVecEnv([make_env])

    # ── Callbacks ────────────────────────────────────────────────────────
    checkpoint_cb = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=MODEL_DIR,
        name_prefix='ppo_slicing',
        verbose=1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=f'{MODEL_DIR}/best',
        log_path=LOG_DIR,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True,
        verbose=1,
    )

    reward_cb = RewardLogCallback(log_freq=1000)

    callbacks = [checkpoint_cb, eval_cb, reward_cb]

    # ── Create or load model ─────────────────────────────────────────────
    if resume_path and os.path.exists(resume_path + '.zip'):
        LOG.info('Resuming from %s', resume_path)
        model = PPO.load(resume_path, env=train_env, **PPO_CONFIG)
    else:
        model = PPO(
            'MlpPolicy',
            train_env,
            verbose=0,
            tensorboard_log=LOG_DIR,
            **PPO_CONFIG,
        )

    LOG.info('Model policy network: %s', model.policy)
    LOG.info('Observation space: %s', train_env.observation_space)
    LOG.info('Action space: %s', train_env.action_space)

    # ── Train ────────────────────────────────────────────────────────────
    start = time.time()
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
    )
    elapsed = time.time() - start
    LOG.info('Training complete in %.1fs', elapsed)

    # ── Save final model ─────────────────────────────────────────────────
    final_path = f'{MODEL_DIR}/ppo_slicing_final'
    model.save(final_path)
    LOG.info('Final model saved → %s.zip', final_path)

    train_env.close()
    eval_env.close()
    return model


# ── Evaluation / demo run ─────────────────────────────────────────────────────

def evaluate(model_path, n_episodes=5, live=True):
    LOG.info('Evaluating model: %s', model_path)
    env = NetworkSlicingEnv(render_mode='human', use_live_network=live)
    model = PPO.load(model_path)

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0
        done = False

        LOG.info('Episode %d — scenario: %s', ep+1, info['scenario'])
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        LOG.info('Episode %d done  total_reward=%.3f', ep+1, ep_reward)

    env.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run',  action='store_true',
                        help='Train without live network (fast loop test)')
    parser.add_argument('--resume',   type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--evaluate', type=str, default=None,
                        help='Path to saved model for evaluation only')
    parser.add_argument('--live',     action='store_true', default=True)
    args = parser.parse_args()

    if args.evaluate:
        evaluate(args.evaluate, live=not args.dry_run)
    else:
        train(dry_run=args.dry_run, resume_path=args.resume)
