# train_ppo.py
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from train import PreflopPokerEnv

def make_env():
    env = PreflopPokerEnv()
    # 把環境內所有 print() 都取消
    return env

# 4 個平行 env
env = DummyVecEnv([make_env for _ in range(4)])

model = PPO(
    "MlpPolicy",
    env,
    device="cpu",
    n_steps=2048,
    batch_size=512,
    learning_rate=3e-4,
    verbose=1,
)
model.learn(total_timesteps=300_000)
model.save("ppo_preflop")
print("✅ PPO 訓練完成！")
