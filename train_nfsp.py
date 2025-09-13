# train_nfsp.py

from sb3_contrib.nfsp.nfsp import NFSP
from stable_baselines3.common.vec_env import DummyVecEnv
from agents.preflop_env import PreflopEnv

if __name__ == "__main__":
    env = DummyVecEnv([lambda: PreflopEnv()])
    model = NFSP(
        policy="MlpPolicy",
        env=env,
        replay_buffer_capacity=200_000,
        q_network_layers=[64,64],
        policy_network_layers=[64,64],
        learning_rate_q=1e-3,
        learning_rate_policy=1e-3,
        batch_size=256,
        train_freq_q=1,
        train_freq_policy=1,
        use_cuda=False,
        verbose=1,
        tensorboard_log="./nfsp_tb/"
    )
    model.learn(total_timesteps=1_000_000)
    model.save("nfsp_preflop")
    print("✅ NFSP 訓練完成，模型已存 nfsp_preflop.zip")
