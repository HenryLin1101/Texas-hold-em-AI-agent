# train.py  ── 2025-06-11

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from game.game import setup_config, start_poker
from agents.agent import setup_ai as my_setup_ai

# 多個 baseline factory
from agents.call_player     import setup_ai as call_setup
from baseline0              import setup_ai as base0_setup
from baseline1              import setup_ai as base1_setup
from baseline2              import setup_ai as base2_setup
from baseline3              import setup_ai as base3_setup
from baseline4              import setup_ai as base4_setup
from baseline5              import setup_ai as base5_setup
from baseline6              import setup_ai as base6_setup
from baseline7              import setup_ai as base7_setup

class PreflopPokerEnv(gym.Env):
    """
    只封裝 **Pre-flop** 決策：
      - action_space : 0 fold / 1 call / 2 raise
      - observation  : [bucket(0~1) , stack_ratio , to_call_ratio] → 3 維
    """

    def __init__(self):
        super().__init__()
        self.action_space      = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=0.0, high=1.0,
                                            shape=(3,), dtype=np.float32)

        # 我方原始 AI 實例
        self.base_me = my_setup_ai()

        # baseline 工廠 map
        self.baseline_factories = {
            'call_player': call_setup,
            'baseline0':   base0_setup,
            'baseline1':   base1_setup,
            'baseline2':   base2_setup,
            'baseline3':   base3_setup,
            'baseline4':   base4_setup,
            'baseline5':   base5_setup,
            'baseline6':   base6_setup,
            'baseline7':   base7_setup,
        }
        self._pick_new_opponent()

    def _pick_new_opponent(self):
        import random
        name = random.choice(list(self.baseline_factories.keys()))
        self.opp_name = name
        self.opp_ai   = self.baseline_factories[name]()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._pick_new_opponent()
        cfg = setup_config(max_round=1, initial_stack=1000,
                           small_blind_amount=5)
        cfg.register_player(name="p1", algorithm=self.base_me)
        cfg.register_player(name="p2", algorithm=self.opp_ai)
        # 執行一次讓 base_me 計算桶
        _ = start_poker(cfg, verbose=0)

        bucket        = (self.base_me.last_bucket or 0) / 2.0
        stack_ratio   = 1.0
        to_call_ratio = 10 / 200.0
        obs = np.array([bucket, stack_ratio, to_call_ratio], dtype=np.float32)
        self.last_obs = obs
        return obs, {}

    def step(self, action: int):
        from agents.agent import MyAgent
        # 強制覆寫 p1 動作
        def forced_agent(act_idx):
            a = MyAgent()
            def force(valid, hole, state):
                f, c, r = valid
                if act_idx == 0: return "fold", 0
                if act_idx == 1: return "call", c["amount"]
                return "raise", r["amount"]["min"]
            a.declare_action = force
            return a

        cfg = setup_config(max_round=1, initial_stack=1000,
                           small_blind_amount=5)
        cfg.register_player(name="p1", algorithm=forced_agent(action))
        cfg.register_player(name="p2", algorithm=self.opp_ai)
        res = start_poker(cfg, verbose=0)
        final_stack = next(p["stack"] for p in res["players"] if p["name"]=="p1")
        reward = final_stack - 1000
        done, trunc = True, False
        info = {"opponent": self.opp_name}
        return self.last_obs, reward, done, trunc, info

# 測試用
if __name__ == "__main__":
    env = PreflopPokerEnv()
    obs, _ = env.reset(seed=42)
    print("obs =", obs)
    for a in range(3):
        _, r, *_ = env.step(a)
        print(f"action {a} → reward {r}")
