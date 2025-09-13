# agents/preflop_env.py

import numpy as np
from gymnasium import Env, spaces
from game.game import setup_config, start_poker
from agents.agent import setup_ai as my_setup_ai

class PreflopEnv(Env):
    def __init__(self, baseline_id="call_player"):
        super().__init__()
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(0.0, 1.0, (3,), np.float32)
        self.my_ai = my_setup_ai()
        
        # 動態導入 baseline
        try:
            baseline_module = __import__(baseline_id)
            self.opp_ai = getattr(baseline_module, "setup_ai")()
        except ImportError:
            # 如果無法導入指定的 baseline，使用 call_player
            from agents.call_player import setup_ai as call_setup
            self.opp_ai = call_setup()

    def reset(self, seed=None, options=None):
        cfg = setup_config(max_round=1, initial_stack=1000, small_blind_amount=5)
        cfg.register_player("p1", self.my_ai)
        cfg.register_player("p2", self.opp_ai)
        _ = start_poker(cfg, verbose=0)
        b = self.my_ai.last_bucket or 0.0
        self.last_obs = np.array([b, 1.0, 0.1], np.float32)
        return self.last_obs, {}

    def step(self, action):
        # 強制 p1 執行 action，再讓 baseline 跟一次
        def make_agent(act):
            from agents.agent import MyAgent
            a = MyAgent()
            def forced(valid, hole, state):
                if act==0: return "fold", 0
                if act==1: return "call", valid[1]["amount"]
                return "raise", valid[2]["amount"]["min"]
            a.declare_action = forced
            return a

        cfg = setup_config(max_round=1, initial_stack=1000, small_blind_amount=5)
        cfg.register_player("p1", make_agent(action))
        cfg.register_player("p2", self.opp_ai)
        res = start_poker(cfg, verbose=0)
        final = next(p["stack"] for p in res["players"] if p["name"]=="p1")
        r = final - 1000
        return self.last_obs, r, True, {}

