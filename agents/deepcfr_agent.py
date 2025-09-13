import torch
import numpy as np
from game.game import BasePokerPlayer
from open_spiel.python.algorithms import deep_cfr
import open_spiel.python.rl_environment as rl_env

class DeepCFRAgent(BasePokerPlayer):
    def __init__(self, policy_path="deepcfr_policy.pth"):
        super().__init__()
        # 載入訓練好的 average policy
        self.average_policies = torch.load(policy_path, map_location="cpu")
        # 建一個 RL environment 用來 encode state
        self.env = rl_env.Environment(game="no_limit_holdem")

    def declare_action(self, valid_actions, hole_card, state):
        # 1) 用 open_spiel state 表示
        obs = deep_cfr.make_observation(state)  # pseudo-code
        # 2) 根據玩家位置挑 policy network
        player_id = 0 if state["current_player"] == self.uuid else 1
        dist = self.average_policies[player_id].policy(obs)
        action_idx = dist.argmax().item()
        # 3) map 回 fold/call/raise
        if action_idx == 0: return "fold", 0
        if action_idx == 1: return "call", valid_actions[1]['amount']
        return "raise", valid_actions[2]['amount']['min']

    # 其他 callback 空實作
    def receive_game_start_message(self, game_info): pass
    def receive_round_start_message(self, *args): pass
    def receive_street_start_message(self, *args): pass
    def receive_game_update_message(self, *args): pass
    def receive_round_result_message(self, *args): pass

def setup_ai():
    return DeepCFRAgent()
