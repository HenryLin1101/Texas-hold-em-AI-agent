from game.game import BasePokerPlayer
import numpy as np
from stable_baselines3 import PPO
import gymnasium as gym
from gymnasium import spaces

# ---------- 改進版 State (含 Monte-Carlo 胜率) & PPO Agent ----------
class PokerEnv(gym.Env):
    def __init__(self, baseline_id='call_player'):
        super().__init__()
        self.action_space = spaces.Discrete(3)  # 0 fold,1 call,2 raise
        # Observation: [bucket, stack_ratio, to_call_ratio, mc_strength, street_flag]
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(5,), dtype=np.float32)
        self.baseline_id = baseline_id
        self.reset()

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.my_stack = 1000
        self.opp_stack = 1000
        self.pot = 0
        self.street = 'preflop'
        self.hole_card = []
        self.community = []
        self.opp_actions = []
        return self._get_obs(), {}

    def step(self, action):
        # 執行行動
        to_call = 10 if self.street=='preflop' else 0
        min_raise = 20
        if action==0:  # fold
            reward = -self.pot/2
            done = True
        elif action==1: # call
            self.my_stack -= to_call; self.pot += to_call
            reward=0; done=False
        else:          # raise
            self.my_stack -= min_raise; self.pot += min_raise
            reward=0; done=False
        # 對手簡易 call_player 模擬
        if not done:
            opp_act='call'
            if opp_act=='fold': reward=self.pot/2; done=True
            elif opp_act=='call': self.opp_stack-=to_call; self.pot+=to_call
            else: self.opp_stack-=min_raise; self.pot+=min_raise
            self.opp_actions.append(opp_act)
        # 發牌到翻牌後
        if self.street=='preflop' and not done:
            self.street='flop'
            self.community=['C1','C2','C3']  # 只示意
        return self._get_obs(), reward, done, False, {}

    def _get_obs(self):
        # bucket
        ranks={'2':2,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9,'T':10,'J':11,'Q':12,'K':13,'A':14}
        if self.hole_card:
            r1=ranks[self.hole_card[0][0]]; r2=ranks[self.hole_card[1][0]]
            bucket=(r1+r2)/2/14
        else:
            bucket=0.5
        stack_ratio=self.my_stack/1000
        to_call_ratio=(10/100) if self.street=='preflop' else 0
        # Monte-Carlo 或引擎估值 (此處 stub)
        mc_strength=0.5
        street_flag=0 if self.street=='preflop' else 1
        return np.array([bucket,stack_ratio,to_call_ratio,mc_strength,street_flag],dtype=np.float32)

class PPOAgent(BasePokerPlayer):
    def __init__(self):
        super().__init__()
        self.env=PokerEnv()
        # 載入已訓練模型，policy_kwargs 同 train_selfplay 保持一致
        self.model=PPO.load("ppo_selfplay.zip", env=self.env, device='cpu')
    
    def declare_action(self, valid_actions, hole, state):
        # 更新觀察
        self.env.hole_card=hole
        self.env.community=state['community_card']
        self.env.street=state['street']
        obs=self.env._get_obs()
        act,_=self.model.predict(obs,deterministic=True)
        amap={0:'fold',1:'call',2:'raise'}
        a=amap[int(act)]
        if a=='fold': return 'fold',0
        if a=='call': return 'call',valid_actions[1]['amount']
        return 'raise',valid_actions[2]['amount']['min']

    def receive_game_start_message(self,info): pass
    def receive_round_start_message(self,*a): pass
    def receive_street_start_message(self,*a): pass
    def receive_game_update_message(self,*a): pass
    def receive_round_result_message(self,*a): pass

def setup_ai(): return PPOAgent()
