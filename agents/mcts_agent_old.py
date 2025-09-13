# -*- coding: utf-8 -*-
import numpy as np
from collections import defaultdict
import math
from typing import Dict, List, Tuple, Optional
import random
from game.players import BasePokerPlayer
import logging
from itertools import combinations
from game.engine.hand_evaluator import HandEvaluator
from game.engine.card import Card

# 設置日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Node:
    def __init__(self, prior: float = 1.0):
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior = prior
        self.children: Dict[int, 'Node'] = {}  # action -> Node
        self.value = 0.0
        self.state = None  # 存儲節點對應的遊戲狀態
        self.action_history = []  # 記錄到達該節點的行動歷史

    def expanded(self) -> bool:
        return len(self.children) > 0

    def value_mean(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

class MCTSAgent(BasePokerPlayer):
    # 牌組常量
    CARD_RANKS = '23456789TJQKA'
    CARD_SUITS = 'CDHS'

    def __init__(self, 
                 num_simulations: int = 100,  # 減少模擬次數
                 c_puct: float = 0.7,
                 dirichlet_alpha: float = 0.3,
                 dirichlet_weight: float = 0.25):
        super().__init__()
        self.name = "mcts_agent"
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_weight = dirichlet_weight
        
        # 初始化完整的牌組
        self.STATIC_DECK = [Card.from_str(s + r) for s in self.CARD_SUITS for r in self.CARD_RANKS]

        # 遊戲狀態相關
        self.hole_card = None
        self.community_card = []
        self.stack = 1000  # 初始籌碼
        self.opponent_stack = 1000
        self.pot = 0
        self.current_street = "preflop"
        self.last_action = None
        self.last_amount = 0
        self.is_small_blind = False
        self.position = None  # 'SB' or 'BB'
        self.action_history = []  # 記錄本局的行動歷史
        
        # 對手模型
        self.opponent_model = {
            'aggression': 0.5,  # 對手的攻擊性 (0-1)
            'bluff_frequency': 0.3,  # 對手的詐唬頻率 (0-1)
            'fold_to_raise': 0.6,  # 對手面對加注時的棄牌率 (0-1)
        }

    def _update_opponent_model(self, action: str, amount: int):
        """更新對手模型"""
        if action == 'raise':
            self.opponent_model['aggression'] = 0.7 * self.opponent_model['aggression'] + 0.3
        elif action == 'call':
            self.opponent_model['aggression'] = 0.9 * self.opponent_model['aggression'] + 0.1
        elif action == 'fold':
            self.opponent_model['fold_to_raise'] = 0.7 * self.opponent_model['fold_to_raise'] + 0.3

    def _chen_formula_score(self, card1: str, card2: str) -> float:
        """使用陳氏公式評估起手牌強度"""
        rank_map = {'A': 10, 'K': 8, 'Q': 7, 'J': 6, 'T': 5,
                   '9': 4.5, '8': 4, '7': 3.5, '6': 3, '5': 2.5,
                   '4': 2, '3': 1.5, '2': 1}
        r1, r2 = card1[1], card2[1]
        v1, v2 = rank_map[r1], rank_map[r2]
        score = max(v1, v2)

        # pair
        if r1 == r2:
            score = max(5, score * 2)
            if score < 5:
                score -= 1

        # suited
        if card1[0] == card2[0]:
            score += 2

        # gap
        gap = abs("23456789TJQKA".index(r1) - "23456789TJQKA".index(r2)) - 1
        if gap == 0:
            score += 1
        elif gap in (2, 3):
            score -= 1
        elif gap >= 4:
            score -= 2

        # wheel bonus
        if {"A", "2"} <= {r1, r2} and card1[0] == card2[0]:
            score += 1

        return max(score, 0)

    def _evaluate_hand_strength(self, hole_card: List[str], community_card: List[str]) -> float:
        """評估當前手牌強度，使用陳氏公式和實際牌力評估"""
        if not hole_card:
            return 0.0

        # 如果是翻牌前，使用陳氏公式
        if not community_card:
            return self._chen_formula_score(hole_card[0], hole_card[1]) / 10.0  # 歸一化到 0-1

        # 翻牌後使用實際牌力評估
        my_cards_obj = [Card.from_str(c) for c in hole_card]
        community_cards_obj = [Card.from_str(c) for c in community_card]
        raw_strength = HandEvaluator.eval_hand(my_cards_obj, community_cards_obj)
        
        # 簡單的將原始強度映射到 0-1 範圍
        strength = min(1.0, raw_strength / 1000000.0)  # 根據實際牌力值調整

        # 其他因素
        position_bonus = 0.1 if self.position == 'BB' else 0.0
        stack_ratio = min(self.stack / 1000, 2.0)
        stack_bonus = (stack_ratio - 1.0) * 0.1
        
        # 根據街區調整
        street_multiplier = {
            'preflop': 0.8,
            'flop': 1.0,
            'turn': 1.2,
            'river': 1.5
        }.get(self.current_street, 1.0)
        
        return min(max((strength + position_bonus + stack_bonus) * street_multiplier, 0.0), 1.0)

    def _simulate(self, state, valid_actions: List[dict]) -> float:
        """優化的蒙特卡洛模擬"""
        if not valid_actions:
            return 0.0

        # 如果是翻牌前，使用陳氏公式快速評估
        if not self.community_card:
            chen_score = self._chen_formula_score(self.hole_card[0], self.hole_card[1])
            if chen_score < 5.0:  # 極弱牌
                return 0.2
            elif chen_score < 8.0:  # 一般牌
                return 0.5
            else:  # 強牌
                return 0.8

        # 翻牌後使用實際模擬
        my_hole_cards_obj = [Card.from_str(c) for c in self.hole_card]
        community_cards_obj = [Card.from_str(c) for c in self.community_card]

        # 計算還有多少對手
        num_opponents = sum(1 for s in state['seats'] if s['uuid'] != self.uuid and s['state'] == 'participating')
        if num_opponents == 0:
            return 1.0

        # 創建剩餘牌組
        known_cards = my_hole_cards_obj + community_cards_obj
        remaining_deck = [c for c in self.STATIC_DECK if c not in known_cards]
        
        # 需要抽取的牌
        need_board_cards = 5 - len(community_cards_obj)
        need_opponent_cards = 2  # 只模擬一個對手

        # 執行較少次數的模擬
        sim_count = min(50, self.num_simulations)  # 限制模擬次數
        wins = ties = 0

        for _ in range(sim_count):
            if len(remaining_deck) < need_board_cards + need_opponent_cards:
                continue

            # 一次性抽取所有需要的牌
            draw_cards = random.sample(remaining_deck, need_board_cards + need_opponent_cards)
            simulated_community = community_cards_obj + draw_cards[:need_board_cards]
            simulated_opponent_hole = draw_cards[need_board_cards:need_board_cards + 2]

            # 評估牌力
            my_score = HandEvaluator.eval_hand(my_hole_cards_obj, simulated_community)
            opponent_score = HandEvaluator.eval_hand(simulated_opponent_hole, simulated_community)

            if my_score > opponent_score:
                wins += 1
            elif my_score == opponent_score:
                ties += 1

        return (wins + 0.5 * ties) / sim_count if sim_count > 0 else 0.0

    def _get_action_probs(self, valid_actions: List[dict]) -> List[float]:
        """優化的動作概率計算"""
        if not valid_actions:
            return [1.0 / len(valid_actions)] * len(valid_actions)

        # 使用陳氏公式或實際模擬計算勝率
        win_prob = self._simulate(None, valid_actions)  # 傳入 None 因為我們不需要完整的 state
        
        # 計算底池賠率
        pot_odds = self.pot / (self.stack + self.opponent_stack) if (self.stack + self.opponent_stack) > 0 else 0
        
        # 初始化概率
        probs = np.zeros(len(valid_actions))
        
        # 根據勝率和底池賠率調整概率
        if win_prob > 0.6:  # 高勝率
            if any(a['action'] == 'raise' for a in valid_actions):
                probs[self._get_action_index({'action': 'raise'})] = 0.7
            probs[self._get_action_index({'action': 'call'})] = 0.2
            probs[self._get_action_index({'action': 'fold'})] = 0.1
        elif win_prob > pot_odds:  # 勝率高於底池賠率
            probs[self._get_action_index({'action': 'call'})] = 0.8
            if any(a['action'] == 'raise' for a in valid_actions):
                probs[self._get_action_index({'action': 'raise'})] = 0.1
            probs[self._get_action_index({'action': 'fold'})] = 0.1
        else:  # 勝率較低
            probs[self._get_action_index({'action': 'fold'})] = 0.7
            probs[self._get_action_index({'action': 'call'})] = 0.2
            if any(a['action'] == 'raise' for a in valid_actions):
                probs[self._get_action_index({'action': 'raise'})] = 0.1

        # 確保有可行的動作時概率不為零
        for action in valid_actions:
            if action['action'] == 'fold' and probs[self._get_action_index({'action': 'fold'})] == 0:
                probs[self._get_action_index({'action': 'fold'})] = 0.01
            if action['action'] == 'call' and probs[self._get_action_index({'action': 'call'})] == 0:
                probs[self._get_action_index({'action': 'call'})] = 0.01
            if action['action'] == 'raise' and probs[self._get_action_index({'action': 'raise'})] == 0:
                probs[self._get_action_index({'action': 'raise'})] = 0.01

        # 正規化概率
        total = np.sum(probs)
        if total > 0:
            probs = probs / total
        else:
            probs = np.ones(len(valid_actions)) / len(valid_actions)
        
        return probs.tolist()

    def _get_action_index(self, action: dict) -> int:
        """獲取動作的索引"""
        action_map = {'fold': 0, 'call': 1, 'raise': 2}
        return action_map.get(action['action'], 0)

    def declare_action(self, valid_actions, hole_card, round_state):
        """改進的動作宣告邏輯"""
        try:
            # 更新遊戲狀態
            self.hole_card = hole_card
            self.community_card = round_state.get('community_card', [])
            self.stack = next(s['stack'] for s in round_state['seats'] if s['uuid'] == self.uuid)
            self.opponent_stack = next(s['stack'] for s in round_state['seats'] if s['uuid'] != self.uuid)
            self.pot = round_state['pot']['main']['amount']
            self.current_street = round_state.get('street', 'preflop')
            
            # 更新位置信息
            if round_state.get('small_blind_pos') is not None:
                self.position = 'SB' if round_state['small_blind_pos'] == round_state['seats'].index(next(s for s in round_state['seats'] if s['uuid'] == self.uuid)) else 'BB'

            # 使用優化的 MCTS 選擇動作
            action_probs = self._get_action_probs(valid_actions)
            action_idx = np.argmax(action_probs)
            action = valid_actions[action_idx]
            
            # 如果是加注，選擇合適的加注量
            if action['action'] == 'raise':
                min_raise = action['amount']['min']
                max_raise = action['amount']['max']
                if max_raise == -1:  # 無上限
                    max_raise = self.stack
                
                # 根據勝率和底池大小選擇加注量
                win_prob = self._simulate(round_state, valid_actions)
                if win_prob > 0.7:  # 高勝率
                    amount = min(max_raise, int(self.pot * 1.5))  # 大加注
                elif win_prob > 0.5:  # 中等勝率
                    amount = min(max_raise, int(self.pot * 0.75))  # 適中加注
                else:  # 低勝率
                    amount = min_raise  # 最小加注
                
                amount = max(min_raise, min(amount, max_raise))
            else:
                amount = action['amount']

            # 更新行動歷史
            self.action_history.append((action['action'], amount))
            
            return action['action'], amount

        except Exception as e:
            logger.error(f"Error in declare_action: {e}")
            # 發生錯誤時選擇最安全的動作
            return valid_actions[0]['action'], valid_actions[0]['amount']

    def receive_game_start_message(self, game_info):
        """遊戲開始時重置狀態"""
        self.stack = 1000
        self.opponent_stack = 1000
        self.pot = 0
        self.current_street = "preflop"
        self.last_action = None
        self.last_amount = 0
        self.action_history = []

    def receive_round_start_message(self, round_count, hole_card, seats):
        """回合開始時更新狀態"""
        self.hole_card = hole_card
        self.community_card = []
        self.current_street = "preflop"
        self.action_history = []

    def receive_street_start_message(self, street, round_state):
        """街區開始時更新狀態"""
        self.current_street = street
        self.community_card = round_state.get('community_card', [])

    def receive_game_update_message(self, new_action, round_state):
        """遊戲更新時更新狀態"""
        self.pot = round_state['pot']['main']['amount']
        self.stack = next(s['stack'] for s in round_state['seats'] if s['uuid'] == self.uuid)
        self.opponent_stack = next(s['stack'] for s in round_state['seats'] if s['uuid'] != self.uuid)
        self.last_action = new_action['action']
        self.last_amount = new_action['amount']

    def receive_round_result_message(self, winners, hand_info, round_state):
        """回合結束時更新狀態"""
        pass

def setup_ai():
    """返回一個MCTS agent實例"""
    return MCTSAgent(
        num_simulations=100,  # 減少模擬次數
        c_puct=0.7,
        dirichlet_alpha=0.3,
        dirichlet_weight=0.25
    )

# 直接導出 setup_ai 函數
__all__ = ['setup_ai', 'MCTSAgent'] 