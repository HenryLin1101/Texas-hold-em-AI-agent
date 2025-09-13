# -*- coding: utf-8 -*-
import numpy as np
from collections import defaultdict
import math
from typing import Dict, List, Tuple, Optional
import random
from game.players import BasePokerPlayer
import logging
from itertools import combinations
from game.engine.hand_evaluator_20bits import HandEvaluator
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
                 num_simulations: int = 3000,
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

    def _evaluate_hand_strength(self, hole_card: List[str], community_card: List[str]) -> float:
        """評估當前手牌強度，考慮更多因素"""
        if not hole_card:
            return 0.0

        # 將手牌和公共牌轉換為 Card 對象
        my_cards_obj = [Card.from_str(c) for c in hole_card]
        community_cards_obj = [Card.from_str(c) for c in community_card]

        # 使用 HandEvaluator 評估當前手牌的原始強度 (0-1)
        raw_strength = HandEvaluator.eval_hand(my_cards_obj, community_cards_obj)
        
        # 簡單的將原始強度映射到 0-1 範圍，並加入一些預設的偏移
        # 這裡可以根據實際效果進一步調整映射方式
        strength = min(1.0, raw_strength + 0.1) # 給予一定優勢

        # 其他因素，例如位置優勢、籌碼深度影響、當前街區影響
        position_bonus = 0.1 if self.position == 'BB' else 0.0
        stack_ratio = min(self.stack / 1000, 2.0)  # 標準化籌碼深度
        stack_bonus = (stack_ratio - 1.0) * 0.1  # 籌碼越多，優勢越大
        street_multiplier = {
            'preflop': 0.8,
            'flop': 1.0,
            'turn': 1.2,
            'river': 1.5
        }.get(self.current_street, 1.0)
        
        # 綜合評分
        final_score = (strength + position_bonus + stack_bonus) * street_multiplier
        
        return min(max(final_score, 0.0), 1.0)

    def _simulate(self, state, valid_actions: List[dict]) -> float:
        """實現真正的蒙特卡洛模擬"""
        my_hole_cards_obj = [Card.from_str(c) for c in self.hole_card]
        community_cards_obj = [Card.from_str(c) for c in self.community_card]

        # 計算還有多少對手 (假設只有兩個玩家)
        num_opponents = sum(1 for s in state['seats'] if s['uuid'] != self.uuid and s['state'] == 'participating')
        if num_opponents == 0: # 如果沒有其他對手，直接判斷為贏 (因為他們都棄牌了)
            return 1.0

        wins = 0
        ties = 0

        # 創建剩餘牌組
        known_cards = my_hole_cards_obj + community_cards_obj
        remaining_deck = [c for c in self.STATIC_DECK if c not in known_cards]
        
        # 需要抽取的公共牌數量
        need_board_cards = 5 - len(community_cards_obj)
        # 需要抽取的對手手牌數量
        need_opponent_cards = 2 * num_opponents

        # 執行模擬
        for _ in range(self.num_simulations):
            if len(remaining_deck) < need_board_cards + need_opponent_cards:
                # 如果剩餘牌不夠抽取，跳過本次模擬
                continue

            draw_cards = random.sample(remaining_deck, need_board_cards + need_opponent_cards)

            # 模擬公共牌
            simulated_community = community_cards_obj + draw_cards[:need_board_cards]

            # 模擬對手手牌 (只考慮一個對手)
            simulated_opponent_hole = draw_cards[need_board_cards : need_board_cards + 2]

            # 評估 MCTS 自己的手牌強度
            my_score = HandEvaluator.eval_hand(my_hole_cards_obj, simulated_community)

            # 評估模擬對手的手牌強度
            opponent_score = HandEvaluator.eval_hand(simulated_opponent_hole, simulated_community)

            if my_score > opponent_score:
                wins += 1
            elif my_score == opponent_score:
                ties += 1

        # 計算勝率 (加 0.5 * ties 是標準做法)
        total_simulations = self.num_simulations
        if total_simulations == 0: # 避免除以零
            return 0.0
            
        win_probability = (wins + 0.5 * ties) / total_simulations
        
        # 將勝率轉換為 MCTS 的獎勵值，可以根據需要調整映射
        # 例如：簡單返回勝率，或者將勝率映射到 -1 到 1 的範圍
        return win_probability

    def _get_action_probs(self, valid_actions: List[dict]) -> List[float]:
        """改進的動作概率計算"""
        if not valid_actions:
            return [1.0 / len(valid_actions)] * len(valid_actions)
        
        # 評估當前手牌強度 (現在 HandEvaluator 返回的是實際牌力值)
        my_hole_cards_obj = [Card.from_str(c) for c in self.hole_card]
        community_cards_obj = [Card.from_str(c) for c in self.community_card]
        hand_strength = HandEvaluator.eval_hand(my_hole_cards_obj, community_cards_obj) # 這裡直接使用 HandEvaluator 結果

        # 模擬多次以獲得更穩定的勝率估計 (類似同学的 _calc_win_prob)
        sim_wins = 0
        sim_ties = 0
        sim_count = 500 # 這裡可以使用一個較小的模擬次數，因為已經在 MCTS 模擬中進行了更多次

        known_cards = my_hole_cards_obj + community_cards_obj
        remaining_deck = [c for c in self.STATIC_DECK if c not in known_cards]
        
        need_board_cards = 5 - len(community_cards_obj)
        need_opponent_cards = 2 # 假設一個對手

        for _ in range(sim_count):
            if len(remaining_deck) < need_board_cards + need_opponent_cards:
                continue
            draw_cards = random.sample(remaining_deck, need_board_cards + need_opponent_cards)
            simulated_community = community_cards_obj + draw_cards[:need_board_cards]
            simulated_opponent_hole = draw_cards[need_board_cards : need_board_cards + 2]

            my_score = HandEvaluator.eval_hand(my_hole_cards_obj, simulated_community)
            opponent_score = HandEvaluator.eval_hand(simulated_opponent_hole, simulated_community)

            if my_score > opponent_score:
                sim_wins += 1
            elif my_score == opponent_score:
                sim_ties += 1
        
        actual_win_prob = (sim_wins + 0.5 * sim_ties) / sim_count if sim_count > 0 else 0.0

        pot_odds = self.pot / (self.stack + self.opponent_stack) if (self.stack + self.opponent_stack) > 0 else 0
        position_advantage = 0.1 if self.position == 'BB' else 0.0 # 保持原有位置優勢考量
        
        # 初始化概率
        probs = np.zeros(len(valid_actions))
        
        # 根據實際勝率和底池賠率調整概率
        # 這部分的邏輯可以更複雜，但先從簡化開始
        if actual_win_prob > 0.6: # 高勝率
            if any(a['action'] == 'raise' for a in valid_actions):
                probs[self._get_action_index({'action': 'raise'})] = 0.7 # 傾向加注
            probs[self._get_action_index({'action': 'call'})] = 0.2
            probs[self._get_action_index({'action': 'fold'})] = 0.1
        elif actual_win_prob > pot_odds: # 勝率高於底池賠率
            probs[self._get_action_index({'action': 'call'})] = 0.8 # 傾向跟注
            if any(a['action'] == 'raise' for a in valid_actions):
                probs[self._get_action_index({'action': 'raise'})] = 0.1
            probs[self._get_action_index({'action': 'fold'})] = 0.1
        else: # 勝率較低
            probs[self._get_action_index({'action': 'fold'})] = 0.7 # 傾向棄牌
            probs[self._get_action_index({'action': 'call'})] = 0.2
            if any(a['action'] == 'raise' for a in valid_actions):
                probs[self._get_action_index({'action': 'raise'})] = 0.1

        # 確保有可行的動作時概率不為零
        for i, action in enumerate(valid_actions):
            if action['action'] == 'fold' and probs[self._get_action_index({'action': 'fold'})] == 0: probs[self._get_action_index({'action': 'fold'})] = 0.01
            if action['action'] == 'call' and probs[self._get_action_index({'action': 'call'})] == 0: probs[self._get_action_index({'action': 'call'})] = 0.01
            if action['action'] == 'raise' and probs[self._get_action_index({'action': 'raise'})] == 0: probs[self._get_action_index({'action': 'raise'})] = 0.01

        # 正規化概率
        total = np.sum(probs)
        if total > 0:
            probs = probs / total
        else:
            probs = np.ones(len(valid_actions)) / len(valid_actions) # Fallback to uniform if all are zero
        
        return probs.tolist()

    def _ucb_score(self, parent: Node, child: Node) -> float:
        """計算UCB分數"""
        if child.visit_count == 0:
            return float('inf')
        
        # UCB公式: Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
        q_value = child.value_mean()
        ucb = q_value + self.c_puct * child.prior * math.sqrt(parent.visit_count) / (1 + child.visit_count)
        return ucb

    def _select_child(self, node: Node) -> Tuple[int, Node]:
        """選擇最佳子節點"""
        return max(node.children.items(), key=lambda x: self._ucb_score(node, x[1]))

    def _expand_node(self, node: Node, valid_actions: List[dict], action_probs: List[float]):
        """擴展節點"""
        # 添加Dirichlet噪聲
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(valid_actions))
        for action, prob, noise_prob in zip(valid_actions, action_probs, noise):
            prior = (1 - self.dirichlet_weight) * prob + self.dirichlet_weight * noise_prob
            action_idx = self._get_action_index(action)
            node.children[action_idx] = Node(prior=prior)

    def _get_action_index(self, action: dict) -> int:
        """將動作轉換為索引"""
        action_name = action.get('action', '')
        if action_name == 'fold':
            return 0
        elif action_name == 'call':
            return 1
        else:  # raise
            return 2

    def _backpropagate(self, path: List[Tuple[Node, int]], value: float):
        """反向傳播更新節點統計信息"""
        for node, _ in path:
            node.visit_count += 1
            node.value_sum += value
            node.value = node.value_mean()
            value = -value  # 對手視角

    def get_action(self, state, valid_actions: List[dict], action_probs: Optional[List[float]] = None) -> int:
        """使用MCTS選擇最佳動作"""
        root = Node()
        
        # 如果沒有提供action_probs，使用均勻分布
        if action_probs is None:
            action_probs = [1.0 / len(valid_actions)] * len(valid_actions)
        
        # 擴展根節點
        self._expand_node(root, valid_actions, action_probs)
        
        # 執行模擬
        for _ in range(self.num_simulations):
            node = root
            search_path = [(node, -1)]  # (node, action)
            
            # 選擇階段
            while node.expanded():
                action, node = self._select_child(node)
                search_path.append((node, action))
            
            # 擴展和模擬階段
            parent, action = search_path[-2]
            value = self._simulate(state, valid_actions)
            
            # 反向傳播
            self._backpropagate(search_path, value)
        
        # 選擇訪問次數最多的動作
        best_action = max(root.children.items(), key=lambda x: x[1].visit_count)[0]
        logger.info(f"MCTS selected action {best_action} with visit count {root.children[best_action].visit_count}")
        return best_action

    def declare_action(self, valid_actions, hole_card, round_state):
        """實現poker agent接口"""
        # 更新遊戲狀態
        self.hole_card = hole_card
        self.community_card = round_state.get('community_card', [])
        self.current_street = round_state.get('street', 'preflop')
        
        # 更新玩家狀態
        players = round_state.get('seats', [])
        my_pos = 0 if self.is_small_blind else 1
        self.stack = players[my_pos].get('stack', 1000)
        self.opponent_stack = players[1-my_pos].get('stack', 1000)
        self.pot = round_state.get('pot', {}).get('main', {}).get('amount', 0)
        
        # 更新位置信息
        self.position = 'SB' if self.is_small_blind else 'BB'
        
        # 獲取動作概率
        action_probs = self._get_action_probs(valid_actions)
        
        # 使用MCTS選擇動作
        action_idx = self.get_action(round_state, valid_actions, action_probs)
        
        # 轉換為poker格式的動作
        action = valid_actions[action_idx]
        action_name = action['action']
        amount = action.get('amount', 0)

        # 如果是raise動作，需要從amount字典中獲取具體數值
        if action_name == 'raise' and isinstance(amount, dict):
            amount = amount.get('min', 0) # 預設使用最小加注金額
        
        # 記錄動作
        self.action_history.append((action_name, amount))
        
        logger.info(f"Declaring action: {action_name} with amount {amount}")
        logger.info(f"Hand strength: {self._evaluate_hand_strength(hole_card, self.community_card):.2f}")
        logger.info(f"Position: {self.position}, Pot odds: {self.pot/(self.stack+self.opponent_stack):.2f}")
        
        return action_name, amount

    def receive_game_start_message(self, game_info):
        """接收遊戲開始消息"""
        self.is_small_blind = game_info.get('seats', [])[0].get('uuid') == self.uuid
        self.position = 'SB' if self.is_small_blind else 'BB'
        self.action_history = []
        # 重置對手模型，確保每局遊戲從新開始
        self.opponent_model = {
            'aggression': 0.5,
            'bluff_frequency': 0.3,
            'fold_to_raise': 0.6,
        }
        logger.info(f"Game started. I am {'small blind' if self.is_small_blind else 'big blind'}")
    
    def receive_round_start_message(self, round_count, hole_card, seats):
        """接收回合開始消息"""
        self.hole_card = hole_card
        self.community_card = []
        self.current_street = "preflop"
        self.action_history = []
        logger.info(f"Round {round_count} started. Hole cards: {hole_card}")
    
    def receive_street_start_message(self, street, round_state):
        """接收街區開始消息"""
        self.current_street = street
        self.community_card = round_state.get('community_card', [])
        logger.info(f"Street {street} started. Community cards: {self.community_card}")
    
    def receive_game_update_message(self, action, round_state):
        """接收遊戲更新消息"""
        self.last_action = action.get('action')
        self.last_amount = action.get('amount', 0)
        self._update_opponent_model(self.last_action, self.last_amount)
        logger.info(f"Game updated: {action}")
    
    def receive_round_result_message(self, winners, hand_info, round_state):
        """接收回合結果消息"""
        logger.info(f"Round ended. Winners: {winners}")
        # 重置狀態
        self.hole_card = None
        self.community_card = []
        self.current_street = "preflop"
        self.last_action = None
        self.last_amount = 0
        self.action_history = []

def setup_ai():
    """返回一個MCTS agent實例"""
    return MCTSAgent(
        num_simulations=1000,
        c_puct=0.7,
        dirichlet_alpha=0.3,
        dirichlet_weight=0.25
    )

# 直接導出 setup_ai 函數
__all__ = ['setup_ai', 'MCTSAgent'] 