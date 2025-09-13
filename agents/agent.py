# agents/agent.py
from game.game import BasePokerPlayer
from game.engine.hand_evaluator import HandEvaluator
import random


class MyAgent(BasePokerPlayer):
    """
    改进版 Strength-based Agent：
    - 更好的 preflop 手牌评估
    - 动态阈值调整
    - 加入适当的随机性和bluff
    """

    def __init__(self, baseline_index=0):
        super().__init__()
        self.last_bucket = None
        self.opponent_actions = []
        self.round_count = 0
        self.baseline_index = baseline_index

    def _preflop_hand_strength(self, hole_card):
        """基于Sklansky-Malmuth分组的preflop评估"""
        rank_values = {
            'A': 14, 'K': 13, 'Q': 12, 'J': 11, 'T': 10,
            '9': 9, '8': 8, '7': 7, '6': 6, '5': 5, '4': 4, '3': 3, '2': 2
        }
        
        card1, card2 = hole_card
        rank1, suit1 = card1[0], card1[1]
        rank2, suit2 = card2[0], card2[1]
        
        val1, val2 = rank_values[rank1], rank_values[rank2]
        high_card, low_card = max(val1, val2), min(val1, val2)
        is_suited = (suit1 == suit2)
        is_pair = (val1 == val2)
        
        # 顶级手牌组合 (AA, KK, QQ, JJ, AKs, AQs, AJs, AKo)
        if is_pair and high_card >= 11:  # JJ+
            return 0.95
        if high_card == 14 and low_card >= 12:  # AK, AQ
            return 0.9 if is_suited else 0.85
        if high_card == 14 and low_card == 11:  # AJ
            return 0.8 if is_suited else 0.75
        
        # 高级手牌 (TT, 99, ATs, A9s, KQs, KJs, KTs, KQ, KJ)
        if is_pair and high_card >= 9:  # 99, TT
            return 0.8
        if high_card == 14 and low_card >= 9:  # A9+
            return 0.75 if is_suited else 0.65
        if high_card == 13 and low_card >= 11:  # KQ, KJ
            return 0.7 if is_suited else 0.6
        if high_card == 13 and low_card == 10:  # KT
            return 0.65 if is_suited else 0.5
        
        # 中级手牌 (88, 77, 66, QJs, QTs, JTs, Q9s, J9s, T9s, 98s)
        if is_pair and high_card >= 6:  # 66+
            return 0.6
        if is_suited:
            if high_card == 12 and low_card >= 9:  # QJ, QT, Q9
                return 0.6
            if high_card == 11 and low_card >= 9:  # JT, J9
                return 0.55
            if high_card == 10 and low_card >= 8:  # T9, T8
                return 0.5
            if high_card == 9 and low_card == 8:  # 98
                return 0.45
        
        # 投机手牌 (同花连张, 小对子)
        if is_pair and high_card >= 2:  # 22+
            return 0.4
        if is_suited and high_card - low_card <= 4:  # 同花连张
            return 0.35
        if high_card >= 10 and low_card >= 8:  # 高牌连张
            return 0.3
        
        # 垃圾牌
        return 0.15

    def _estimate_strength(self, hole_card, community_cards):
        """结合preflop评估和postflop HandEvaluator"""
        if not community_cards:
            return self._preflop_hand_strength(hole_card)
        else:
            # Postflop使用HandEvaluator，但调整范围
            engine_strength = HandEvaluator.eval_hand(hole_card, community_cards)
            # HandEvaluator返回0-1，我们稍微调整一下分布
            return min(0.95, engine_strength + 0.1)

    def _calculate_pot_odds(self, valid_actions, round_state):
        """计算底池赔率"""
        call_amount = valid_actions[1]["amount"]
        pot_size = round_state["pot"]["main"]["amount"]
        if call_amount == 0:
            return 0
        return call_amount / (pot_size + call_amount)

    def _should_bluff(self, strength, round_state):
        """决定是否bluff"""
        street = round_state["street"]
        pot_size = round_state["pot"]["main"]["amount"]
        
        # 只在特定情况下bluff
        if street in ["turn", "river"] and pot_size > 100:
            # 5%概率在后期阶段bluff
            return random.random() < 0.05
        return False

    def declare_action(self, valid_actions, hole_card, round_state):
        street = round_state["street"]
        fold_act, call_act, raise_act = valid_actions
        call_amt = call_act["amount"]
        rmin, rmax = raise_act["amount"]["min"], raise_act["amount"]["max"]
        
        # 获取手牌强度
        strength = self._estimate_strength(hole_card, round_state["community_card"])
        self.last_bucket = strength
        
        # 计算底池赔率
        pot_odds = self._calculate_pot_odds(valid_actions, round_state)
        
        # 动态阈值调整
        if street == "preflop":
            # Preflop更积极一些
            raise_threshold = 0.7
            call_threshold = 0.3
        else:
            # Postflop基于底池赔率
            raise_threshold = 0.8
            call_threshold = max(0.25, pot_odds * 2)  # 至少要有底池赔率的2倍胜率
        
        # 决策逻辑
        if strength >= raise_threshold:
            # 强牌：raise
            if street == "preflop":
                raise_amount = min(rmax, rmin * 3)  # 3倍最小raise
            else:
                raise_amount = min(rmax, round_state["pot"]["main"]["amount"] // 2)  # 半个底池
            return "raise", max(rmin, raise_amount)
        
        elif strength >= call_threshold:
            # 中等牌：大部分时候call，偶尔raise
            if random.random() < 0.1 and rmin <= call_amt * 2:  # 10%概率小raise
                return "raise", rmin
            else:
                return "call", call_amt
        
        elif self._should_bluff(strength, round_state):
            # 偶尔bluff
            return "raise", rmin
        
        else:
            # 弱牌：fold
            return "fold", 0

    def receive_game_start_message(self, game_info):
        self.opponent_actions = []
        self.round_count = 0

    def receive_round_start_message(self, round_count, hole_card, seats):
        self.round_count = round_count

    def receive_street_start_message(self, street, round_state):
        pass

    def receive_game_update_message(self, action, round_state):
        # 记录对手行为
        if action['player_uuid'] != self.uuid:
            self.opponent_actions.append({
                'action': action['action'],
                'amount': action.get('amount', 0),
                'street': round_state['street']
            })

    def receive_round_result_message(self, winners, hand_info, round_state):
        pass


def setup_ai(baseline_index=0):
    return MyAgent(baseline_index)