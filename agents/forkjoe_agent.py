import random
import numpy as np
from collections import Counter
from game.players import BasePokerPlayer
from game.engine.hand_evaluator_20bits import HandEvaluator
from game.engine.card import Card
import game.visualize_utils as U


class DebugPokerAgent(BasePokerPlayer):
    """
    調試版撲克AI - 超級激進版本
    目標：確保AI不會一直棄牌
    """
    print('AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA')
    def __init__(self):
        self.simulation_rounds = 800
        self.enable_logging = True
        self.all_suits = ['C', 'D', 'H', 'S']
        self.all_ranks = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
        self.complete_deck = self._build_complete_deck()
        
        # 激進設定
        self.min_preflop_strength = 0.01  # 幾乎不棄牌
        self.aggressive_mode = True

    def _build_complete_deck(self):
        """建立完整牌組"""
        return [Card.from_str(suit + rank) 
                for suit in self.all_suits 
                for rank in self.all_ranks]

    def declare_action(self, valid_actions, hole_card, round_state):
        """主要決策入口 - 超激進版本"""
        try:
            if self.enable_logging:
                print(f"\n🎯 === 調試AI決策開始 ===")
                print(f"手牌: {hole_card}")
                print(f"有效行動: {[(a['action'], a.get('amount', 'N/A')) for a in valid_actions]}")
            
            current_street = round_state.get("street", "preflop")
            pot_size = round_state.get("pot", {}).get("main", {}).get("amount", 0)
            call_amount = valid_actions[1]["amount"]
            
            # 計算基本牌力
            hand_strength = self._quick_hand_eval(hole_card)
            
            if self.enable_logging:
                print(f"街道: {current_street}, 底池: {pot_size}, 跟注: {call_amount}")
                print(f"快速牌力評估: {hand_strength:.3f}")
            
            # 🔥 超激進策略：幾乎永不棄牌
            
            # 1. 免費看牌必定跟注
            if call_amount == 0:
                if self.enable_logging:
                    print("✅ 免費看牌 -> 跟注")
                    print('AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA')
                return valid_actions[1]["action"], call_amount
            
            # 2. 只有最爛的牌且面對大注才棄牌
            if current_street == "preflop":
                if hand_strength < 0.05 and call_amount > pot_size:
                    if self.enable_logging:
                        print("❌ 極弱牌面對大注 -> 棄牌")
                    return valid_actions[0]["action"], valid_actions[0]["amount"]
            
            # 3. 嘗試加注（如果可以）
            if len(valid_actions) > 2 and valid_actions[2]["amount"]["min"] != -1:
                raise_action = valid_actions[2]
                
                # 激進加注條件
                if (hand_strength > 0.3 or  # 中等牌力
                    random.random() < 0.25):  # 25%詐唬機率
                    
                    min_raise = raise_action["amount"]["min"]
                    max_raise = raise_action["amount"]["max"]
                    
                    if max_raise == -1:  # all-in
                        my_stack = next(s["stack"] for s in round_state["seats"] if s["uuid"] == self.uuid)
                        max_raise = my_stack
                    
                    # 簡單的加注大小
                    if hand_strength > 0.6:
                        target_raise = min(pot_size * 1.5, max_raise)
                    else:
                        target_raise = min(pot_size * 0.8, max_raise)
                    
                    target_raise = max(min_raise, int(target_raise))
                    
                    if target_raise >= min_raise:
                        if self.enable_logging:
                            print(f"🚀 加注 {target_raise} (牌力: {hand_strength:.3f})")
                        return raise_action["action"], target_raise
            
            # 4. 計算簡單勝率（如果不是preflop）
            if current_street != "preflop":
                win_prob = self._quick_monte_carlo(hole_card, round_state)
                if self.enable_logging:
                    print(f"蒙地卡羅勝率: {win_prob:.3f}")
            else:
                win_prob = hand_strength
            
            # 5. 超寬鬆的跟注條件
            pot_odds = call_amount / (pot_size + call_amount) if (pot_size + call_amount) > 0 else 0
            
            # 幾乎任何情況都跟注
            should_call = (
                win_prob > 0.15 or  # 勝率超過15%
                call_amount <= pot_size * 0.5 or  # 小注
                pot_odds < 0.4  # 底池賠率不錯
            )
            
            if should_call:
                if self.enable_logging:
                    print(f"✅ 跟注 (勝率: {win_prob:.3f}, 底池賠率: {pot_odds:.3f})")
                return valid_actions[1]["action"], call_amount
            else:
                if self.enable_logging:
                    print(f"❌ 棄牌 (勝率: {win_prob:.3f}, 底池賠率: {pot_odds:.3f})")
                return valid_actions[0]["action"], valid_actions[0]["amount"]
            
        except Exception as error:
            if self.enable_logging:
                print(f"🚨 決策錯誤: {error}")
                import traceback
                traceback.print_exc()
            # 錯誤時直接跟注
            return valid_actions[1]["action"], valid_actions[1]["amount"]

    def _quick_hand_eval(self, hole_cards):
        """快速起手牌評估"""
        try:
            card1, card2 = hole_cards
            rank1, suit1 = card1[1], card1[0]
            rank2, suit2 = card2[1], card2[0]
            
            # 簡化的牌力對照
            rank_values = {
                'A': 14, 'K': 13, 'Q': 12, 'J': 11, 'T': 10,
                '9': 9, '8': 8, '7': 7, '6': 6, '5': 5, '4': 4, '3': 3, '2': 2
            }
            
            val1, val2 = rank_values[rank1], rank_values[rank2]
            high_card, low_card = max(val1, val2), min(val1, val2)
            
            # 基礎分數（0-1）
            base_score = (high_card + low_card) / 28.0
            
            # 對子大幅加分
            if rank1 == rank2:
                pair_bonus = 0.4 + (high_card - 2) * 0.03
                base_score += pair_bonus
            
            # 同花加分
            if suit1 == suit2:
                base_score += 0.2
            
            # 連牌加分
            gap = abs(val1 - val2)
            if gap <= 4 and rank1 != rank2:
                base_score += (5 - gap) * 0.05
            
            # 高牌組合加分
            if high_card >= 11:  # J以上
                base_score += 0.1
            
            result = min(base_score, 1.0)
            
            if self.enable_logging:
                print(f"牌力詳細: {card1}{card2} -> 基礎:{(high_card + low_card) / 28.0:.3f}, 最終:{result:.3f}")
                if rank1 == rank2:
                    print(f"  對子加分!")
                if suit1 == suit2:
                    print(f"  同花加分!")
                if gap <= 4 and rank1 != rank2:
                    print(f"  連牌加分!")
            
            return result
            
        except Exception as e:
            if self.enable_logging:
                print(f"牌力評估錯誤: {e}")
            return 0.5  # 錯誤時返回中性值

    def _quick_monte_carlo(self, hole_cards, round_state):
        """快速蒙地卡羅模擬"""
        try:
            community_cards = [Card.from_str(c) for c in round_state.get("community_card", [])]
            my_hand = [Card.from_str(c) for c in hole_cards]
            
            active_players = sum(1 for s in round_state["seats"] if s["state"] != "folded")
            sim_count = 300  # 快速模擬
            
            win_count = 0
            used_cards = my_hand + community_cards
            available_deck = [c for c in self.complete_deck if c not in used_cards]
            
            cards_needed_board = 5 - len(community_cards)
            cards_needed_opponents = 2 * (active_players - 1)
            
            for _ in range(sim_count):
                if len(available_deck) < cards_needed_board + cards_needed_opponents:
                    break
                    
                sampled_cards = random.sample(available_deck, cards_needed_board + cards_needed_opponents)
                complete_board = community_cards + sampled_cards[:cards_needed_board]
                
                # 分配對手牌
                opponent_hands = []
                start_idx = cards_needed_board
                for i in range(active_players - 1):
                    opp_hand = sampled_cards[start_idx + i*2:start_idx + (i+1)*2]
                    opponent_hands.append(opp_hand)
                
                # 計算牌力
                my_score = HandEvaluator.eval_hand(my_hand, complete_board)
                if opponent_hands:
                    opponent_scores = [HandEvaluator.eval_hand(hand, complete_board) for hand in opponent_hands]
                    max_opponent_score = max(opponent_scores)
                    
                    if my_score >= max_opponent_score:  # 包含平手
                        win_count += 1
                else:
                    win_count += 1  # 沒有對手就算贏
            
            return win_count / sim_count if sim_count > 0 else 0.5
            
        except Exception as e:
            if self.enable_logging:
                print(f"蒙地卡羅錯誤: {e}")
            return 0.5

    # 空的回調函數
    def receive_game_start_message(self, game_info):
        if self.enable_logging:
            print("🎮 遊戲開始!")
    
    def receive_round_start_message(self, round_count, hole_card, seats):
        if self.enable_logging:
            print(f"🎲 第{round_count}輪開始，手牌: {hole_card}")
    
    def receive_street_start_message(self, street, round_state):
        if self.enable_logging:
            print(f"🛣️ {street} 階段開始")
    
    def receive_game_update_message(self, new_action, round_state):
        pass
    
    def receive_round_result_message(self, winners, hand_info, round_state):
        if self.enable_logging:
            print(f"🏆 輪次結果: {winners}")


def setup_ai():
    """設定AI的入口函數"""
    return DebugPokerAgent()

#122