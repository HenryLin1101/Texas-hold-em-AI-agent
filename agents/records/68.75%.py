import random
import numpy as np
from collections import Counter, defaultdict
from game.players import BasePokerPlayer
from game.engine.hand_evaluator_20bits import HandEvaluator
from game.engine.card import Card
import game.visualize_utils as U


class AdvancedPokerAgent(BasePokerPlayer):
    """
    改良版德州撲克AI Agent
    特色：
    1. 改良的起手牌評估系統
    2. 動態對手建模
    3. 位置感知策略
    4. 改良的蒙地卡羅模擬
    5. 進階詐唬決策
    """
    
    def __init__(self):
        # 基本設定
        self.simulation_rounds = 1200
        self.enable_logging = True
        
        # 牌組相關
        self.all_suits = ['C', 'D', 'H', 'S']
        self.all_ranks = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
        self.complete_deck = self._build_complete_deck()
        
        # 對手行為追蹤
        self.opponent_data_model = defaultdict(lambda: defaultdict(lambda: {'folds': 0, 'calls': 0, 'raises': 0, 'total_actions': 0})) # 更詳細的對手數據模型
        self.tracked_pot_history = []
        self.CARD_SUITS = 'CDHS'
        self.CARD_RANKS = '23456789TJQKA'
        self.FULL_DECK = [Card.from_str(s + r) for s in self.CARD_SUITS for r in self.CARD_RANKS]
        
        # 位置權重
        self.position_weights = {
            'early': 0.8,
            'middle': 1.0,
            'late': 1.3,
            'button': 1.5
        }

    def _build_complete_deck(self):
        """建立完整牌組"""
        return [Card.from_str(suit + rank) 
                for suit in self.all_suits 
                for rank in self.all_ranks]

    def declare_action(self, valid_actions, hole_card, round_state):
        """主要決策入口"""
        try:
            current_street = round_state.get("street", "preflop")
            pot_size = round_state.get("pot", {}).get("main", {}).get("amount", 0)
            call_amount = valid_actions[1]["amount"]
            
            # 計算起手牌強度
            hand_strength = self._evaluate_starting_hand(hole_card, current_street)
            
            # 調整極弱牌門檻 - 降低棄牌門檻
            if current_street == "preflop" and hand_strength < 0.08:  # 只有極極弱牌才棄牌
                if call_amount == 0:  # 免費看牌
                    return valid_actions[1]["action"], call_amount
                if call_amount > pot_size * 0.5:  # 只有在大注時才棄牌
                    return valid_actions[0]["action"], valid_actions[0]["amount"]
            
            # 計算勝率
            win_probability = self._calculate_win_probability(hole_card, round_state)
            
            # 獲取位置資訊
            position_factor = self._get_position_factor(round_state)
            
            # 計算玩家和對手籌碼差異，影響激進度
            my_current_stack = next((s["stack"] for s in round_state["seats"] if s["uuid"] == self.uuid), 0)
            other_active_players = [s for s in round_state["seats"] if s["uuid"] != self.uuid and s["state"] != "folded"]
            max_opponent_stack = max(s["stack"] for s in other_active_players) if other_active_players else 0
            stack_difference = my_current_stack - max_opponent_stack

            # 動態調整激進度乘數、詐唬概率和跟注邊界
            aggression_multiplier = 1.0
            bluff_rate = self.BLUFF_PROBABILITY
            call_decision_margin = self.CALL_MARGIN_THRESHOLD

            # 獲取當前活躍對手（如果只有一個對手）的行為數據
            current_opponent_uuid = None
            if len(other_active_players) == 1:
                current_opponent_uuid = other_active_players[0]["uuid"]
            
            opp_aggression = self.opponent_data_model.get(current_opponent_uuid, {}).get("aggression_rate", 0.5) # 默認值 0.5
            opp_fold_rate = self.opponent_data_model.get(current_opponent_uuid, {}).get("fold_rate", 0.5) # 默認值 0.5

            # 根據籌碼差異調整基礎參數
            if stack_difference < -400:  # 嚴重籌碼劣勢
                aggression_multiplier = 1.6 
                bluff_rate = self.BLUFF_PROBABILITY * 1.5 
                call_decision_margin = self.CALL_MARGIN_THRESHOLD * 2 
            elif stack_difference < -150: # 中等籌碼劣勢
                aggression_multiplier = 1.2
                bluff_rate = self.BLUFF_PROBABILITY * 1.2
                call_decision_margin = self.CALL_MARGIN_THRESHOLD * 1.5
            elif stack_difference > 150:  # 中等籌碼優勢
                aggression_multiplier = 0.9 
                bluff_rate = self.BLUFF_PROBABILITY * 0.5
                call_decision_margin = self.CALL_MARGIN_THRESHOLD * 0.5
            elif stack_difference > 400:  # 巨大籌碼優勢
                aggression_multiplier = 0.7 
                bluff_rate = self.BLUFF_PROBABILITY * 0.2
                call_decision_margin = self.CALL_MARGIN_THRESHOLD * 0.2

            # 根據對手激進度進一步調整參數
            if opp_aggression > 0.6: # 如果對手很激進，我們相對保守或更傾向於反擊
                aggression_multiplier *= 0.8 # 自己更保守
                bluff_rate *= 0.7 # 減少詐唬，激進對手不易被詐唬
                call_decision_margin += 0.01 # 略微收緊跟注，避免被動跟注
            elif opp_aggression < 0.3: # 如果對手很被動，我們可以更激進
                aggression_multiplier *= 1.2 # 自己更激進
                bluff_rate *= 1.3 # 增加詐唬，被動對手可能更容易棄牌
                call_decision_margin -= 0.01 # 略微放寬跟注

            # 根據對手棄牌率進一步調整參數
            if opp_fold_rate > 0.6: # 如果對手容易棄牌，可以更多詐唬和價值下注
                bluff_rate *= 1.5 # 更多詐唬機會
                aggression_multiplier *= 1.1 # 總體更激進，因為有更多機會讓對手棄牌
                call_decision_margin -= 0.01 # 更容易跟注，對手可能虛弱
            elif opp_fold_rate < 0.3: # 如果對手不易棄牌，則更保守
                bluff_rate *= 0.5 # 減少詐唬
                aggression_multiplier *= 0.9 # 更保守
                call_decision_margin += 0.01 # 更嚴格跟注，避免持續投入

            # 調整後的勝率（考慮激進度）
            adjusted_win_probability = win_probability * aggression_multiplier
            
            # 計算底池賠率
            pot_odds = call_amount / (pot_size + call_amount) if (pot_size + call_amount) > 0 else 0
            
            # 獲取位置資訊
            position_factor = self._get_position_factor(round_state)
            
            # 做出決策
            action, amount = self._make_strategic_decision(
                valid_actions, adjusted_win_probability, pot_size, 
                call_amount, round_state, position_factor
            )
            
            # 記錄資訊
            if self.enable_logging:
                self._log_decision_info(current_street, hole_card, hand_strength, 
                                      adjusted_win_probability, action, amount, call_amount, pot_size)
            
            return action, amount
            
        except Exception as error:
            if self.enable_logging:
                print(f"決策錯誤: {error}")
            return valid_actions[1]["action"], call_amount  # 錯誤時選擇跟注而非棄牌

    def _evaluate_starting_hand(self, hole_cards, street):
        """改良的起手牌評估系統"""
        if street != "preflop":
            return 0.5  # 非preflop階段返回中性值
        
        card1, card2 = hole_cards
        rank1, suit1 = card1[1], card1[0]
        rank2, suit2 = card2[1], card2[0]
        
        # 改良的牌力對照表
        rank_values = {
            'A': 14, 'K': 13, 'Q': 12, 'J': 11, 'T': 10,
            '9': 9, '8': 8, '7': 7, '6': 6, '5': 5, '4': 4, '3': 3, '2': 2
        }
        
        val1, val2 = rank_values[rank1], rank_values[rank2]
        high_card, low_card = max(val1, val2), min(val1, val2)
        
        # 基礎分數
        base_score = (high_card + low_card) / 28.0
        
        # 對子加分
        if rank1 == rank2:
            pair_bonus = 0.3 + (high_card - 2) * 0.02
            base_score += pair_bonus
        
        # 同花加分
        if suit1 == suit2:
            suited_bonus = 0.15
            base_score += suited_bonus
        
        # 連牌加分
        gap = abs(val1 - val2)
        if gap <= 4 and not (rank1 == rank2):  # 非對子的連牌
            connectivity_bonus = (5 - gap) * 0.03
            base_score += connectivity_bonus
        
        # 特殊組合加分（如A-5同花）
        if {rank1, rank2} == {'A', '5'} and suit1 == suit2:
            base_score += 0.1
        
        return min(base_score, 1.0)

    def _calculate_win_probability(self, hole_cards, round_state):
        """改良的蒙地卡羅勝率計算"""
        current_street = round_state.get("street", "preflop")
        community_cards = [Card.from_str(c) for c in round_state.get("community_card", [])]
        my_hand = [Card.from_str(c) for c in hole_cards]
        
        # 根據階段調整模擬次數
        street_simulations = {
            "preflop": self.simulation_rounds // 2,
            "flop": self.simulation_rounds,
            "turn": self.simulation_rounds * 2,
            "river": self.simulation_rounds * 3
        }
        
        sim_count = street_simulations.get(current_street, self.simulation_rounds)
        active_players = self._count_active_players(round_state)
        
        win_count = tie_count = 0
        used_cards = my_hand + community_cards
        available_deck = [c for c in self.complete_deck if c not in used_cards]
        
        cards_needed_board = 5 - len(community_cards)
        cards_needed_opponents = 2 * (active_players - 1)
        
        for _ in range(sim_count):
            # 隨機抽取所需牌張
            sampled_cards = random.sample(available_deck, 
                                        cards_needed_board + cards_needed_opponents)
            
            # 完成公共牌
            complete_board = community_cards + sampled_cards[:cards_needed_board]
            
            # 分配對手牌
            opponent_hands = []
            start_idx = cards_needed_board
            for i in range(active_players - 1):
                opp_hand = sampled_cards[start_idx + i*2:start_idx + (i+1)*2]
                opponent_hands.append(opp_hand)
            
            # 計算牌力
            my_score = HandEvaluator.eval_hand(my_hand, complete_board)
            opponent_scores = [HandEvaluator.eval_hand(hand, complete_board) 
                             for hand in opponent_hands]
            
            max_opponent_score = max(opponent_scores) if opponent_scores else 0
            
            if my_score > max_opponent_score:
                win_count += 1
            elif my_score == max_opponent_score:
                tie_count += 1
        
        return (win_count + tie_count * 0.5) / sim_count if sim_count > 0 else 0.0

    def _count_active_players(self, round_state):
        """計算仍在遊戲中的玩家數量"""
        return sum(1 for seat in round_state["seats"] if seat["state"] != "folded")

    def _get_position_factor(self, round_state):
        """計算位置因子"""
        try:
            my_position = None
            total_players = len(round_state["seats"])
            
            for i, seat in enumerate(round_state["seats"]):
                if seat["uuid"] == self.uuid:
                    my_position = i
                    break
            
            if my_position is None:
                return 1.0
            
            # 簡化的位置分類
            if my_position <= total_players // 3:
                return self.position_weights['early']
            elif my_position <= 2 * total_players // 3:
                return self.position_weights['middle']
            elif my_position == total_players - 1:
                return self.position_weights['button']
            else:
                return self.position_weights['late']
                
        except:
            return 1.0

    def _make_strategic_decision(self, valid_actions, win_prob, pot_size, 
                               call_amount, round_state, position_factor):
        """改良的策略決策系統"""
        fold_action, call_action = valid_actions[:2]
        raise_action = valid_actions[2] if len(valid_actions) > 2 else None
        can_raise = raise_action and raise_action["amount"]["min"] != -1
        
        # 計算底池賠率
        pot_odds = call_amount / (pot_size + call_amount) if (pot_size + call_amount) > 0 else 0
        
        # 考慮位置的調整勝率
        adjusted_win_prob = win_prob * position_factor
        
        # 計算籌碼差異影響
        stack_factor = self._calculate_stack_pressure(round_state)
        
        # 免費看牌必定跟注
        if call_amount == 0:
            return call_action["action"], call_amount
        
        # 詐唬機率計算
        bluff_probability = self._calculate_bluff_probability(round_state, stack_factor)
        
        # 嘗試詐唬
        if can_raise and random.random() < bluff_probability:
            bluff_amount = self._calculate_bluff_size(raise_action, pot_size, stack_factor)
            if bluff_amount:
                return raise_action["action"], bluff_amount
        
        # 強牌加注 - 降低門檻
        if can_raise and adjusted_win_prob > 0.55:  # 從0.65降至0.55
            raise_amount = self._calculate_value_bet_size(
                raise_action, win_prob, pot_size, round_state, stack_factor
            )
            if raise_amount:
                return raise_action["action"], raise_amount
        
        # 期望值決策 - 更寬鬆的跟注條件
        expected_value = adjusted_win_prob * (pot_size + call_amount) - (1 - adjusted_win_prob) * call_amount
        
        # 大幅降低決策閾值，讓AI更傾向跟注
        decision_threshold = self._calculate_decision_threshold(stack_factor, position_factor)
        decision_threshold -= 0.10  # 大幅降低閾值
        
        # 更寬鬆的跟注條件
        if expected_value > -call_amount * 0.3 or (adjusted_win_prob - pot_odds) > decision_threshold:
            return call_action["action"], call_amount
        
        # 小注時傾向跟注
        if call_amount <= pot_size * 0.3 and adjusted_win_prob > 0.25:
            return call_action["action"], call_amount
        
        return fold_action["action"], fold_action["amount"]

    def _calculate_stack_pressure(self, round_state):
        """計算籌碼壓力因子"""
        try:
            my_stack = next(s["stack"] for s in round_state["seats"] if s["uuid"] == self.uuid)
            opponent_stacks = [s["stack"] for s in round_state["seats"] 
                             if s["uuid"] != self.uuid and s["state"] != "folded"]
            
            if not opponent_stacks:
                return 1.0
            
            avg_opponent_stack = sum(opponent_stacks) / len(opponent_stacks)
            stack_ratio = my_stack / avg_opponent_stack if avg_opponent_stack > 0 else 1.0
            
            # 轉換為壓力因子
            if stack_ratio < 0.5:
                return 1.8  # 高壓力，更激進
            elif stack_ratio < 0.8:
                return 1.4
            elif stack_ratio < 1.2:
                return 1.0
            elif stack_ratio < 2.0:
                return 0.8
            else:
                return 0.6  # 低壓力，更保守
                
        except:
            return 1.0

    def _calculate_bluff_probability(self, round_state, stack_factor):
        """計算詐唬機率 - 提高詐唬頻率"""
        street = round_state.get("street", "preflop")
        
        base_bluff_rates = {
            "preflop": 0.12,  # 從0.05提高到0.12
            "flop": 0.15,     # 從0.08提高到0.15
            "turn": 0.18,     # 從0.12提高到0.18
            "river": 0.22     # 從0.15提高到0.22
        }
        
        base_rate = base_bluff_rates.get(street, 0.12)
        
        # 根據籌碼壓力調整
        if stack_factor > 1.5:
            base_rate *= 1.8  # 更激進的詐唬
        elif stack_factor > 1.2:
            base_rate *= 1.4
        elif stack_factor < 0.8:
            base_rate *= 0.9  # 稍微降低但不太多
        
        return min(base_rate, 0.35)  # 提高上限

    def _calculate_bluff_size(self, raise_action, pot_size, stack_factor):
        """計算詐唬大小"""
        min_raise, max_raise = raise_action["amount"]["min"], raise_action["amount"]["max"]
        
        if max_raise == -1:  # 無上限設為all-in
            max_raise = 999999
        
        # 詐唬大小策略
        target_size = pot_size * (0.6 + 0.2 * stack_factor)
        target_size = max(min_raise, min(target_size, max_raise))
        
        return int(target_size) if target_size >= min_raise else None

    def _calculate_value_bet_size(self, raise_action, win_prob, pot_size, round_state, stack_factor):
        """計算價值注大小"""
        min_raise, max_raise = raise_action["amount"]["min"], raise_action["amount"]["max"]
        
        if max_raise == -1:
            max_raise = 999999
        
        street = round_state.get("street", "preflop")
        big_blind = round_state.get("table", {}).get("big_blind", 10)
        
        if street == "preflop":
            # Preflop sizing
            if win_prob >= 0.85:
                target = 4.5 * big_blind
            elif win_prob >= 0.75:
                target = 3.5 * big_blind
            else:
                target = 2.8 * big_blind
        else:
            # Postflop sizing
            if win_prob >= 0.80:
                target = pot_size * 1.2
            elif win_prob >= 0.70:
                target = pot_size * 0.8
            else:
                target = pot_size * 0.6
        
        # 應用籌碼因子
        target *= stack_factor
        
        target = max(min_raise, min(int(target), max_raise))
        return target if target >= min_raise else None

    def _calculate_decision_threshold(self, stack_factor, position_factor):
        """計算決策閾值 - 調整為更激進"""
        base_threshold = -0.08  # 從-0.02改為-0.08，更寬鬆
        
        # 籌碼壓力調整
        if stack_factor > 1.5:
            base_threshold -= 0.05  # 更激進
        elif stack_factor < 0.8:
            base_threshold += 0.01  # 稍微保守但不太多
        
        # 位置調整
        if position_factor > 1.2:
            base_threshold -= 0.02
        elif position_factor < 0.9:
            base_threshold += 0.01
        
        return base_threshold

    def _log_decision_info(self, street, hole_cards, hand_strength, win_prob, action, amount, call_amount, pot_size):
        """記錄決策資訊"""
        print(f"\n=== 改良版撲克AI決策 ===")
        print(f"階段: {street}")
        print(f"手牌: {hole_cards}")
        print(f"牌力: {hand_strength:.3f}")
        print(f"勝率: {win_prob:.3f}")
        print(f"跟注額: {call_amount}, 底池: {pot_size}")
        print(f"行動: {action} {amount}")
        
        # 額外的決策分析
        if call_amount > 0:
            pot_odds = call_amount / (pot_size + call_amount)
            print(f"底池賠率: {pot_odds:.3f}")
            print(f"勝率 vs 底池賠率: {win_prob:.3f} vs {pot_odds:.3f}")
        
        if action == "fold":
            print("⚠️  棄牌決策 - 檢查是否過於保守")

    # 空的回調函數（保持介面一致）
    def receive_game_start_message(self, game_info):
        pass
    
    def receive_round_start_message(self, round_count, hole_card, seats):
        pass
    
    def receive_street_start_message(self, street, round_state):
        pass
    
    def receive_game_update_message(self, new_action, round_state):
        pass
    
    def receive_round_result_message(self, winners, hand_info, round_state):
        """在每輪結束時更新對手模型"""
        # 獲取所有玩家的 UUID
        all_player_uuids = [s["uuid"] for s in round_state["seats"]]
        
        # 遍歷行動歷史以更新每個對手的模型
        action_histories = round_state.get("action_histories", {})
        for street, street_actions in action_histories.items():
            for action_data in street_actions:
                agent_uuid = action_data["uuid"]
                action_type = action_data["action"]

                # 只更新對手，跳過自己的行動
                if agent_uuid == self.uuid or agent_uuid not in all_player_uuids: # 確保只處理有效的對手
                    continue
                
                # 更新對手的行為統計
                opponent_stats = self.opponent_data_model[agent_uuid]
                opponent_stats[street][action_type] += 1
                opponent_stats[street]["total_actions"] += 1
                
                opponent_stats["total"][action_type] += 1
                opponent_stats["total"]["total_actions"] += 1

                # 計算並更新激進度和棄牌率（可以在這裡實時計算，或在需要時計算）
                total_opp_actions = opponent_stats["total"]["total_actions"]
                if total_opp_actions > 0:
                    opponent_stats["aggression_rate"] = (opponent_stats["total"]["raises"] + opponent_stats["total"]["bets"]) / total_opp_actions
                    opponent_stats["fold_rate"] = opponent_stats["total"]["folds"] / total_opp_actions

        if self.VERBOSE:
            print(f"\n--- Opponent Model Updated ---")
            for opp_uuid, data in self.opponent_data_model.items():
                print(f"Opponent {opp_uuid[:6]}: Aggro={data.get('aggression_rate', 0):.2f}, Fold={data.get('fold_rate', 0):.2f}, Total Actions={data.get('total', {}).get('total_actions', 0)}")
            print(f"------------------------------")


def setup_ai():
    """設定AI的入口函數"""
    return AdvancedPokerAgent()
