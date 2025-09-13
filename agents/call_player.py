from game.players import BasePokerPlayer


class CallPlayer(BasePokerPlayer):
    """一個簡單的只會 call 的玩家"""
    def __init__(self):
        super().__init__()  # 調用父類的初始化方法
        self.name = "call_player"
    
    def declare_action(self, valid_actions, hole_card, round_state):
        """總是選擇 call 或 fold"""
        # 尋找 call 動作
        for action in valid_actions:
            if action['action'] == 'call':
                return action['action'], action['amount']
        
        # 如果沒有 call 選項，選擇 fold
        return valid_actions[0]['action'], valid_actions[0]['amount']
    
    def step(self, state):
        """在每個回合只選擇 call"""
        legal_actions = state['legal_actions']
        if Action.CALL in legal_actions:
            return Action.CALL
        elif Action.CHECK in legal_actions:
            return Action.CHECK
        else:
            # 如果沒有 call 或 check，選擇最小的合法動作
            return min(legal_actions)
    
    def eval_step(self, state):
        """評估步驟，與 step 相同"""
        action = self.step(state)
        return action, {}
    
    def receive_game_start_message(self, game_info):
        pass
    
    def receive_round_start_message(self, round_count, hole_card, seats):
        pass
    
    def receive_street_start_message(self, street, round_state):
        pass
    
    def receive_game_update_message(self, action, round_state):
        pass
    
    def receive_round_result_message(self, winners, hand_info, round_state):
        pass

def setup_ai():
    """返回一個 CallPlayer 實例"""
    return CallPlayer()
