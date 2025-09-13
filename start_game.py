from game.game import setup_config, start_poker
from agents.mcts_agent import MCTSAgent, setup_ai as setup_mcts
from joe_agent import setup_ai as setup_joe
from forkjoe_agent import setup_ai as setup_forkjoe
import json
import sys
# from agents.agent import MyAgent, setup_ai as setup_baseline # 移除 MyAgent 的導入

# 導入所有 baseline
try:
    from baseline0 import setup_ai as baseline0_ai
    from baseline1 import setup_ai as baseline1_ai
    from baseline2 import setup_ai as baseline2_ai
    from baseline3 import setup_ai as baseline3_ai
    from baseline4 import setup_ai as baseline4_ai
    from baseline5 import setup_ai as baseline5_ai
    from baseline6 import setup_ai as baseline6_ai
    from baseline7 import setup_ai as baseline7_ai
    BASELINE_SETUPS = {
        0: (baseline0_ai, "Baseline 0"),
        1: (baseline1_ai, "Baseline 1"),
        2: (baseline2_ai, "Baseline 2"),
        3: (baseline3_ai, "Baseline 3"),
        4: (baseline4_ai, "Baseline 4"),
        5: (baseline5_ai, "Baseline 5"),
        6: (baseline6_ai, "Baseline 6"),
        7: (baseline7_ai, "Baseline 7"),
    }
    BASELINE_AVAILABLE = True
except ImportError as e:
    print(f"警告: 無法載入 baseline 模組: {e}")
    print("請確保 baseline*.so 檔案與當前 Python 版本相容")
    print(f"當前 Python 版本: {sys.version}")
    BASELINE_AVAILABLE = False

def main():
    # 定義 MCTS 的索引 (這裡 MCTS 是 p1)
    mcts_name = "MCTS Agent"

    # 定義對戰次數
    num_games = 10  # 每種 baseline 跑 10 局

    # 定義一個字典來存儲每個 Baseline 的勝率
    win_rates = {}
    total_mcts_wins = 0
    total_games = 0

    print("\n開始 MCTS vs 所有 Baselines 的對戰測試...")
    print("=" * 60)

    if not BASELINE_AVAILABLE:
        print("錯誤: Baseline 模組無法載入，無法進行測試")
        return

    # 對每個 Baseline 進行對戰
    for baseline_index in range(8):
        baseline_setup_func, baseline_display_name = BASELINE_SETUPS[baseline_index]
        
        mcts_wins = 0
        baseline_wins = 0

        print(f"\n對戰 {baseline_display_name}")
        print("-" * 40)

        # 進行 num_games 次對戰
        for i in range(num_games):
            print(f"\n遊戲 {i+1}/{num_games}")
            
            # 創建遊戲配置
            config = setup_config(max_round=20, initial_stack=1000, small_blind_amount=5)

            # 註冊 MCTS 和 Baseline
            config.register_player(name="p1", algorithm=setup_forkjoe())  # MCTS Agent
            config.register_player(name="p2", algorithm=baseline_setup_func())  # 助教的 Baseline

            # 開始遊戲，設置 verbose=2 以顯示所有回合的詳細信息
            result = start_poker(config, verbose=2)

            # 檢查 MCTS 是否贏了 (p1 是 MCTS, p2 是 Baseline)
            mcts_stack = result["players"][0]["stack"]
            baseline_stack = result["players"][1]["stack"]
            
            print(f"MCTS 最終籌碼: {mcts_stack}")
            print(f"{baseline_display_name} 最終籌碼: {baseline_stack}")

            if mcts_stack > baseline_stack:
                print("MCTS 贏了這局!")
                mcts_wins += 1
            elif mcts_stack < baseline_stack:
                print(f"{baseline_display_name} 贏了這局!")
                baseline_wins += 1
            else:
                print("平局!")
            
            total_games += 1 # 統計總局數

        # 計算並存儲勝率
        mcts_win_rate = (mcts_wins / num_games) * 100
        baseline_win_rate = (baseline_wins / num_games) * 100
        
        win_rates[baseline_display_name] = {
            "mcts_wins": mcts_wins,
            "baseline_wins": baseline_wins,
            "mcts_win_rate": mcts_win_rate,
            "baseline_win_rate": baseline_win_rate
        }

        print(f"\n{baseline_display_name} 對戰結果:")
        print(f"MCTS 勝: {mcts_wins}, {baseline_display_name} 勝: {baseline_wins}")
        print(f"MCTS 勝率: {mcts_win_rate:.2f}%, {baseline_display_name} 勝率: {baseline_win_rate:.2f}%")

    # 打印總體對戰結果總覽
    print("\n============================================================")
    print("對戰結果總覽")
    print("============================================================")
    print("對手\t\tMCTS勝\t對手勝\tMCTS勝率\t對手勝率")
    print("------------------------------------------------------------")

    for baseline_name, result in win_rates.items():
        print(f"{baseline_name:<12}\t{result['mcts_wins']}\t{result['baseline_wins']}\t{result['mcts_win_rate']:.2f}%\t{result['baseline_win_rate']:.2f}%")

    # 計算總體勝率
    overall_mcts_wins = sum(r['mcts_wins'] for r in win_rates.values())
    overall_baseline_wins = sum(r['baseline_wins'] for r in win_rates.values())
    
    overall_win_rate = (overall_mcts_wins / total_games) * 100 if total_games > 0 else 0
    overall_baseline_win_rate = (overall_baseline_wins / total_games) * 100 if total_games > 0 else 0

    print("------------------------------------------------------------")
    print(f"總計\t\t{overall_mcts_wins}\t{overall_baseline_wins}\t{overall_win_rate:.2f}%\t{overall_baseline_win_rate:.2f}%")
    print("\n詳細結果已儲存至 'mcts_vs_baselines_results.json'")

    # 儲存詳細結果到 JSON 檔案
    with open('mcts_vs_baselines_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'summary': {
                'total_mcts_wins': overall_mcts_wins,
                'total_baseline_wins': overall_baseline_wins,
                'total_games': total_games,
                'overall_mcts_win_rate': overall_win_rate,
                'overall_baseline_win_rate': overall_baseline_win_rate,
            },
            'detailed_results': win_rates
        }, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()