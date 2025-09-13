import numpy as np
from game.game import setup_config, start_poker
from agents.mcts_agent import setup_ai as mcts_setup_ai  # 改用 setup_ai 函數
import time
import json
from tqdm import tqdm
import os
from datetime import datetime
import logging
from game.players import BasePokerPlayer  # 添加 BasePokerPlayer 導入

# 設置日誌
def setup_logging():
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"mcts_training_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def setup_ai():
    """返回一個MCTS agent實例"""
    return mcts_setup_ai()  # 使用 mcts_agent.py 中的 setup_ai 函數

def evaluate_agent(agent, opponent_setup, num_games=100):
    """評估agent對抗特定對手的表現"""
    wins = 0
    total_reward = 0
    game_results = []  # 記錄每局遊戲的結果
    
    for game_idx in range(num_games):
        cfg = setup_config(max_round=1, initial_stack=1000, small_blind_amount=5)
        cfg.register_player(name="p1", algorithm=agent)
        cfg.register_player(name="p2", algorithm=opponent_setup())
        
        result = start_poker(cfg, verbose=0)
        final_stack = next(p["stack"] for p in result["players"] if p["name"]=="p1")
        reward = final_stack - 1000
        
        game_results.append({
            "game_idx": game_idx,
            "reward": reward,
            "final_stack": final_stack,
            "actions": result.get("actions", []),
            "community_cards": result.get("community_card", [])
        })
        
        if reward > 0:
            wins += 1
        total_reward += reward
    
    win_rate = wins / num_games
    avg_reward = total_reward / num_games
    return win_rate, avg_reward, game_results

def save_agent(agent, iteration, results_dir):
    """保存agent的狀態"""
    if not isinstance(agent, BasePokerPlayer):
        raise ValueError("agent 必須是 BasePokerPlayer 的實例")
        
    agent_state = {
        "num_simulations": agent.num_simulations,
        "c_puct": agent.c_puct,
        "dirichlet_alpha": agent.dirichlet_alpha,
        "dirichlet_weight": agent.dirichlet_weight,
        "iteration": iteration,
        "timestamp": datetime.now().isoformat()
    }
    
    # 保存agent狀態
    agent_path = os.path.join(results_dir, f"agent_state_{iteration}.json")
    with open(agent_path, "w") as f:
        json.dump(agent_state, f, indent=2)

def load_opponents(logger):
    """動態載入所有可用的對手"""
    opponents = {}
    
    # 定義可用的對手列表（優先使用 call_player）
    available_opponents = [
        ('agents.call_player', 'call_player'),  # 優先使用 call_player
        ('agents.random_player', 'random_player')  # 作為備用
    ]
    
    # 嘗試導入每個對手
    for module_path, opponent_name in available_opponents:
        try:
            # 動態導入模組
            module = __import__(module_path, fromlist=['setup_ai'])
            if hasattr(module, 'setup_ai'):
                opponents[opponent_name] = getattr(module, 'setup_ai')
                logger.info(f"成功導入 {opponent_name}")
            else:
                logger.warning(f"{module_path} 沒有 setup_ai 函數")
        except ImportError as e:
            logger.warning(f"無法導入 {module_path}: {e}")
            if opponent_name == 'call_player':
                logger.warning("請安裝 rlcard 套件: pip install rlcard")
        except Exception as e:
            logger.warning(f"導入 {module_path} 時發生錯誤: {e}")
    
    # 如果沒有找到任何對手，創建一個簡單的跟注對手
    if not opponents:
        logger.warning("沒有找到任何預定義的對手，創建簡單跟注對手")
        
        try:
            from game.players import BasePokerPlayer
        except ImportError:
            logger.error("無法找到 BasePokerPlayer 類，無法創建備用對手")
            return opponents
        
        class SimpleCallAgent(BasePokerPlayer):
            def __init__(self):
                super().__init__()
                self.name = "simple_call"
            
            def declare_action(self, valid_actions, hole_card, round_state):
                # 簡單跟注策略：總是選擇 call 或 fold
                for action in valid_actions:
                    if action['action'] == 'call':
                        return action['action'], action['amount']
                # 如果沒有 call 選項，選擇 fold
                return valid_actions[0]['action'], valid_actions[0]['amount']
            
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
        
        def simple_call_setup():
            return SimpleCallAgent()
        
        opponents['simple_call'] = simple_call_setup
        logger.info("創建了簡單跟注對手")
    
    # 檢查每個對手的可用性
    available_opponents = {}
    for name, setup_func in opponents.items():
        try:
            # 嘗試創建一個對手實例
            opponent = setup_func()
            if isinstance(opponent, BasePokerPlayer):
                available_opponents[name] = setup_func
                logger.info(f"對手 {name} 可用")
            else:
                logger.warning(f"對手 {name} 不是 BasePokerPlayer 的實例")
        except Exception as e:
            logger.warning(f"對手 {name} 初始化失敗: {e}")
    
    if not available_opponents:
        logger.error("沒有可用的對手！")
        return opponents  # 返回原始對手列表，讓訓練循環決定是否繼續
    
    logger.info(f"可用的對手: {list(available_opponents.keys())}")
    return available_opponents

def train_mcts(num_iterations=500, eval_interval=200, save_interval=200):
    """訓練MCTS agent"""
    logger = setup_logging()
    logger.info("開始訓練MCTS agent...")
    
    # 創建保存結果的目錄
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join("results", f"mcts_training_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    
    # 初始化agent
    agent = setup_ai()  # 使用 setup_ai 函數創建 agent
    if not isinstance(agent, BasePokerPlayer):
        raise ValueError("MCTS agent 必須是 BasePokerPlayer 的實例")
    
    # 載入對手
    opponents = load_opponents(logger)
    
    if not opponents:
        raise RuntimeError("沒有可用的對手！請確保至少有一個baseline可用。")
    
    logger.info(f"可用的對手: {list(opponents.keys())}")
    
    # 記錄訓練結果
    results = {
        "iterations": [],
        "win_rates": [],
        "avg_rewards": [],
        "opponents": [],
        "game_results": [],
        "training_time": [],
        "config": {
            "num_iterations": num_iterations,
            "eval_interval": eval_interval,
            "save_interval": save_interval,
            "num_simulations": agent.num_simulations,
            "c_puct": agent.c_puct,
            "dirichlet_alpha": agent.dirichlet_alpha,
            "dirichlet_weight": agent.dirichlet_weight,
            "available_opponents": list(opponents.keys())
        }
    }
    
    # 訓練循環
    start_time = time.time()
    iteration_times = []
    successful_iterations = 0
    
    for iteration in tqdm(range(num_iterations), desc="Training Progress"):
        iter_start_time = time.time()
        
        # 隨機選擇對手
        opponent_name = np.random.choice(list(opponents.keys()))
        opponent_setup = opponents[opponent_name]
        
        # 進行一局遊戲
        try:
            cfg = setup_config(max_round=1, initial_stack=1000, small_blind_amount=5)
            cfg.register_player(name="p1", algorithm=agent)
            cfg.register_player(name="p2", algorithm=opponent_setup())
            
            result = start_poker(cfg, verbose=0)
            game_result = {
                "iteration": iteration,
                "opponent": opponent_name,
                "reward": next(p["stack"] for p in result["players"] if p["name"]=="p1") - 1000,
                "actions": result.get("actions", []),
                "community_cards": result.get("community_card", [])
            }
            results["game_results"].append(game_result)
            successful_iterations += 1
            
            # 記錄迭代時間
            iter_time = time.time() - iter_start_time
            iteration_times.append(iter_time)
            
            # 定期評估
            if (iteration + 1) % eval_interval == 0 and successful_iterations > 0:
                logger.info(f"\n評估第 {iteration + 1} 次迭代...")
                eval_results = {}
                eval_game_results = {}
                
                for opp_name, opp_setup in opponents.items():
                    try:
                        win_rate, avg_reward, game_results = evaluate_agent(agent, opp_setup, num_games=50)
                        eval_results[opp_name] = {
                            "win_rate": win_rate,
                            "avg_reward": avg_reward
                        }
                        eval_game_results[opp_name] = game_results
                        logger.info(f"對抗 {opp_name}: 勝率 = {win_rate:.2f}, 平均獎勵 = {avg_reward:.2f}")
                    except Exception as e:
                        logger.error(f"評估 {opp_name} 時發生錯誤: {e}")
                        continue
                
                # 記錄結果
                results["iterations"].append(iteration + 1)
                results["win_rates"].append(eval_results)
                results["opponents"].append(opponent_name)
                results["training_time"].append(time.time() - start_time)
                
                # 保存評估結果
                eval_path = os.path.join(results_dir, f"eval_results_{iteration+1}.json")
                with open(eval_path, "w") as f:
                    json.dump({
                        "iteration": iteration + 1,
                        "eval_results": eval_results,
                        "game_results": eval_game_results
                    }, f, indent=2)
            
            # 定期保存agent
            if (iteration + 1) % save_interval == 0 and successful_iterations > 0:
                save_agent(agent, iteration + 1, results_dir)
                # 保存完整的訓練結果
                results_path = os.path.join(results_dir, "training_results.json")
                with open(results_path, "w") as f:
                    json.dump(results, f, indent=2)
                logger.info(f"保存第 {iteration + 1} 次迭代的agent狀態")
            
            # 每100次迭代顯示進度
            if (iteration + 1) % 100 == 0 and successful_iterations > 0:
                avg_iter_time = np.mean(iteration_times[-100:])
                logger.info(f"最近100次迭代平均時間: {avg_iter_time:.2f}秒")
                logger.info(f"成功完成 {successful_iterations}/{iteration + 1} 次迭代")
                
        except Exception as e:
            logger.error(f"第 {iteration} 次迭代遊戲失敗: {e}")
            continue
    
    # 保存最終結果
    if successful_iterations > 0:
        save_agent(agent, num_iterations, results_dir)
        results_path = os.path.join(results_dir, "training_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
    
    # 輸出訓練統計信息
    total_time = time.time() - start_time
    logger.info("訓練完成！")
    logger.info(f"\n訓練統計信息:")
    logger.info(f"總訓練時間: {total_time:.2f}秒")
    if successful_iterations > 0:
        logger.info(f"成功完成 {successful_iterations}/{num_iterations} 次迭代")
        logger.info(f"平均每次迭代時間: {np.mean(iteration_times):.2f}秒")
    else:
        logger.warning("沒有成功完成的迭代！")
    logger.info(f"結果保存在: {results_dir}")
    
    return agent, results

if __name__ == "__main__":
    print("開始訓練MCTS agent...")
    logger = setup_logging()
    logger.info("初始化訓練環境...")
    
    try:
        start_time = time.time()
        logger.info("開始訓練循環...")
        
        agent, results = train_mcts(
            num_iterations=500_000,    # 減少迭代次數
            eval_interval=200,     # 增加評估間隔
            save_interval=200      # 保持不變
        )
        
        end_time = time.time()
        logger.info(f"訓練完成！總耗時: {end_time - start_time:.2f} 秒")
        
        # 輸出最終評估結果
        if results["win_rates"]:
            logger.info("\n最終評估結果:")
            for opp_name, metrics in results["win_rates"][-1].items():
                logger.info(f"對抗 {opp_name}:")
                logger.info(f"  勝率: {metrics['win_rate']:.2f}")
                logger.info(f"  平均獎勵: {metrics['avg_reward']:.2f}")
        else:
            logger.info("沒有評估結果可顯示")
            
    except Exception as e:
        logger.error(f"訓練過程中發生錯誤: {str(e)}", exc_info=True)
        raise