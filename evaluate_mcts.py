import numpy as np
from game.game import setup_config, start_poker
from agents.mcts_agent import setup_ai as mcts_setup_ai
from agents.random_player import setup_ai as random_setup_ai
import json
import os
from datetime import datetime
import logging
from tqdm import tqdm

def setup_logging():
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"mcts_evaluation_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def evaluate_match(agent1, agent2, num_games=100, verbose=0):
    """評估兩個 agent 之間的對戰"""
    agent1_wins = 0
    agent1_total_reward = 0
    game_results = []
    
    for game_idx in tqdm(range(num_games), desc="Evaluating"):
        # 設置遊戲配置
        cfg = setup_config(max_round=1, initial_stack=1000, small_blind_amount=5)
        cfg.register_player(name="p1", algorithm=agent1)
        cfg.register_player(name="p2", algorithm=agent2)
        
        # 進行遊戲
        result = start_poker(cfg, verbose=verbose)
        
        # 記錄結果
        p1_stack = next(p["stack"] for p in result["players"] if p["name"]=="p1")
        p2_stack = next(p["stack"] for p in result["players"] if p["name"]=="p2")
        p1_reward = p1_stack - 1000
        
        game_result = {
            "game_idx": game_idx,
            "p1_stack": p1_stack,
            "p2_stack": p2_stack,
            "p1_reward": p1_reward,
            "p2_reward": p2_stack - 1000,
            "p1_hole_cards": next(p["hole_card"] for p in result["players"] if p["name"]=="p1"),
            "p2_hole_cards": next(p["hole_card"] for p in result["players"] if p["name"]=="p2"),
            "community_cards": result.get("community_card", []),
            "actions": result.get("actions", [])
        }
        game_results.append(game_result)
        
        if p1_reward > 0:
            agent1_wins += 1
        agent1_total_reward += p1_reward
    
    win_rate = agent1_wins / num_games
    avg_reward = agent1_total_reward / num_games
    
    return {
        "win_rate": win_rate,
        "avg_reward": avg_reward,
        "total_games": num_games,
        "agent1_wins": agent1_wins,
        "agent1_total_reward": agent1_total_reward,
        "game_results": game_results
    }

def main():
    logger = setup_logging()
    logger.info("開始評估 MCTS agent...")
    
    # 創建保存結果的目錄
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join("results", f"mcts_evaluation_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    
    # 載入 MCTS agent
    mcts_agent = mcts_setup_ai()
    logger.info("MCTS agent 載入成功")
    
    # 載入 baseline agent
    random_agent = random_setup_ai()
    logger.info("Random agent 載入成功")
    
    # 評估 MCTS vs Random
    logger.info("\n評估 MCTS vs Random...")
    results = evaluate_match(mcts_agent, random_agent, num_games=100, verbose=1)
    
    # 輸出結果
    logger.info("\n評估結果:")
    logger.info(f"總遊戲數: {results['total_games']}")
    logger.info(f"MCTS 勝率: {results['win_rate']:.2f}")
    logger.info(f"MCTS 平均獎勵: {results['avg_reward']:.2f}")
    logger.info(f"MCTS 總獲勝次數: {results['agent1_wins']}")
    logger.info(f"MCTS 總獎勵: {results['agent1_total_reward']}")
    
    # 保存詳細結果
    results_path = os.path.join(results_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\n詳細結果已保存至: {results_path}")
    
    # 分析一些有趣的對局
    logger.info("\n分析一些有趣的對局:")
    interesting_games = []
    
    # 找出獎勵最高的對局
    max_reward_game = max(results["game_results"], key=lambda x: x["p1_reward"])
    interesting_games.append(("最高獎勵對局", max_reward_game))
    
    # 找出獎勵最低的對局
    min_reward_game = min(results["game_results"], key=lambda x: x["p1_reward"])
    interesting_games.append(("最低獎勵對局", min_reward_game))
    
    # 輸出這些對局的詳細信息
    for title, game in interesting_games:
        logger.info(f"\n{title}:")
        logger.info(f"遊戲編號: {game['game_idx']}")
        logger.info(f"MCTS 手牌: {game['p1_hole_cards']}")
        logger.info(f"Random 手牌: {game['p2_hole_cards']}")
        logger.info(f"公共牌: {game['community_cards']}")
        logger.info(f"MCTS 獎勵: {game['p1_reward']}")
        logger.info(f"Random 獎勵: {game['p2_reward']}")
        logger.info("動作序列:")
        for action in game['actions']:
            logger.info(f"  {action}")

if __name__ == "__main__":
    main() 