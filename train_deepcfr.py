# train_deepcfr.py  ← 覆蓋整檔

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import pyspiel
from open_spiel.python.algorithms import deep_cfr

def main():
    game = pyspiel.load_game(
        "universal_poker",
        {
            "numPlayers":      2,
            "numHoleCards":    2,
            "numRounds":       4,
            "stack":           "1000 1000",
            "blind":           "5 10",
            "raiseSize":       "10",
            "maxRaises":       "3",
            "numBoardCards":   "0 3 1 1",
        }
    )

    sess = tf.Session()
    solver = deep_cfr.DeepCFRSolver(          # ← session 放在第一個參數
        sess,
        game =                   game,
        policy_network_layers    = [128, 128],
        advantage_network_layers = [128, 128],
        num_iterations           = 1,
        num_traversals           = 400,
        memory_capacity          = 200_000,
        learning_rate            = 1e-3,
    )

    sess.run(tf.global_variables_initializer())
    print("⏳ Deep-CFR 訓練中 …")
    solver.solve()                             # 跑完 100 iterations
    print("✅ 訓練完成")

    avg_policy = solver.policy()               # 新 API
    pyspiel.serialize_policy(avg_policy, "deepcfr_policy.txt")
    print("🎉 策略已寫出到 deepcfr_policy.txt")

if __name__ == "__main__":
    main()
