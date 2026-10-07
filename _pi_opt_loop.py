# -*- coding: utf-8 -*-
"""人在环贝叶斯优化 · Pi 播放循环
=================================
由 AtomCode 在本机运行, 用户只负责看机器人动作并报分。

流程 (每轮):
  1. 本地 BayesianOptimizer 生成候选 A/B (SQLite d6a, Pi 可直接播)
  2. scp 上传到 Pi:/home/pi/TonyPi/ActionGroups/opt_A.d6a / opt_B.d6a
  3. ssh 触发播放 (独立 python 进程, 播完自动退出)
  4. 向用户要反馈 (rating 1-5 / 方向 0-20 / 稳定 0-1)
  5. 更新 GP, 进入下一轮

用法:
  python _pi_opt_loop.py <基准d6a路径> [--max-iter 10] [--strategy ei]
"""
import sys
import time
import argparse
import numpy as np
import paramiko

sys.path.insert(0, "hb5-robot/类人机器人/Robot-competition")

from tonypi_cli.core.encoder import ActionSpace  # noqa: E402
from tonypi_cli.models.surrogate import GaussianProcessModel, RewardComputer  # noqa: E402
from tonypi_cli.models.acquisition import ExpectedImprovement, UCB, ThompsonSampling  # noqa: E402

HOST, USER, PWD = "192.168.149.1", "pi", "raspberry"
REMOTE_DIR = "/home/pi/TonyPi/ActionGroups"
PI_PY = "python3"  # Pi 上的解释器


def pi_connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=PWD, timeout=10)
    return c


def pi_run(client, cmd, timeout=60):
    _, out, err = client.exec_command(cmd, timeout=timeout)
    code = out.channel.recv_exit_status()
    return code, out.read().decode(errors="replace"), err.read().decode(errors="replace")


def pi_upload(client, local_path, remote_name):
    sftp = client.open_sftp()
    sftp.put(local_path, f"{REMOTE_DIR}/{remote_name}")
    sftp.close()


def pi_play(client, action_name):
    """在 Pi 上播放动作组 (阻塞直到播完)。播 go_forward 类动作会自动补 start/end 姿态。"""
    py = (
        "import sys; sys.path.insert(0, '/home/pi/TonyPi'); "
        "from HiwonderSDK.hiwonder.ActionGroupControl import runActionGroup; "
        f"runActionGroup('{action_name}', 1, with_stand=True)"
    )
    code, out, err = pi_run(client, f"cd /home/pi/TonyPi && nohup {PI_PY} -c \"{py}\" > /tmp/agc.log 2>&1 & echo $!")
    return code, out.strip(), err


def pi_wait_play(client, pid, timeout=120):
    """轮询播放进程结束"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        code, out, _ = pi_run(client, f"kill -0 {pid} 2>/dev/null && echo running || echo done")
        if "done" in out:
            return True
        time.sleep(2)
    return False


def ask_feedback(label, concept_dict):
    print(f"\n===== 候选 {label} =====")
    print(f"  参数: {concept_dict}")
    input(f"  → 已触发播放, 看完后按回车输入反馈...")
    rating = int(input(f"  [{label}] rating (1-5): ").strip())
    direction = int(input(f"  [{label}] 方向 (0=偏左10 ... 10=直行 ... 20=偏右10): ").strip())
    stability = float(input(f"  [{label}] 稳定 (0.0 最差 ~ 1.0 很稳): ").strip())
    return rating, direction, stability


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_action", help="基准 d6a 路径 (本地, SQLite 格式)")
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--strategy", default="ei", choices=["ei", "ucb", "thompson"])
    args = ap.parse_args()

    action_space = ActionSpace(args.base_action)
    model = GaussianProcessModel(kernel_type='matern')
    weights = {'rating': 0.3, 'straightness': 0.4, 'stability': 0.3}
    acquisition = {"ei": ExpectedImprovement, "ucb": UCB, "thompson": ThompsonSampling}[args.strategy]()

    print(f"基准动作: {args.base_action}")
    print(f"策略: {args.strategy}, 轮数上限: {args.max_iter}")

    client = pi_connect()
    print(f"已连接 {HOST}")

    best_reward, best_concept, best_label = -np.inf, None, None
    tmp = ".tonypi/tmp"
    import os
    os.makedirs(tmp, exist_ok=True)

    for it in range(1, args.max_iter + 1):
        print(f"\n########## 第 {it}/{args.max_iter} 轮 ##########")

        # 1) 生成候选
        if model.X_train is None or len(model.X_train) < 3:
            bounds = action_space.decoder.get_concept_bounds()
            cands = [np.array([
                np.random.uniform(*bounds['bias_correction']),
                np.random.uniform(*bounds['symmetry_factor']),
                np.random.uniform(*bounds['step_amplitude']),
                np.random.uniform(*bounds['stability_margin']),
            ]) for _ in range(2)]
        else:
            Xc = action_space.discretize(resolution=5)
            if len(Xc) > 500:
                idx = np.random.choice(len(Xc), 500, replace=False)
                Xc = Xc[idx]
            scores = acquisition.evaluate(Xc, model, best_reward)
            top = np.argsort(scores)[-2:][::-1]
            cands = [Xc[i] for i in top]

        labels = ["A", "B"]
        concepts = []
        for label, concept in zip(labels, cands):
            path = f"{tmp}/opt_{label}.d6a"
            action_space.concept_to_d6a(concept, path, format='sqlite')

            # 2) 上传 + 3) 播放
            pi_upload(client, path, f"opt_{label}.d6a")
            pi_run(client, f"rm -f /tmp/agc.log")
            code, pid, err = pi_play(client, f"opt_{label}")
            if not pi_wait_play(client, pid):
                print("  (播放超时, 继续下一项)")

            # 4) 反馈
            rating, direction, stability = ask_feedback(label, action_space.concept_to_dict(concept))
            reward = RewardComputer.compute_multi_objective_reward(
                rating=rating, direction_bias=direction - 10, stability=stability, weights=weights)
            concepts.append((concept, reward))

            if reward > best_reward:
                best_reward, best_concept, best_label = reward, concept, f"第{it}轮 {label}"

        # 5) 更新 GP
        X = np.array([c for c, _ in concepts])
        y = np.array([r for _, r in concepts])
        if model.X_train is not None:
            X = np.vstack([model.X_train, X])
            y = np.append(model.y_train, y)
        model.fit(X, y)
        print(f"\n当前最优: {best_label} (reward={best_reward:.3f})  不确定性: {model.get_uncertainty():.3f}")

    # 导出最优
    if best_concept is not None:
        best_path = f"{tmp}/best_action.d6a"
        action_space.concept_to_d6a(best_concept, best_path, format='sqlite')
        pi_upload(client, best_path, "opt_best.d6a")
        print(f"\n★ 最优动作已上传为 Pi 上的 opt_best.d6a, 本地存于 {best_path}")
    client.close()


if __name__ == "__main__":
    main()
