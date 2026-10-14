"""
TonyPi 舵机定义与用法
=====================

数据来源（三重验证）：
1. TonyPi 1.20 官方 GUI 截图连线（ID -> 关节部位）
2. 108 个官方 ActionGroups 动作组数值统计（镜像对完美互补：
   go.d6a 中 S7=870/S15=130, S8=0/S16=1000, S6=600/S14=400，
   0.d6a 站立中 S3=303/S11=696, S8=724/S16=275 —— 均满足 x+y=1000）
3. 官方 convert.py 的 18 列 ActionGroup 表结构

结论：
- d6a 文件的 ServoN 列与 GUI 的 ID:N 一一对应（N=1..18）
- 镜像关节 = 列号 +8：(1,9) (2,10) (3,11) (4,12) (5,13) (6,14) (7,15) (8,16)
- 双腿 x4 + 双臂 x4 = 16 路实体舵机，Servo17/18 为手爪（可选，
  GUI 的"开合手掌"对应；官方 convert.py 也会把缺失的 17/18 补 500）
- 位置值域 0-1000，中位 500（官方动作组实际出现 0 和 1000）
- 帧时间 Time 单位 ms（官方数据出现 75/100/300/1000 等）

注意：本表的"左/右"按官方 GUI 正面视图标注（图右侧 = ID 1-8 组）。
若与你实测的机器人本体左右相反，用官方 GUI 拖动 ID:1 观察哪只脚动即可
确认；对优化算法本身无影响（左右互为镜像，bias 会自动学出符号）。
"""

from typing import Dict, List, Optional

# 值域
SERVO_MIN = 0
SERVO_MAX = 1000
SERVO_MID = 500
TIME_MIN_MS = 10          # 帧间隔下限，防止动作快到来不及执行
DEFAULT_TIME_MS = 100     # 缺省帧时间

TOTAL_SERVOS = 18         # d6a 表有 18 列
PHYSICAL_SERVOS = 16      # 本体 16 路（腿 8 + 臂 8），17/18 手爪

# ID -> 定义（列下标 = ID-1）
SERVO_MAP: Dict[int, Dict] = {
    1:  {"name": "right_ankle",   "cn": "右脚踝",     "group": "右腿", "axis": "俯仰/侧摆", "concept": "步幅+稳定"},
    2:  {"name": "right_knee",    "cn": "右膝",       "group": "右腿", "axis": "俯仰",     "concept": "步幅+稳定"},
    3:  {"name": "right_hip_pitch","cn": "右髋屈伸",  "group": "右腿", "axis": "前后摆动", "concept": "偏移(bias)+步幅+对称"},
    4:  {"name": "right_hip_roll", "cn": "右髋侧摆",  "group": "右腿", "axis": "左右外展", "concept": "稳定"},
    5:  {"name": "right_wrist",   "cn": "右腕/前臂",  "group": "右臂", "axis": "俯仰",     "concept": "-(动作库风格,不调)"},
    6:  {"name": "right_elbow",   "cn": "右肘",       "group": "右臂", "axis": "俯仰",     "concept": "-(动作库风格,不调)"},
    7:  {"name": "right_upper_arm","cn": "右上臂",    "group": "右臂", "axis": "摆动",     "concept": "-(动作库风格,不调)"},
    8:  {"name": "right_shoulder", "cn": "右肩",      "group": "右臂", "axis": "前后/旋转","concept": "-(动作库风格,不调)"},
    9:  {"name": "left_ankle",    "cn": "左脚踝",     "group": "左腿", "axis": "俯仰/侧摆", "concept": "步幅+稳定"},
    10: {"name": "left_knee",     "cn": "左膝",       "group": "左腿", "axis": "俯仰",     "concept": "步幅+稳定"},
    11: {"name": "left_hip_pitch","cn": "左髋屈伸",   "group": "左腿", "axis": "前后摆动", "concept": "偏移(bias)+步幅+对称"},
    12: {"name": "left_hip_roll", "cn": "左髋侧摆",   "group": "左腿", "axis": "左右外展", "concept": "稳定"},
    13: {"name": "left_wrist",    "cn": "左腕/前臂",  "group": "左臂", "axis": "俯仰",     "concept": "-(动作库风格,不调)"},
    14: {"name": "left_elbow",    "cn": "左肘",       "group": "左臂", "axis": "俯仰",     "concept": "-(动作库风格,不调)"},
    15: {"name": "left_upper_arm","cn": "左上臂",     "group": "左臂", "axis": "摆动",     "concept": "-(动作库风格,不调)"},
    16: {"name": "left_shoulder", "cn": "左肩",       "group": "左臂", "axis": "前后/旋转","concept": "-(动作库风格,不调)"},
    17: {"name": "right_claw",    "cn": "右手爪",     "group": "手爪", "axis": "开合",     "concept": "-(不调)"},
    18: {"name": "left_claw",     "cn": "左手爪",     "group": "手爪", "axis": "开合",     "concept": "-(不调)"},
}

# 镜像对（列号+8）
MIRROR_PAIRS = [(i, i + 8) for i in range(1, 9)]

# ---- 列下标（0-based，对应 ServoN 的 N-1） ----
COL_RIGHT_ANKLE = 0
COL_RIGHT_KNEE = 1
COL_RIGHT_HIP_PITCH = 2
COL_RIGHT_HIP_ROLL = 3
COL_RIGHT_WRIST = 4
COL_RIGHT_ELBOW = 5
COL_RIGHT_UPPER_ARM = 6
COL_RIGHT_SHOULDER = 7
COL_LEFT_ANKLE = 8
COL_LEFT_KNEE = 9
COL_LEFT_HIP_PITCH = 10
COL_LEFT_HIP_ROLL = 11
COL_LEFT_WRIST = 12
COL_LEFT_ELBOW = 13
COL_LEFT_UPPER_ARM = 14
COL_LEFT_SHOULDER = 15
COL_RIGHT_CLAW = 16
COL_LEFT_CLAW = 17

# 分组（供概念空间变换使用）
LEG_RIGHT_COLS = [COL_RIGHT_ANKLE, COL_RIGHT_KNEE, COL_RIGHT_HIP_PITCH, COL_RIGHT_HIP_ROLL]
LEG_LEFT_COLS = [COL_LEFT_ANKLE, COL_LEFT_KNEE, COL_LEFT_HIP_PITCH, COL_LEFT_HIP_ROLL]
# 摆动类腿关节（步幅/对称主要作用面）
LEG_SWING_COLS = [COL_RIGHT_ANKLE, COL_RIGHT_KNEE, COL_RIGHT_HIP_PITCH,
                  COL_LEFT_ANKLE, COL_LEFT_KNEE, COL_LEFT_HIP_PITCH]
HIP_PITCH_COLS = (COL_RIGHT_HIP_PITCH, COL_LEFT_HIP_PITCH)
ARM_COLS = [COL_RIGHT_WRIST, COL_RIGHT_ELBOW, COL_RIGHT_UPPER_ARM, COL_RIGHT_SHOULDER,
            COL_LEFT_WRIST, COL_LEFT_ELBOW, COL_LEFT_UPPER_ARM, COL_LEFT_SHOULDER]
CLAW_COLS = [COL_RIGHT_CLAW, COL_LEFT_CLAW]
# 概念空间不改动的列（保持动作库风格：手臂姿态、手爪）
UNTOUCHED_COLS = ARM_COLS + CLAW_COLS

SERVO_NAMES: List[str] = [SERVO_MAP[i]["name"] for i in range(1, TOTAL_SERVOS + 1)]
SERVO_CN: List[str] = [SERVO_MAP[i]["cn"] for i in range(1, TOTAL_SERVOS + 1)]


def mirror_col(col: int) -> Optional[int]:
    """列的镜像列（col+8），手爪(16/17)也互为镜像。"""
    m = col + 8
    if 0 <= col <= 7 and m <= 15:
        return m
    if 8 <= col <= 15 and col - 8 >= 0:
        return col - 8
    if col == 16:
        return 17
    if col == 17:
        return 16
    return None


def servo_table() -> List[List[str]]:
    """生成展示用表格行：ID | 名称 | 中文 | 分组 | 自由度 | 概念空间作用"""
    rows = []
    for sid, d in SERVO_MAP.items():
        rows.append([str(sid), d["name"], d["cn"], d["group"], d["axis"], d["concept"]])
    return rows


def usage_text() -> str:
    """舵机用法说明（供 servos 命令 / README 使用）"""
    lines = [
        "TonyPi 舵机用法速查",
        "=" * 60,
        "位置值: 0-1000, 中位 500 | 帧时间 Time: 毫秒(ms)",
        "",
        "右腿组 (GUI图右侧): ID 1-4",
        "  ID1 右脚踝   ID2 右膝   ID3 右髋屈伸(前后摆)   ID4 右髋侧摆(外展)",
        "左腿组 (GUI图左侧): ID 9-12",
        "  ID9 左脚踝   ID10 左膝  ID11 左髋屈伸          ID12 左髋侧摆",
        "右臂组: ID 5-8   ID5 右腕  ID6 右肘  ID7 右上臂  ID8 右肩",
        "左臂组: ID 13-16 ID13 左腕 ID14 左肘 ID15 左上臂 ID16 左肩",
        "手爪:   ID17 右爪  ID18 左爪 (GUI 勾选\"开合手掌\")",
        "",
        "镜像关系 (优化左右对称时成对操作):  ID n <-> ID n+8",
        "  1<->9  2<->10  3<->11  4<->12  5<->13  6<->14  7<->15  8<->16",
        "",
        "概念空间 (tonypi 优化的 5 个旋钮) 作用于:",
        "  bias_correction  -> 左右髋屈伸反向偏置 (ID3/ID11): 修正走偏",
        "  symmetry_factor  -> 双腿摆幅对称缩放: 修正左右步态不对称",
        "  step_amplitude   -> 腿部摆动幅度整体缩放 (踝/膝/髋): 步幅大小",
        "  stability_margin -> 腿部动作向中位收缩: 越大越保守越稳",
        "  time_scale       -> 全部帧时间缩放: 新旧舵机响应差异调这里",
        "  (手臂与手爪保持动作库原样, 不参与优化)",
        "",
        "逐台标定提示:",
        "  1) 先用官方 GUI \"舵机回中\" + \"读取/下载偏差\" 做静态零位校准",
        "  2) 新旧舵机混用导致跟不上下游标 -> 调 time_scale",
        "  3) 验证某 ID 归属: 官方 GUI 拖动该 ID 滑块, 看哪个关节动",
        "",
        "对应 d6a 文件列: ServoN 列 = ID N (N=1..18)",
    ]
    return "\n".join(lines)
