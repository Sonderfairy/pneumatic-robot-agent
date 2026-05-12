from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from autolab_agent.trajectory_metrics import compute_metrics


@tool
def analyze_trajectory_log(csv_path: str) -> str:
    """Analyze a trajectory CSV log and return deterministic metrics."""

    path = PROJECT_ROOT / csv_path
    if not path.exists():
        return f"File not found: {csv_path}"

    df = pd.read_csv(path)
    metrics = compute_metrics(df)

    error_x = df["target_x"] - df["actual_x"]
    error_y = df["target_y"] - df["actual_y"]
    error_z = df["target_z"] - df["actual_z"]
    euclidean_error = np.sqrt(error_x**2 + error_y**2 + error_z**2)

    largest_rmse_axis = max(
        {
            "X": metrics.rmse_x,
            "Y": metrics.rmse_y,
            "Z": metrics.rmse_z,
        },
        key=lambda axis: {
            "X": metrics.rmse_x,
            "Y": metrics.rmse_y,
            "Z": metrics.rmse_z,
        }[axis],
    )

    min_time = float(df["time"].min())
    max_time = float(df["time"].max())
    window_start = max(min_time, metrics.max_error_time - 0.2)
    window_end = min(max_time, metrics.max_error_time + 0.2)

    max_error_index = int(euclidean_error.idxmax())
    max_row = df.loc[max_error_index]
    local_window = df[(df["time"] >= window_start) & (df["time"] <= window_end)]
    local_error_x = local_window["target_x"] - local_window["actual_x"]
    local_error_y = local_window["target_y"] - local_window["actual_y"]
    local_error_z = local_window["target_z"] - local_window["actual_z"]
    local_euclidean_error = np.sqrt(
        local_error_x**2 + local_error_y**2 + local_error_z**2
    )

    missing_diagnostic_fields = [
        field
        for field in [
            "air_pressure_mpa",
            "valve_voltage",
            "cylinder_pressure",
            "u1",
            "u2",
            "u3",
        ]
        if field not in df.columns
    ]

    return (
        f"RMSE_X: {metrics.rmse_x:.4f} mm\n"
        f"RMSE_Y: {metrics.rmse_y:.4f} mm\n"
        f"RMSE_Z: {metrics.rmse_z:.4f} mm\n"
        f"Drive_eRMS: {metrics.e_rms:.4f} mm\n"
        f"EndEffector_eavg: {metrics.e_avg:.4f} mm\n"
        f"Max_Error: {metrics.max_error:.4f} mm\n"
        f"Max_Error_Time: {metrics.max_error_time:.4f} s\n"
        f"largest_rmse_axis: {largest_rmse_axis}\n"
        f"max_error_time_window: [{window_start:.4f} s, {window_end:.4f} s]\n"
        "error_convention: error = target - actual\n"
        "max_error_row_snapshot:\n"
        f"  time: {float(max_row['time']):.4f} s\n"
        f"  target_x: {float(max_row['target_x']):.4f} mm\n"
        f"  target_y: {float(max_row['target_y']):.4f} mm\n"
        f"  target_z: {float(max_row['target_z']):.4f} mm\n"
        f"  actual_x: {float(max_row['actual_x']):.4f} mm\n"
        f"  actual_y: {float(max_row['actual_y']):.4f} mm\n"
        f"  actual_z: {float(max_row['actual_z']):.4f} mm\n"
        f"  error_x: {float(error_x.loc[max_error_index]):.4f} mm\n"
        f"  error_y: {float(error_y.loc[max_error_index]):.4f} mm\n"
        f"  error_z: {float(error_z.loc[max_error_index]):.4f} mm\n"
        "local_window_summary:\n"
        f"  local_max_error: {float(local_euclidean_error.max()):.4f} mm\n"
        f"  local_mean_error: {float(local_euclidean_error.mean()):.4f} mm\n"
        f"  local_rmse_x: {float(np.sqrt(np.mean(local_error_x**2))):.4f} mm\n"
        f"  local_rmse_y: {float(np.sqrt(np.mean(local_error_y**2))):.4f} mm\n"
        f"  local_rmse_z: {float(np.sqrt(np.mean(local_error_z**2))):.4f} mm\n"
        f"missing_diagnostic_fields: {', '.join(missing_diagnostic_fields)}"
    )


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        raise RuntimeError("MODEL_NAME is missing. Please set it in your .env file.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Please set it in your .env file.")

    base_url = os.getenv("OPENAI_BASE_URL")
    model = ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url)
    prompt = """
你是一个气动平移机器人控制实验分析助手。你必须先调用 analyze_trajectory_log 工具分析 CSV 日志，再给出结论。

硬性规则：
- 所有数值必须来自工具返回，不允许编造、估计或自行推导工具没有返回的数值。
- 分析对象必须写成“气动平移机器人”。
- 不要说“检查电机、编码器”，除非工具返回或日志字段中明确出现这些词。
- 不要建议 LLM 直接控制硬件。
- 必须强调真实硬件实验前需要人工确认。
- 不要写“优化控制算法”这种空泛建议，必须写成具体操作。

回答必须使用以下结构：

1. 结论摘要
- 用 3-5 句话总结误差水平。
- 指出 largest_rmse_axis 对应的误差最大方向。
- 指出 Max_Error_Time 和 max_error_time_window。

2. 数据依据
- 列出工具返回的 RMSE_X、RMSE_Y、RMSE_Z、Drive_eRMS、EndEffector_eavg、Max_Error、Max_Error_Time。
- 不要添加工具没有返回的数值。

3. 最大误差时刻复盘
- 必须写出：“建议优先截取 t = xxx s 附近 [a, b] s 的数据窗口。”
- 根据 max_error_row_snapshot 解释 target 和 actual 的偏差。
- 如果 X/Y/Z 某一方向误差更明显，要指出该方向。
- 引用 local_window_summary，说明局部窗口内的 local_max_error、local_mean_error、local_rmse_x、local_rmse_y、local_rmse_z。

4. 下一步可执行操作清单
每条建议必须动词开头，并包含：明确对象、操作方法、预期观察结果、异常时的下一步。
每条建议必须使用这个格式：
- 动词 + 对象：方法：...；预期观察：...；异常时下一步：...。
至少覆盖这些方向：
A. 离线数据复查：截取最大误差时间窗口；绘制 target 与 actual 局部放大曲线；检查轨迹速度突变或误差尖峰。
B. 气动系统排查：检查气源压力是否稳定；检查比例阀输入电压是否接近上下限；检查气缸是否存在明显摩擦或滞后。
C. 控制参数排查：如果误差集中在 X/Y 方向，优先检查对应驱动臂的 ADRC / CHADRC 观测器增益和反馈增益；如果最大误差出现在轨迹拐点或高速段，建议降低轨迹速度重新采集一组对比日志；如果 Drive_eRMS 较高，检查三条驱动臂同步性。
D. 传感器与采样排查：检查位移传感器日志是否有跳变、噪声尖峰或采样丢点；如果有跳变，先做滤波或剔除异常点后再复算指标。
E. 下一轮实验建议：先不要直接大幅修改参数；做一组低速同轨迹对比实验；再做一组相同速度但调整观测器/补偿参数的对比实验；每次只改一个变量。

5. 当前数据的局限
- 如果 missing_diagnostic_fields 中包含 air_pressure_mpa、valve_voltage、cylinder_pressure、u1、u2、u3，必须明确说明：“当前日志无法直接判断气源压力或比例阀是否异常，需要在下一轮实验中补充采集这些字段。”

6. 禁止事项
- 重申不要让 LLM 直接控制真实硬件。
- 重申真实硬件实验前需要人工确认。
"""

    try:
        agent = create_react_agent(model, [analyze_trajectory_log], prompt=prompt)
    except TypeError:
        agent = create_react_agent(model, [analyze_trajectory_log], state_modifier=prompt)

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Please analyze data/sample_trajectory_log.csv, summarize "
                        "the trajectory tracking error of the pneumatic "
                        "translational robot, and point out what should be checked "
                        "next. Answer in Chinese."
                    )
                )
            ]
        }
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
