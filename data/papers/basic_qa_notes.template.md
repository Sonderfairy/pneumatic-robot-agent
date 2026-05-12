# Basic QA Notes Template

> Copy this file to `data/papers/basic_qa_notes.md` and fill in the real details of your platform, thesis, and experiments.
> If the content comes from an unpublished thesis or private lab data, do not commit `basic_qa_notes.md` to Git.

## 实验平台组成

示例：
- 气动平移机器人本体：
- 空气压缩机：
- 气缸：
- 比例阀：
- 位移传感器：
- 控制器 / cRIO / LabVIEW：
- 数据采集与上位机：

## 实验操作步骤

示例：
1. 检查气源压力、比例阀电压范围、气缸行程和工作空间。
2. 加载目标轨迹和控制算法参数。
3. 将机器人移动到轨迹初始位置。
4. 采集 `time`, target position, actual position, drive-arm errors, pressure, valve voltage, and control inputs.
5. 保存实验日志并运行离线分析。
6. 使用 Safety Checker 和人工确认复核下一轮实验配置。

## 使用算法

示例：
- ADRC：
- CHADRC：
- 对比控制器或基线方法：

## ADRC 原理

待补充：
- 跟踪微分器：
- 扩张状态观测器：
- 扰动估计与补偿：
- 反馈控制律：

## CHADRC 原理

待补充：
- 分层控制结构：
- 非线性干扰观测器：
- 负载扰动补偿：
- 扩张状态观测器：
- 复合反馈控制：

## ADRC 与 CHADRC 区别

示例：
- ADRC 主要通过扩张状态观测器估计总扰动。
- CHADRC 在 ADRC 基础上加入分层结构和额外扰动观测/补偿机制。
- 对高速、带负载、多轴耦合场景，CHADRC 可能具备更强扰动抑制能力。

## 控制效果评价

示例指标：
- RMSE X / Y / Z
- Drive eRMS
- End-effector eAvg
- Max Euclidean Error
- Max Error Time

## 实验结果好坏判断

示例：
- 同一轨迹、同一负载下，eAvg 越小通常表示末端跟踪越好。
- Max Error 需要结合出现时间、轨迹拐点和速度变化分析。
- Drive eRMS 可反映驱动臂同步性和关节空间误差。
- 真实硬件实验还需要结合安全边界、气源压力、阀响应和传感器噪声判断。

## 论文核心难点

待补充：
- 气体可压缩性：
- 气缸摩擦和非线性：
- 比例阀响应滞后：
- 多轴耦合：
- 高速轨迹与负载扰动：

## 研究方法

待补充：
- 机构建模：
- 控制算法设计：
- 仿真或实验验证：
- 指标评价：
- 对比实验：

## 创新点

待补充：
- 机构或平台设计创新：
- 控制方法创新：
- 扰动观测或补偿创新：
- 实验验证方式创新：

## 下一步规划

示例：
- 补充真实实验日志字段：气源压力、比例阀电压、气缸压力、控制量 u1/u2/u3。
- 对 star / spiral、no_load / 1kg、ADRC / CHADRC 做同条件对比。
- 增加低速与高速对比实验，分析气动延迟和轨迹突变影响。
- 将论文 RAG 与 Safety Checker、Batch Analyzer、LangGraph Research Agent 结合形成更稳定的研究助手。
