# 快速环境验证指南

如果仅仅想通过跑基线看看环境搭建的怎么样，这是一个快速验证指南。

## 之前跑的结果

根据 `outputs/` 目录下的CSV文件统计：
- **Greedy**: 只跑了一次完整的120步（单次运行），使用了 `scripts/run_greedy.py`
- **ACO**: 跑了**50轮**（episodes 0-49），使用了 `scripts/run_aco.py`

**⚠️ 注意**: 之前的测试使用了**不同的环境配置**（不公平对比）
- 现在已经修改为**相同配置**进行公平对比

**最新结果**（相同环境配置）：
- **Greedy**: Return=2427.89, Tickets=27.80/轮
- **ACO**: Return=2296.00, Tickets=29.27/轮
- **结论**: Greedy在总return上略优，ACO在tickets收集上略优

## 推荐方案

### 方案1: Greedy基线测试（最快，推荐）

```bash
# 运行Greedy基线15轮（约2-3分钟，结果上传到W&B）
python scripts/test_env_greedy.py
```

**预期输出：**
- 每轮会显示进度
- 最终显示平均return、tickets等指标
- 保存CSV到 `outputs/greedy_test/csv/summary.csv`
- 自动上传到Weights & Biases
- 不应该有任何报错

**如果成功，说明：**
- ✅ 环境初始化正常
- ✅ Agent动作选择正常
- ✅ 奖励计算正常
- ✅ 日志保存正常
- ✅ W&B集成正常

### 方案2: ACO基线测试（更复杂算法）

```bash
# 运行ACO基线15轮（约9-15分钟，结果上传到W&B）
python scripts/test_env_aco.py
```

**预期输出：**
- 每轮结束后显示metrics
- 最终显示平均return、tickets等
- 保存CSV到 `outputs/aco_test/csv/metrics.csv`
- 自动上传到Weights & Biases

**如果成功，说明：**
- ✅ 更复杂的规划算法能正常运行
- ✅ 多episode运行无问题
- ✅ 评估框架完整
- ✅ W&B集成正常

## 为什么这些数量？

| 基线 | Episodes | 时间 | 原因 |
|------|----------|------|------|
| Greedy | 15轮 | 2-3分钟 | 验证基本环境+多轮稳定性+W&B集成 |
| ACO | 15轮 | 9-15分钟 | 验证规划算法+评估框架+W&B集成 |

**再少的话：**
- 看不出稳定性问题
- 看不出收敛趋势

**再多的话：**
- 浪费时间在调试上
- 15轮已经能验证环境正确性和稳定性

## 检查点

运行后检查：

1. **输出文件**
   ```bash
   ls outputs/*/csv/
   # 应该看到 summary.csv 或 metrics.csv
   ```

2. **日志内容**
   - 奖励应该随步数增加（至少不全是0）
   - Tickets应该积累
   - 不应该有NaN或Inf

3. **性能指标**
   - Greedy: 简单直接，reward ~ 10-50左右
   - ACO: 通常比Greedy好，reward ~ 30-80

## 如果遇到问题

### 问题1: Import Error
```bash
# 检查依赖安装
pip install -r requirements.txt
```

### 问题2: W&B连接失败
- 脚本默认启用W&B（自动上传到你的账户）
- 如需离线模式：编辑脚本设置 `use_wandb=False`
- 或设置环境变量：`export WANDB_MODE=offline`

### 问题3: 内存不足
- 编辑 `configs/default.yaml`，减小 `horizon_min` 到 30
- 减小 `rows` 和 `cols` 到 3x3

### 问题4: 路径找不到
```bash
# 确保在项目根目录运行
cd /path/to/marl-top-sim
python scripts/test_env_greedy.py
```

## 其他快速测试选项

### 超快速单步测试（5步）
```bash
python scripts/run_greedy_smoke.py
```
这个只是验证能否运行，不统计metrics。

### 完整评估（如需更详细结果）
查看 README.md 的 "Run Baselines & Evaluation" 部分，运行完整评估流程。

## 下一步

如果测试通过，可以：
1. 运行完整评估看更详细结果（modify episodes in config files）
2. 调整超参数看效果
3. 开始训练MARL算法（QMIX, MADDPG等）

