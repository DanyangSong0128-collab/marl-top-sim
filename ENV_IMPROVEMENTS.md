# 环境改进说明：基于论文的修改

## 📚 从论文中学到的关键点

### 1. **动态Violation生成**（来自论文1和2）
- **原问题**：violations只在`reset()`时一次性生成，导致环境"静止"
- **论文发现**：真实场景中violations是持续动态出现的，像Poisson到达过程
- **修改**：在`_advance_time()`中每次step都动态生成新violations

### 2. **Violation生命周期管理**（来自论文1）
- **原问题**：violations生成后永不消失，除非被收集
- **论文发现**：大多数violations在5-60分钟内自然消失（司机自行离开）
- **修改**：在每次step中检查并移除过期的violations（基于life_min）

### 3. **参数调整**（基于论文1的真实数据）
- **原配置**：
  - `lam_per_min: 0.2` （每小时12个violations，太少了）
  - `life_exp_mean: 10.0` （平均10分钟，偏短）
- **论文数据**：
  - Melbourne CBD真实数据：一个月内某些街道超过500个violations
  - 大多数violations存活5-60分钟，均值约20-30分钟
- **新配置**：
  - `lam_per_min: 0.4` （每小时24个，更接近真实场景）
  - `life_exp_mean: 25.0` （平均25分钟，符合论文观察）

## 🔧 具体代码修改

### 修改1：动态Violation生成系统

**位置**: `src/martsim/env/top_env.py`

#### 新增方法：`_generate_new_violations()`
```python
def _generate_new_violations(self) -> None:
    """在仿真过程中动态生成新violations"""
    # 使用Poisson过程：每个step都可能产生新violations
    # 基于lam_per_min计算期望数量
    expected_count = self.poisson_lam_per_min * time_since_last
    num_new = self.rng.poisson(lam=expected_count)
    
    # 为每个新violation分配：
    # - 随机时间点（在last_gen_time和current_time之间）
    # - 随机节点位置
    # - 生命周期（指数分布，限制在0.5-120分钟）
```

#### 新增方法：`_remove_expired_violations()`
```python
def _remove_expired_violations(self) -> None:
    """移除已过期的violations（司机自行离开）"""
    # 检查每个violation：elapsed_time >= life_min
    # 重建violations_by_node字典
```

#### 修改：`_advance_time()`
```python
def _advance_time(self) -> None:
    """现在每步都更新violations"""
    self.t += 1.0
    self._remove_expired_violations()  # 先移除过期的
    self._generate_new_violations()    # 再生成新的
```

#### 修改：`reset()`
```python
# 之前：一次性生成所有violations
self.violations = poisson_violations(...)  # 生成整个horizon的所有violations

# 现在：初始化为空，让step()动态生成
self.violations = []
self.violations_by_node = {}
self.last_violation_gen_time = 0.0
```

### 修改2：参数配置优化

**位置**: `configs/greedy.yaml`

```yaml
env:
  lam_per_min: 0.4      # 从0.2增加到0.4（每小时24个violations）
  life_exp_mean: 25.0   # 从10.0增加到25.0（更符合论文观察）
```

### 修改3：修复Reset逻辑

**位置**: `scripts/run_greedy.py`

```python
# 确保累积指标在每个episode开始时重置
cum_reward_total = 0.0
cum_tickets = 0.0
cum_travel_cost = 0.0
```

## 📈 预期效果改进

### 1. **解决"环境几乎没有任务"问题** ✅
- **之前**：120分钟horizon，0.2/min，总共约24个violations，可能大部分都过期了
- **现在**：动态生成，每个step都有新violations，greedy baseline始终有事可做
- **效果**：W&B图表不再"平坦"，能看到实时的ticket收集活动

### 2. **解决"travel_cost累积爆炸"问题** ✅
- **之前**：如果episode没正确reset，累积指标会持续增长
- **现在**：确保每个episode开始时所有累积指标重置为0
- **效果**：metrics更稳定，不会出现异常的大值

### 3. **更真实的仿真** ✅
- **动态性**：violations持续出现和消失，模拟真实停车场景
- **生命周期**：violations会自然过期（司机离开），增加挑战性
- **参数合理性**：基于Melbourne真实数据调整，更接近实际应用

### 4. **更好的基线性能评估** ✅
- **之前**：violations太少，greedy baseline"无事可做"
- **现在**：violations充足且动态，能更公平地评估算法性能

## 🎯 技术亮点

1. **Poisson过程实现**：
   - 使用`rng.poisson()`进行随机采样
   - 时间窗口内的violation数量符合Poisson分布

2. **生命周期管理**：
   - 指数分布生成life_min
   - 限制在合理范围（0.5-120分钟）
   - 实时检查过期并移除

3. **状态同步**：
   - `violations`列表和`violations_by_node`字典保持同步
   - 每次更新后重建索引，确保一致性

## 📊 对比：修改前后

| 方面 | 修改前 | 修改后 |
|------|--------|--------|
| Violation生成 | reset时一次性生成 | 每step动态生成 |
| Violation消失 | 仅被收集时移除 | 自动过期 + 被收集 |
| 生成率 | 0.2/min (太少) | 0.4/min (更合理) |
| 平均寿命 | 10分钟 (偏短) | 25分钟 (符合论文) |
| 环境动态性 | 静态 | 高度动态 |
| Metrics稳定性 | 可能爆炸 | 稳定可控 |

## 🔬 参考论文

1. **Wei Shao et al. (2018)**: "Traveling Officer Problem: Managing Car Parking Violations Efficiently Using Sensor Data"
   - 第III节：Melbourne CBD真实数据分布
   - 第IV节：TOP问题动态模型
   - 图4：Violation生命周期分布（5-60分钟）

2. **Schmoll & Schubert (2020)**: "Semi-Markov Reinforcement Learning for Stochastic Resource Collection"
   - 第6节：Siyan环境的动态violations
   - 第4节：SRC问题的随机资源收集

3. **Wei Shao et al. (2024)**: "STEMO: Early Spatio-temporal Forecasting with Multi-Objective Reinforcement Learning"
   - 多目标优化框架
   - 时空预测的动态性

