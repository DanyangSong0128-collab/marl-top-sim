# 可复现性：为什么结果完全一样？

## 问题1: Conflict为什么是0？

### 不是偶然，是代码设计

看代码 `src/martsim/env/top_env.py` 第340行：

```python
if conflicting_agents:
    # Check if we arrived first (simplified - in reality, check timestamps)
    arrival_order = [agent_id] + conflicting_agents
    # For now, assume no conflict (simplified)
    conflict = False  # ⚠️ 硬编码为False
else:
    conflict = False  # 也是False
```

**这不是偶然**，而是开发者故意禁用了这个功能。注释 "For now, assume no conflict (simplified)" 清楚地说明了这一点。

### 为什么要这样设计？

可能的原因：
1. 简化实现：先让其他功能work
2. 时间戳逻辑复杂：需要跟踪每个agent到达时间
3. 当前场景不需要：只有2个agents，很少真正冲突

### 如果真的要启用

需要修改 `_try_collect_ticket` 方法：
1. 添加agent到达时间戳
2. 比较时间差是否小于`delta_conflict_min`
3. 给后到的agent施加penalty

但这对于你当前的实验**不是必需的**。

## 问题2: 为什么结果完全一样？

### 因为使用了固定的Seed

看代码：

```python
# test_env_greedy.py line 29
evaluator = Evaluator(
    env_cfg=config,
    seed=42,  # ⚠️ 固定seed
    ...
)

# src/eval/runner.py line 106
obs = self.env.reset(seed=self.seed + ep)  # ⚠️ 基于固定seed
```

### Seed的作用

**Seed用于控制随机性**：
- 环境中的随机事件（Poisson违规生成）
- Agent的随机选择（tie-breaking）
- 状态初始化

**相同seed = 完全相同的结果**，这是**好事**！

### 为什么这是好事？

✅ **可复现性**：任何人用seed=42都能得到相同结果
✅ **调试方便**：问题可以稳定重现
✅ **公平对比**：所有算法在相同环境下测试
✅ **学术规范**：论文要求可复现结果

### 如何获得不同的结果？

如果你想测试算法的robustness（不同随机性下的表现），可以：

**方法1**: 改变seed
```python
evaluator = Evaluator(
    env_cfg=config,
    seed=123,  # 换成不同的seed
    ...
)
```

**方法2**: 运行多次不同seed
```python
for seed in [42, 123, 456, 789]:
    evaluator = Evaluator(env_cfg=config, seed=seed, ...)
    results = evaluator.run(episodes=15)
```

**方法3**: 关闭seed（不使用）
```python
# 不要传入seed参数，或用seed=None
evaluator = Evaluator(env_cfg=config, seed=None, ...)
```

## 实际例子

### 当前设置（Seed=42）

```bash
python scripts/test_env_greedy.py
```

结果：
```
Episode 0: return=2445.0, tickets=45
Episode 1: return=2401.2, tickets=1
...
```

**每次都一模一样**，因为seed=42。

### 使用不同Seed

```bash
# 修改代码改变seed
# 结果会不同
Episode 0: return=2300.0, tickets=40
Episode 1: return=2450.0, tickets=50
...
```

## 科研实验中的最佳实践

### 建议1: 固定Seed进行开发调试
✅ 方便调试
✅ 验证修改不会破坏功能
✅ 当前的设置就是这个目的

### 建议2: 多Seed测试验证稳定性
✅ 测试算法robustness
✅ 计算mean和std
✅ 适合发表结果

```python
# 示例代码
results_all = []
for seed in [42, 123, 456, 789, 999]:
    evaluator = Evaluator(env_cfg, seed=seed)
    results = evaluator.run(15)
    results_all.append(results)

# 计算统计量
avg_return = mean([r['return_sum'] for r in results_all])
std_return = std([r['return_sum'] for r in results_all])
print(f"Return: {avg_return:.2f} ± {std_return:.2f}")
```

## 总结

| 问题 | 答案 | 是否正常 |
|------|------|---------|
| **Conflict为什么是0？** | 代码硬编码`conflict=False` | ✅ 正常（简化设计） |
| **为什么结果完全一样？** | 使用了固定seed=42 | ✅ 正常（可复现性） |

### 改进建议

如果你想要：
1. **启用conflict检测** → 修改`top_env.py`的conflict逻辑
2. **获得不同结果** → 改变seed值
3. **测试robustness** → 运行多个不同seed的实验

### 当前状态

对于你的项目目标（环境验证和基线对比），**当前的设置是完美的**：
- Conflict=0不影响对比实验
- 固定seed确保结果可复现
- 可以开始下一步研究



