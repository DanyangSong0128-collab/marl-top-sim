# W&B 图表指标详解

本文档详细解释Greedy Baseline在W&B中显示的每个metrics的含义、计算方式以及在TOP问题中的作用。

---

## 📊 图表1: `travel_cost` (每步旅行成本)

### **定义**
- **英文名**: Travel Cost (Per Step)
- **中文名**: 旅行成本（每步）
- **类型**: 瞬时指标（Per-step metric）

### **含义**
每个时间步中，所有agent因为移动而产生的总成本。

### **计算公式**
```python
# 在run_greedy.py中计算
travel_cost = sum(-rvec.get('distance', 0.0) for agent in agents)
# 注意：distance在reward中是负值，所以取负号得到正的成本值
```

在环境中的计算：
```python
# 在top_env.py的_move_agent中
length_m = edge_data.get('length_m', 100.0)  # 边的长度（米）
distance_cost = length_m  # 成本就是移动的距离
r_vec["distance"] = -distance_cost  # 奖励中是负值
```

### **你的图表显示**
- **值**: 稳定在 **200.0** 每步
- **模式**: 完全平坦的直线

### **为什么是200？**
- 在6x6网格图中，相邻节点间的距离通常是固定的
- 如果网格中相邻节点距离是100米，往返或移动到相邻节点可能产生200米的成本
- 或者：greedy策略总是选择移动到相邻节点，每步移动成本固定

### **意义**
- ✅ **正常现象**：说明agent在持续移动（不是停滞）
- ✅ **策略一致**：greedy策略的行为模式稳定
- ⚠️ **可能问题**：如果希望看到策略多样性，这个值的变化可能表明策略过于固定

---

## 📊 图表2: `step` (时间步)

### **定义**
- **英文名**: Step / Time Step
- **中文名**: 时间步
- **类型**: 索引指标（Index metric）

### **含义**
当前模拟进行到第几步。每步代表1分钟（根据环境配置）。

### **你的图表显示**
- **值**: 从 0 线性增长到 120
- **模式**: 完美的斜线，表示时间正常流逝

### **意义**
- ✅ **正常**：这只是时间索引，用于横坐标
- 用来观察其他metrics随时间的变化趋势

---

## 📊 图表3: `solved_tickets` (每步解决的tickets数量) ⭐ **最重要**

### **定义**
- **英文名**: Solved Tickets (Per Step)
- **中文名**: 解决的违规停车票数（每步）
- **类型**: 瞬时指标（Per-step metric）

### **含义**
在当前时间步中，所有agent成功收集到的tickets总数。

### **计算公式**
```python
# 在run_greedy.py中
tickets = sum(rvec.get('tickets', 0.0) for agent in agents)
# 每个agent在_step中，如果成功收集ticket，r_vec["tickets"] = 1
```

在环境中：
```python
# 在top_env.py的_try_collect_ticket中
if violation_collected:
    r_vec["tickets"] = 1  # 成功收集一个ticket
```

### **你的图表显示**
- **模式**: 阶梯状，有明显的三个阶段
  1. **Step 0-30**: 值 = 1（几乎每步都在收集tickets）
  2. **Step 30-105**: 值 = 0（75步中0收集）
  3. **Step 105-120**: 值 = 1（再次开始收集）

### **含义解读**
- **1 = 有agent在这一步收集到了ticket**
- **0 = 这一步没有agent收集到ticket**

### **为什么会出现这种模式？**
1. **初期活跃**: Violations在环境开始时快速生成，agent能立即收集
2. **中期停滞**: 
   - Violations耗尽（需要时间重新生成）
   - Agent正在移动到新区域（没有可收集的violations在当前位置）
   - 新生成的violations在agent到达前就过期了
3. **后期恢复**: Agent到达violations集中的新区域，或violations累积到可收集的密度

### **这是改进的关键指标！** ✅
- 之前：整个episode都是0（"环境几乎没有任务"）
- 现在：有明显波动，说明环境活跃且有任务可做

---

## 📊 图表4: `reward_total` (每步总奖励)

### **定义**
- **英文名**: Total Reward (Per Step)
- **中文名**: 总奖励（每步）
- **类型**: 瞬时指标（Per-step metric）

### **含义**
所有agent在当前时间步获得的总奖励。

### **计算公式**
```python
reward_total = sum(rewards.values()) for all agents

# 奖励组成（在top_env.py中）:
reward = (
    reward_weights["tickets"] * tickets_reward +      # +1.0 * (0或1)
    reward_weights["distance"] * distance_cost +      # -0.1 * distance
    reward_weights["conflict"] * conflict_penalty +   # -0.5 * conflict
    reward_weights["fairness"] * fairness_change      # -0.2 * fairness_diff
)
```

根据配置：
- `tickets`: 1.0（收集到ticket +1.0）
- `distance`: -0.1（每米成本 -0.1）
- `conflict`: -0.5（冲突惩罚）
- `fairness`: -0.2（公平性变化）

### **你的图表显示**
- **值范围**: 20.0 到 21.2
- **模式**: 与`solved_tickets`高度相关

### **为什么是20-21？**
让我们分解一下：
```
如果收集到ticket (solved_tickets=1):
  reward ≈ 1.0 (ticket奖励) + 20.0 (基础移动) - 0.1*200 ≈ 21.0

如果没有ticket (solved_tickets=0):
  reward ≈ 0 (无ticket) + 20.0 (基础移动) - 0.1*200 ≈ 20.0
```

**公式推导**:
- 基础移动奖励（不考虑ticket）: `-0.1 * 200 = -20`
- 但环境可能还有其他基础奖励或初始值
- 实际：`20.0 = 基础奖励 - 移动惩罚` 的平衡点
- 有ticket时：`21.0 = 20.0 + 1.0 (ticket奖励)`

### **与solved_tickets的关系**
- ✅ **高度相关**：当`solved_tickets=1`时，`reward_total`约为21.0
- ✅ **当`solved_tickets=0`时，`reward_total`约为20.0
- 差值 = 1.0，正好是ticket的奖励值

### **意义**
- 反映agent的行为是否有效（收集tickets）
- 奖励的变化直接对应任务的完成情况

---

## 📊 图表5: `fairness` (公平性指标)

### **定义**
- **英文名**: Fairness (Jain's Index Change)
- **中文名**: 公平性（Jain指数的变化）
- **类型**: 瞬时指标（Per-step metric）

### **含义**
多agent系统中，任务分配公平性的变化量。

### **计算公式**
```python
# 在top_env.py中
# 使用Jain's Fairness Index
jain_before = compute_jain_index(ticket_counts_before)
jain_after = compute_jain_index(ticket_counts_after)
fairness = jain_after - jain_before

# Jain指数计算:
# J(x1, x2, ..., xn) = (sum(xi))² / (n * sum(xi²))
# 范围: 0 (完全不公平) 到 1 (完全公平)
```

### **你的图表显示**
- **初始**: 剧烈波动（-0.4 到 0.4）
- **之后**: 快速收敛到 0
- **稳定期**: 保持在 0 附近

### **为什么初期波动大？**
1. **初始不平衡**: 开始时某个agent可能先收集到ticket，导致不公平
2. **快速调整**: 另一个agent也开始收集，公平性改善
3. **波动衰减**: 随着两个agent都开始工作，公平性趋于平衡

### **为什么稳定在0？**
- **Jain指数达到平衡**: 两个agent收集tickets的数量趋于相等
- **变化量为0**: 每一步的公平性变化很小（已经平衡）
- **或者**: 两个agent都没有收集tickets时（中期），公平性不变

### **意义**
- ✅ **协作良好**: 快速收敛到平衡，说明多agent协作有效
- ✅ **无长期不公平**: 不会出现某个agent垄断任务的情况
- ⚠️ **值=0**: 可能表示两种情况
  1. 两个agent任务分配均衡（好）
  2. 两个agent都没有任务（中期的情况）

---

## 📊 图表6: `cum_travel_cost` (累积旅行成本)

### **定义**
- **英文名**: Cumulative Travel Cost
- **中文名**: 累积旅行成本
- **类型**: 累积指标（Cumulative metric）

### **含义**
从episode开始到当前时间步，所有agent移动产生的总成本累加。

### **计算公式**
```python
cum_travel_cost = sum(travel_cost for all steps from 0 to current)
# 每步travel_cost = 200
# 所以 cum_travel_cost = step * 200
```

### **你的图表显示**
- **模式**: 完美线性增长
- **值**: 从0增长到24000（120步 × 200/步）

### **为什么是线性？**
- 每步成本固定（200）
- 线性增长 = 每步增加200

### **意义**
- ✅ **正常**: 表示agent在整个episode中持续移动
- ✅ **策略活跃**: agent没有停滞（如果停滞，累积成本会变平）
- 📊 **成本评估**: 用于评估策略的效率（总成本 vs 总收益）

### **优化方向**
理想情况下，希望：
- **更少的移动**（低cum_travel_cost）
- **更多的tickets**（高cum_tickets）
- **比值**: tickets/cost 越大越好（效率）

---

## 📊 隐藏但重要的指标

### `cum_tickets` (累积tickets) ⭐
- **定义**: 从开始到现在收集的总tickets数
- **你的值**: 最终45个
- **模式**: 三个阶段的阶梯增长
  - Step 0-30: 快速增长到26+
  - Step 30-105: 保持30不变
  - Step 105-120: 增长到45

### `cum_reward_total` (累积总奖励)
- **定义**: 所有步骤奖励的总和
- **你的值**: 2445.0
- **模式**: 持续增长，但增长率在中期变慢

---

## 🔍 图表之间的关系

### **相关性分析**

1. **`solved_tickets` ↔ `reward_total`**
   - ✅ **强正相关**: solved_tickets=1 → reward≈21, solved_tickets=0 → reward≈20
   - 差值正好是ticket奖励值（1.0）

2. **`solved_tickets` ↔ `cum_tickets`**
   - ✅ **因果关系**: solved_tickets是增量，cum_tickets是累积
   - solved_tickets=1时，cum_tickets增加

3. **`travel_cost` ↔ `cum_travel_cost`**
   - ✅ **累积关系**: cum_travel_cost = 积分(travel_cost)
   - 因为travel_cost恒定，cum_travel_cost是线性

4. **`fairness` ↔ `solved_tickets`**
   - ⚠️ **间接相关**: 当有tickets被收集时，fairness可能会有波动
   - 当没有tickets时，fairness保持在0（因为任务分配没变化）

---

## 📈 如何解读整体表现？

### **好的信号** ✅
1. **solved_tickets有波动**: 说明环境有任务，agent在工作
2. **reward_total有变化**: 说明agent的行为产生了不同的结果
3. **cum_tickets持续增长**: 说明整体在收集tickets
4. **fairness快速收敛**: 说明多agent协作良好

### **需要关注的信号** ⚠️
1. **中期solved_tickets=0**: 75步没有收集，可能需要优化
2. **travel_cost恒定**: 可能策略过于固定，缺乏多样性
3. **fairness=0在中期**: 可能是因为两个agent都没有任务（而不是平衡）

### **性能评估**
```
效率指标 = cum_tickets / cum_travel_cost
        = 45 / 24000
        = 0.001875 tickets/米

或者：
平均每ticket的成本 = 24000 / 45 = 533.3 米/票

是否可以接受？取决于：
- 网格大小（6x6）
- Violation分布
- Agent数量（2个）
```

---

## 🎯 总结：每个图表的"故事"

1. **`travel_cost`**: Agent每步都在移动，成本固定（200米）
2. **`step`**: 时间正常流逝（120分钟）
3. **`solved_tickets`**: ⭐ **核心故事** - Agent在初期和后期的活跃期成功收集tickets，中期有停滞
4. **`reward_total`**: 奖励随任务完成情况波动（有ticket≈21，无ticket≈20）
5. **`fairness`**: 多agent协作良好，公平性快速收敛
6. **`cum_travel_cost`**: Agent在整个episode中持续移动，总成本线性累积

**整体故事**：
> "两个agent从不同起点出发，在初期快速收集了附近的violations（26个tickets）。然后需要时间移动到新区域，在这75步中无法收集到新violations。最后到达violations集中的区域，再次开始高效收集（15个tickets）。整个过程成本稳定，多agent协作公平。"

---

## 📚 参考

- 奖励权重配置: `configs/greedy.yaml`
- 环境实现: `src/martsim/env/top_env.py`
- 日志计算: `scripts/run_greedy.py`

