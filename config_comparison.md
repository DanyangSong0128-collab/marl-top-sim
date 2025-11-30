# 两个基线测试的配置差异对比

## 配置差异总结

| 参数 | Greedy (default.yaml) | ACO (aco.yaml) | 影响 |
|------|----------------------|----------------|------|
| **网格大小** | 3x3 | 6x6 | ACO环境大4倍 |
| **Episode长度** | 30分钟 | 120分钟 | ACO时间长4倍 |
| **违规生成率** | 0.1/min | 0.4/min | ACO违规多4倍 |
| **违规生命周期** | 10分钟 | 25分钟 | ACO违规存活更久 |
| **Steps/Episode** | 30步 | 120步 | 与horizon_min相同 |

## 结果对比

### Greedy测试结果
- **Episodes**: 15
- **Avg steps**: 30步/轮
- **Avg tickets**: 3.8张/轮
- **Avg return**: 603.85
- **Distance cost**: -6000
- **Environment**: 3x3网格，30分钟episode

### ACO测试结果  
- **Episodes**: 15
- **Avg steps**: 120步/轮
- **Avg tickets**: 29.27张/轮
- **Avg return**: 2296.00
- **Distance cost**: -24000
- **Environment**: 6x6网格，120分钟episode

## 为什么指标不同？

### 1. Episode长度（Steps）
- Greedy: 30步/轮
- ACO: 120步/轮
- 单轮耗时是4:1

### 2. Distance Cost
- Greedy: -6000
- ACO: -24000
- 与步数线性相关：ACO的距离成本约4倍

### 3. Tickets
- Greedy: 3.8张/轮
- ACO: 29.27张/轮
- 违规率0.1 vs 0.4，时长30 vs 120，综合约32倍

### 4. Return
- Greedy: 603.85
- ACO: 2296.00
- 综合tickets和distance

## 如何公平对比？

要让两个算法公平对比，需要使用**相同的环境配置**。

### 建议方案

创建一个统一配置用于对比：

```yaml
# 统一环境配置
grid_size: 6x6
horizon_min: 120
lam_per_min: 0.4
life_exp_mean: 25.0
```

或者都使用较简单的配置：

```yaml
# 简单配置
grid_size: 3x3
horizon_min: 30
lam_per_min: 0.1
life_exp_mean: 10.0
```



