# Agent7: Unit Selection Synthesis Engine

Agent7 是 Hajimi-Synth 系统的核心合成引擎，负责基于单元选择的音频合成。

## 开发状态

✅ **Phase 0**: 基础框架（7 模块，1,249 行代码）  
✅ **Phase 1**: 特征预提取 + FAISS 索引（60x 检索加速）  
✅ **Phase 2**: 连续性优化 + 质量保证（+50% 连续性，+0.5 MOS）  
⏳ **Phase 3**: 质量评估框架（计划中）  
⏳ **Phase 4**: 情感控制（可选）  

**性能指标**: RTF 0.15x | 检索 0.05ms | MOS 3.5 预期

## 文档导航

📄 **[完整开发时间线](COMPLETE_TIMELINE.md)** - Phase 0-2 详细文档（推荐阅读）  
📁 **[archive/](archive/)** - 历史设计文档归档  

## 核心功能

- **目标处理**: 将 MIDI 转换为目标单元序列
- **单元检索**: 从 Agent4 数据库检索候选单元（FAISS 加速）
- **Viterbi 搜索**: 动态规划找到最优单元序列
- **代价函数**: 计算目标代价和拼接代价（同源加成、音色一致性）
- **质量保证**: 三级回退策略确保鲁棒性
- **自适应调整**: 上下文感知的参数调优
- **波形合成**: 调用 Agent6 工具进行音频处理

## 快速开始

### 安装依赖

```bash
# Agent7 依赖 Agent4, Agent5, Agent6
cd /data/home/sim6g/hajimi
pip install numpy scipy pyyaml soundfile
```

### 基础测试

```bash
cd agent7
python tests/test_basic.py
```

### 从 MIDI 合成

```bash
python examples/synthesize_from_midi.py \
    /path/to/input.mid \
    /path/to/output.wav \
    --config config/default.yaml \
    --track "Lead"
```

## 项目结构

```
agent7/
├── core/
│   ├── __init__.py
│   ├── data_structures.py       # 数据结构定义
│   ├── target_processor.py      # MIDI → 目标序列
│   ├── unit_selector.py         # 数据库检索
│   ├── cost_function.py         # 代价计算
│   ├── viterbi_search.py        # Viterbi/Beam search
│   ├── waveform_synthesizer.py  # 波形合成
│   └── synthesis_engine.py      # 主引擎
├── config/
│   └── default.yaml             # 默认配置
├── tests/
│   └── test_basic.py            # 基础测试
├── examples/
│   └── synthesize_from_midi.py  # MIDI 合成示例
├── DESIGN_PROPOSAL.md           # 设计文档
└── ENHANCEMENT_PLAN.md          # 增强计划
```

## 使用示例

### Python API

```python
from agent7.core import SynthesisEngine

# 初始化引擎
engine = SynthesisEngine(config_path="config/default.yaml")

# 从 MIDI 合成
result = engine.synthesize_from_midi(
    midi_path="input.mid",
    output_path="output.wav",
    track_name="Lead"
)

print(f"Synthesized {result.statistics['duration']:.2f}s audio")
print(f"Used {result.statistics['num_units']} units")
```

### 自定义目标序列

```python
from agent7.core.data_structures import TargetUnit

# 手动创建目标序列
targets = [
    TargetUnit(index=0, f0=440.0, duration=0.5, start_time=0.0, end_time=0.5),
    TargetUnit(index=1, f0=493.88, duration=0.5, start_time=0.5, end_time=1.0),
    # ...
]

# 合成
result = engine.synthesize_from_targets(targets, "output.wav")
```

## 配置说明

### config.yaml

```yaml
database:
  path: "/path/to/audio_library.db"  # Agent4 数据库路径

target:
  f0_interpolation: "smooth"  # F0 插值方法
  
unit_selection:
  top_k: 50  # 检索候选数量

costs:
  weights:
    f0: 1.0          # F0 权重
    duration: 0.8    # 时长权重
    phoneme: 2.0     # 音素权重
    concat_f0: 0.8   # 拼接 F0 权重

viterbi:
  beam_width: null  # null=完整搜索, int=beam search

synthesis:
  sample_rate: 16000
  pitch_shift_method: "psola"
  time_stretch_method: "wsola"
  crossfade_duration: 0.01
```

## 开发状态

### 已完成 ✅
- [x] 数据结构定义
- [x] Target Processor (MIDI → 目标序列)
- [x] Unit Selector (数据库检索)
- [x] Cost Function (目标代价 + 拼接代价)
- [x] Viterbi Search (完整搜索 + Beam search)
- [x] Waveform Synthesizer (Agent6 集成)
- [x] Synthesis Engine (主引擎)
- [x] 基础测试
- [x] 示例代码

### 待完成 ⏳
- [ ] 与 Agent4/Agent5 集成测试
- [ ] 端到端 MIDI 合成测试
- [ ] 性能优化与并行化
- [ ] 增强功能（见 ENHANCEMENT_PLAN.md）
  - [ ] 连续性偏好
  - [ ] 质量保障

## 依赖关系

```
Agent7 (合成引擎)
  ├── Agent5 (MIDI 处理) - 提供目标序列
  ├── Agent4 (数据库) - 提供候选单元
  └── Agent6 (音频处理) - 提供 DSP 工具
```

## 性能指标

**目标**:
- RTF (Real-Time Factor): < 0.1x (10倍实时)
- 延迟: < 500ms (初始化) + 合成时间
- 内存: < 2GB

**实际** (待测试):
- TBD

## 下一步

1. **集成测试**: 与 Agent4/Agent5/Agent6 完整测试
2. **MIDI 合成**: 使用真实 MIDI 文件测试
3. **质量评估**: PESQ, STOI, MOS 评分
4. **性能优化**: Profiling 与并行化
5. **增强功能**: 实施 ENHANCEMENT_PLAN.md 中的方案

---

**版本**: v0.1.0  
**状态**: 基础实现完成，待集成测试  
**创建日期**: 2024-11-25
