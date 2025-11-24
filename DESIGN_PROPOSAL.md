# Agent7: Unit Selection Synthesis Engine - 设计方案

## 1. 项目概述

Agent7 是 Hajimi-Synth 系统的核心合成引擎，负责基于单元选择的音频合成。它接收 MIDI 输入，从 Agent4 数据库检索语音形态，使用 Agent6 工具进行音频处理，最终生成高质量的歌声合成。

### 核心任务
- **单元选择**: 基于目标参数从数据库选择最佳语音单元
- **路径搜索**: 使用 Viterbi 算法找到最优单元序列
- **代价函数**: 计算目标代价和拼接代价
- **音频合成**: 调用 Agent6 工具链进行音高/时长调整和拼接
- **质量优化**: 平滑过渡、自然度增强

## 2. 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        Agent7 Engine                         │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐      ┌──────────────┐      ┌───────────┐ │
│  │   Target     │      │  Unit        │      │  Viterbi  │ │
│  │  Processor   │─────▶│  Selector    │─────▶│  Search   │ │
│  └──────────────┘      └──────────────┘      └───────────┘ │
│         │                     │                      │       │
│         │                     ▼                      ▼       │
│         │              ┌──────────────┐      ┌───────────┐ │
│         │              │    Cost      │      │  Optimal  │ │
│         │              │  Function    │      │   Path    │ │
│         │              └──────────────┘      └───────────┘ │
│         │                                            │       │
│         ▼                                            ▼       │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              Waveform Synthesizer                     │  │
│  │  ┌────────┐  ┌────────┐  ┌────────┐  ┌──────────┐  │  │
│  │  │ Pitch  │→│ Time   │→│ Concat │→│  Post-   │  │  │
│  │  │ Shift  │  │Stretch │  │        │  │ Process  │  │  │
│  │  └────────┘  └────────┘  └────────┘  └──────────┘  │  │
│  └──────────────────────────────────────────────────────┘  │
│                             │                                │
└─────────────────────────────┼────────────────────────────────┘
                              ▼
                        Synthesized Audio
```

### 数据流

```
MIDI File (Agent5)
    │
    ▼
┌──────────────────┐
│ Target Generator │  → F0 curve, duration, phoneme sequence
└──────────────────┘
    │
    ▼
┌──────────────────┐
│ Database Query   │  → Agent4 search (top-K candidates)
└──────────────────┘
    │
    ▼
┌──────────────────┐
│ Cost Calculation │  → Target cost + Concatenation cost
└──────────────────┘
    │
    ▼
┌──────────────────┐
│ Viterbi Search   │  → Optimal unit sequence
└──────────────────┘
    │
    ▼
┌──────────────────┐
│ Audio Processing │  → Agent6 (pitch/time/concat)
└──────────────────┘
    │
    ▼
Final Waveform
```

## 3. 核心模块设计

### 3.1 Target Processor (target_processor.py)

**职责**: 处理目标规格（来自 MIDI + Agent5）

```python
class TargetProcessor:
    """处理合成目标规格"""
    
    def __init__(self, midi_data: MidiData, config: dict):
        self.midi_data = midi_data
        self.config = config
        
    def generate_target_sequence(self) -> List[TargetUnit]:
        """生成目标单元序列
        
        Returns:
            List of TargetUnit with:
            - phoneme: 音素标签
            - f0: 目标基频 (Hz)
            - duration: 目标时长 (s)
            - energy: 目标能量
            - context: 前后文信息
        """
        
    def extract_prosody_features(self) -> ProsodyFeatures:
        """提取韵律特征
        
        Returns:
            - f0_contour: 基频轮廓
            - energy_contour: 能量轮廓
            - tempo_curve: 速度曲线
            - vibrato_params: 颤音参数
        """
```

**关键功能**:
- MIDI note → F0 conversion (使用 Agent5 的 f0_generator)
- 时长规划（基于 tempo map）
- 音素序列生成（如果需要歌词）
- 韵律特征提取

### 3.2 Unit Selector (unit_selector.py)

**职责**: 从数据库检索候选单元

```python
class UnitSelector:
    """单元选择器：从数据库检索候选"""
    
    def __init__(self, db_interface: MorphemeSearchInterface):
        self.db = db_interface
        self.cache = {}  # 查询缓存
        
    def select_candidates(
        self,
        target: TargetUnit,
        top_k: int = 50
    ) -> List[CandidateUnit]:
        """为目标单元选择候选
        
        Args:
            target: 目标单元规格
            top_k: 返回前 K 个候选
            
        Returns:
            List of CandidateUnit with:
            - unit_id: 数据库中的唯一标识
            - audio_path: 音频文件路径
            - f0_mean: 原始平均 F0
            - duration: 原始时长
            - phoneme: 音素标签
            - features: 特征向量
        """
        
    def batch_select(
        self,
        targets: List[TargetUnit],
        top_k: int = 50
    ) -> List[List[CandidateUnit]]:
        """批量检索（性能优化）"""
```

**关键功能**:
- 调用 Agent4 database API
- FAISS 向量检索
- 多模态特征匹配（F0, duration, phoneme, timbre）
- 结果缓存与预加载

### 3.3 Cost Function (cost_function.py)

**职责**: 计算目标代价和拼接代价

```python
class CostFunction:
    """代价函数计算器"""
    
    def __init__(self, weights: dict):
        self.weights = weights  # 各特征权重
        
    def target_cost(
        self,
        target: TargetUnit,
        candidate: CandidateUnit
    ) -> float:
        """目标代价：候选单元与目标的匹配度
        
        Components:
        - F0 cost: |target.f0 - candidate.f0|
        - Duration cost: |target.dur - candidate.dur|
        - Phoneme cost: 0 if match else penalty
        - Context cost: 前后文匹配
        - Spectral cost: 音色距离
        
        Returns:
            Weighted sum of costs (lower is better)
        """
        
    def concatenation_cost(
        self,
        unit1: CandidateUnit,
        unit2: CandidateUnit
    ) -> float:
        """拼接代价：两个单元的平滑度
        
        Components:
        - Spectral discontinuity: 频谱突变
        - F0 discontinuity: 基频跳跃
        - Energy discontinuity: 能量突变
        - Phase coherence: 相位一致性
        
        Returns:
            Weighted sum of costs (lower is better)
        """
        
    def compute_cost_matrix(
        self,
        targets: List[TargetUnit],
        candidates: List[List[CandidateUnit]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """计算全局代价矩阵
        
        Returns:
            (target_costs, concat_costs)
            - target_costs: [N_targets, K_candidates]
            - concat_costs: [N_targets-1, K, K]
        """
```

**代价函数设计**:

1. **目标代价**:
   - F0 cost: `w1 * |f0_target - f0_candidate| / f0_target`
   - Duration cost: `w2 * |dur_target - dur_candidate| / dur_target`
   - Phoneme cost: `w3 * (0 if match else 1)`
   - Spectral cost: `w4 * cosine_distance(feat_target, feat_candidate)`

2. **拼接代价**:
   - Spectral discontinuity: `w5 * ||MFCC[i]_end - MFCC[i+1]_start||`
   - F0 discontinuity: `w6 * |f0[i]_end - f0[i+1]_start|`
   - Energy discontinuity: `w7 * |energy[i]_end - energy[i+1]_start|`

### 3.4 Viterbi Search (viterbi_search.py)

**职责**: 动态规划搜索最优路径

```python
class ViterbiSearch:
    """Viterbi 算法搜索最优单元序列"""
    
    def __init__(self, cost_function: CostFunction):
        self.cost_fn = cost_function
        
    def search(
        self,
        targets: List[TargetUnit],
        candidates: List[List[CandidateUnit]],
        beam_width: Optional[int] = None
    ) -> List[CandidateUnit]:
        """Viterbi 搜索
        
        Args:
            targets: 目标单元序列
            candidates: 每个目标的候选列表
            beam_width: Beam search 宽度（可选，用于加速）
            
        Returns:
            最优候选单元序列
        """
        
    def _forward_pass(self, ...):
        """前向传播：计算累积代价"""
        
    def _backward_pass(self, ...):
        """后向回溯：重构最优路径"""
        
    def _beam_prune(self, scores, beam_width):
        """Beam pruning 加速"""
```

**算法流程**:

```
1. 初始化：
   delta[0, k] = target_cost(target[0], candidate[0][k])
   
2. 前向传播（t = 1 to N-1）:
   for each candidate k at time t:
       delta[t, k] = min over j (
           delta[t-1, j] 
           + concat_cost(candidate[t-1][j], candidate[t][k])
           + target_cost(target[t], candidate[t][k])
       )
       psi[t, k] = argmin_j(...)
       
3. 回溯：
   best_k = argmin(delta[N-1, :])
   path[N-1] = best_k
   for t = N-2 down to 0:
       path[t] = psi[t+1, path[t+1]]
```

### 3.5 Waveform Synthesizer (waveform_synthesizer.py)

**职责**: 调用 Agent6 工具链生成最终波形

```python
class WaveformSynthesizer:
    """波形合成器：组装最终音频"""
    
    def __init__(self, config: dict):
        self.config = config
        
    def synthesize(
        self,
        unit_sequence: List[CandidateUnit],
        target_sequence: List[TargetUnit]
    ) -> np.ndarray:
        """合成最终音频
        
        Pipeline:
        1. Load audio segments from database
        2. Pitch shift (PSOLA) to match target F0
        3. Time stretch (WSOLA) to match target duration
        4. Concatenate with optimal splice points
        5. Post-processing (normalization, EQ, limiting)
        
        Returns:
            Synthesized waveform
        """
        
    def _load_segment(self, unit: CandidateUnit) -> np.ndarray:
        """从数据库加载音频片段"""
        
    def _adjust_pitch(
        self,
        audio: np.ndarray,
        src_f0: float,
        tgt_f0: float
    ) -> np.ndarray:
        """音高调整（调用 Agent6）"""
        
    def _adjust_duration(
        self,
        audio: np.ndarray,
        src_dur: float,
        tgt_dur: float
    ) -> np.ndarray:
        """时长调整（调用 Agent6）"""
        
    def _concatenate_all(
        self,
        segments: List[np.ndarray]
    ) -> np.ndarray:
        """拼接所有片段（调用 Agent6）"""
```

### 3.6 Synthesis Engine (synthesis_engine.py)

**职责**: 主引擎，协调所有模块

```python
class SynthesisEngine:
    """主合成引擎：协调所有模块"""
    
    def __init__(self, config_path: str):
        self.config = load_config(config_path)
        
        # 初始化所有组件
        self.db = MorphemeSearchInterface(self.config['database'])
        self.target_processor = TargetProcessor(self.config['target'])
        self.unit_selector = UnitSelector(self.db)
        self.cost_function = CostFunction(self.config['costs'])
        self.viterbi = ViterbiSearch(self.cost_function)
        self.synthesizer = WaveformSynthesizer(self.config['synthesis'])
        
    def synthesize_from_midi(
        self,
        midi_path: str,
        output_path: str,
        track_name: Optional[str] = None
    ) -> dict:
        """从 MIDI 文件合成音频
        
        Returns:
            Statistics dict with timing, quality metrics
        """
        
    def synthesize_from_targets(
        self,
        targets: List[TargetUnit],
        output_path: str
    ) -> dict:
        """从目标序列合成（高级 API）"""
        
    def _full_pipeline(self, targets):
        """完整合成流程"""
        # 1. 候选检索
        candidates = self.unit_selector.batch_select(targets, top_k=50)
        
        # 2. Viterbi 搜索
        optimal_units = self.viterbi.search(targets, candidates)
        
        # 3. 波形合成
        waveform = self.synthesizer.synthesize(optimal_units, targets)
        
        return waveform
```

## 4. 配置文件设计

### config.yaml

```yaml
# Agent7 配置文件

database:
  path: "/path/to/agent4/database/audio_library.db"
  cache_size: 1000
  preload: true

target:
  f0_interpolation: "smooth"  # step, linear, smooth
  vibrato_detection: true
  context_window: 2  # 前后各2个单元

unit_selection:
  top_k: 50
  use_cache: true
  parallel_query: true

costs:
  weights:
    f0: 1.0
    duration: 0.8
    phoneme: 2.0
    spectral: 1.5
    concat_spectral: 1.0
    concat_f0: 0.8
    concat_energy: 0.6
    
  thresholds:
    max_f0_deviation: 0.3  # 30% deviation
    max_duration_deviation: 0.5  # 50% deviation

viterbi:
  beam_width: null  # null for full search, int for beam search
  pruning_threshold: 100.0  # 剪枝阈值

synthesis:
  sample_rate: 16000
  pitch_shift_method: "psola"  # psola, phase_vocoder
  time_stretch_method: "wsola"  # wsola, phase_vocoder
  crossfade_duration: 0.01  # 10ms
  post_processing:
    normalize: true
    highpass_cutoff: 80.0
    limiter_threshold: 0.95

quality:
  enable_smoothing: true
  formant_preservation: true
  click_removal: true
```

## 5. 数据结构定义

```python
from dataclasses import dataclass
from typing import Optional, List
import numpy as np

@dataclass
class TargetUnit:
    """目标单元规格"""
    index: int
    phoneme: Optional[str]
    f0: float  # Hz
    duration: float  # seconds
    energy: Optional[float]
    start_time: float
    end_time: float
    context_prev: Optional[str] = None
    context_next: Optional[str] = None

@dataclass
class CandidateUnit:
    """候选单元（来自数据库）"""
    unit_id: str
    audio_path: str
    start_sample: int
    end_sample: int
    phoneme: Optional[str]
    f0_mean: float
    f0_std: float
    duration: float
    energy_mean: float
    features: np.ndarray  # 特征向量
    speaker_id: Optional[str] = None

@dataclass
class SynthesisResult:
    """合成结果"""
    waveform: np.ndarray
    sample_rate: int
    unit_sequence: List[CandidateUnit]
    target_sequence: List[TargetUnit]
    statistics: dict
```

## 6. 性能优化策略

### 6.1 候选检索优化
- **FAISS GPU 加速**: 向量检索 GPU 化
- **批量查询**: 一次查询所有目标
- **结果缓存**: LRU cache 缓存高频查询
- **预加载**: 启动时预加载常用单元

### 6.2 Viterbi 搜索优化
- **Beam Search**: 限制宽度减少计算量
- **剪枝**: 过滤高代价路径
- **并行化**: 多线程计算代价矩阵
- **近似算法**: Greedy search 作为 fallback

### 6.3 音频处理优化
- **分段处理**: 长音频分块合成
- **并行合成**: 多进程处理独立片段
- **内存管理**: 流式处理避免 OOM
- **缓存音频**: 缓存已加载的音频片段

## 7. 质量保证

### 7.1 平滑过渡
- **Crossfade**: 交叉淡化消除拼接痕迹
- **Splice optimization**: 最优拼接点搜索
- **Phase alignment**: 相位对齐
- **Click removal**: 爆音检测与去除

### 7.2 自然度增强
- **Formant preservation**: PSOLA 保持共振峰
- **Prosody smoothing**: 韵律平滑
- **Vibrato synthesis**: 颤音合成
- **Dynamic range**: 动态范围调整

### 7.3 错误处理
- **降级策略**: 搜索失败时使用贪心算法
- **边界检查**: 防止越界访问
- **音频验证**: 检测 NaN/Inf/Clipping
- **日志记录**: 详细错误日志

## 8. 测试计划

### 8.1 单元测试
- `test_target_processor.py`: 目标生成测试
- `test_unit_selector.py`: 候选检索测试
- `test_cost_function.py`: 代价计算测试
- `test_viterbi_search.py`: Viterbi 算法测试
- `test_waveform_synthesizer.py`: 波形合成测试

### 8.2 集成测试
- `test_full_pipeline.py`: 端到端测试
- `test_midi_synthesis.py`: MIDI 输入测试
- `test_quality_metrics.py`: 质量评估测试

### 8.3 性能测试
- `benchmark_viterbi.py`: 搜索速度测试
- `benchmark_synthesis.py`: 合成速度测试
- `profile_memory.py`: 内存使用分析

## 9. 使用示例

### 基本用法

```python
from agent7 import SynthesisEngine

# 初始化引擎
engine = SynthesisEngine(config_path="config.yaml")

# 从 MIDI 合成
result = engine.synthesize_from_midi(
    midi_path="input.mid",
    output_path="output.wav",
    track_name="Lead"
)

print(f"Synthesized {result['duration']:.2f}s audio")
print(f"Used {result['num_units']} units")
print(f"RTF: {result['rtf']:.2f}x")
```

### 高级用法

```python
# 自定义目标序列
targets = [
    TargetUnit(
        index=0,
        phoneme="a",
        f0=440.0,
        duration=0.5,
        energy=0.8,
        start_time=0.0,
        end_time=0.5
    ),
    # ... more targets
]

# 合成
result = engine.synthesize_from_targets(
    targets=targets,
    output_path="output.wav"
)

# 访问详细信息
for i, (target, unit) in enumerate(zip(
    result.target_sequence,
    result.unit_sequence
)):
    print(f"Unit {i}: {unit.unit_id}")
    print(f"  Target F0: {target.f0:.1f} Hz")
    print(f"  Actual F0: {unit.f0_mean:.1f} Hz")
    print(f"  Shift: {unit.f0_mean - target.f0:.1f} Hz")
```

## 10. 开发路线图

### Phase 1: 核心框架 (Week 1-2)
- [x] 项目结构搭建
- [ ] 数据结构定义
- [ ] Target Processor 实现
- [ ] Unit Selector 实现
- [ ] 基础测试

### Phase 2: 搜索算法 (Week 3-4)
- [ ] Cost Function 实现
- [ ] Viterbi Search 实现
- [ ] Beam Search 优化
- [ ] 算法验证测试

### Phase 3: 音频合成 (Week 5-6)
- [ ] Waveform Synthesizer 实现
- [ ] Agent6 集成
- [ ] 质量优化
- [ ] 端到端测试

### Phase 4: 优化与调优 (Week 7-8)
- [ ] 性能 profiling
- [ ] 并行化优化
- [ ] 参数调优
- [ ] 质量评估（PESQ, STOI）

### Phase 5: 文档与发布 (Week 9-10)
- [ ] API 文档
- [ ] 使用教程
- [ ] 示例代码
- [ ] 部署指南

## 11. 与其他 Agent 的接口

### Agent4 (Database)
```python
# 输入：查询参数
query = {
    'f0_range': (400, 500),
    'duration_range': (0.4, 0.6),
    'phoneme': 'a',
    'top_k': 50
}

# 输出：候选单元
candidates = agent4.search(query)
```

### Agent5 (MIDI Processing)
```python
# 输入：MIDI 文件
midi_data = agent5.parse_midi("input.mid")

# 输出：F0 序列
f0_sequence = agent5.generate_f0_sequence(midi_data)
```

### Agent6 (Audio Processing)
```python
# 输入：音频 + 参数
audio = agent6.psola_shift(audio, sr, semitones=3.0)
audio = agent6.wsola_stretch(audio, sr, rate=1.2)

# 输出：处理后音频
result = agent6.concatenate_segments(segments, sr)
```

## 12. 预期性能指标

- **实时倍数 (RTF)**: < 0.1x (10倍实时)
- **延迟**: < 500ms (初始化) + 合成时间
- **内存占用**: < 2GB (含数据库缓存)
- **音质指标**:
  - PESQ: > 3.5
  - STOI: > 0.85
  - MOS: > 3.8

## 13. 风险与挑战

### 技术风险
1. **拼接伪影**: 单元间不连续导致杂音
   - 缓解：优化代价函数，增强平滑算法
   
2. **搜索效率**: Viterbi 复杂度 O(N*K^2)
   - 缓解：Beam search, 并行化
   
3. **内存瓶颈**: 大量音频数据加载
   - 缓解：流式处理，LRU 缓存

### 质量风险
1. **自然度不足**: 机器感
   - 缓解：更好的韵律模型，更多训练数据
   
2. **音色不一致**: 多说话人混杂
   - 缓解：说话人过滤，音色归一化

---

## 附录 A: 参考文献

1. Hunt, A. J., & Black, A. W. (1996). "Unit selection in a concatenative speech synthesis system using a large speech database." *ICASSP*.

2. Taylor, P. (2009). "Text-to-Speech Synthesis." Cambridge University Press.

3. Zen, H., et al. (2009). "Statistical parametric speech synthesis." *Speech Communication*.

4. Moulines, E., & Charpentier, F. (1990). "Pitch-synchronous waveform processing techniques for text-to-speech synthesis using diphones." *Speech Communication*.

---

**作者**: Hajimi-Synth Team  
**日期**: 2024-11-25  
**版本**: v1.0  
**状态**: 设计草案
