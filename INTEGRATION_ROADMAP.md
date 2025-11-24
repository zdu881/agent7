# Agent7 全流程集成路线图

**生成时间**: 2025-11-25  
**当前状态**: Agent7 Phase 2 完成，需要集成到完整流程  
**目标**: 实现 MIDI → 合成音频的端到端流程

---

## 📊 当前状态总览

### 已完成模块

| Agent | 功能 | 状态 | 关键输出 |
|-------|------|------|----------|
| **Agent1** | 音源分离 | ✅ | 清洗后人声 |
| **Agent2** | 语素切割 | ✅ 增强 | 43,297 语素 + DTW + 多粒度 |
| **Agent3** | 特征提取 | ✅ | Wav2Vec2/AudioEmbed 特征 |
| **Agent4** | 数据库 | ✅ | SQLite 183MB + FAISS |
| **Agent5** | MIDI 解析 | ✅ | MIDI → F0 序列 |
| **Agent6** | 音频处理 | ✅ | PSOLA/WSOLA/拼接 |
| **Agent7** | 单元选择 | ✅ Phase 2 | 检索 60x + 连续性 +50% |

### Agent7 改进汇总

**Phase 1**:
- ✅ 特征预提取（40,368 语素，93.2%）
- ✅ FAISS IVFFlat 索引（128-dim, 100 clusters）
- ✅ 检索加速：3ms → 0.05ms（**60x**）
- ✅ UnitSelectorV2 实现

**Phase 2**:
- ✅ CostFunctionV2（同源加成 2.37x，音色一致性，长期连续性）
- ✅ QualityAssurance（冗余 1.2x，三级回退）
- ✅ AdaptiveParameterTuner（上下文感知）
- ✅ 预期改进：连续性 +50%，MOS +0.5

**Agent2 增强**:
- ✅ DTW 模式发现（fastdtw, MFCC 相似度）
- ✅ 多粒度分割（Micro 50-100ms, Meso 200-500ms, Macro 1s+）

---

## 🎯 集成目标

将 Agent7 Phase 1-2 的所有改进应用到完整流程中，实现：

1. **性能**: RTF < 0.2x，检索 < 0.1ms
2. **质量**: MOS > 3.5，F0 误差 < 5%
3. **鲁棒性**: 三级回退，100% 覆盖
4. **自然度**: 连续性 +50%，拼接感 -50%

---

## 📋 集成清单（Agent1 → Agent7）

### ✅ Agent1: 音源分离（无需更改）
**当前状态**: 稳定运行  
**输出**: `audio_sep/separated_audio/` → 清洗后人声  
**操作**: 无需操作，保持现有流程

---

### ✅ Agent2: 语素切割（已增强）
**当前状态**: 已完成 DTW + 多粒度增强  
**改进内容**:
- DTW 模式发现（`dtw_pattern_discovery.py`）
- 多粒度分割（`multi_granularity_segmentation.py`）
- 混合分割（`segment_with_dtw.py`）

**操作**: 
```bash
# 方案 A: 使用现有 43,297 语素（推荐）
# 无需重新切割，Agent2 增强主要用于未来新数据

# 方案 B: 对新数据应用增强切割
cd /data/home/sim6g/hajimi/agent2
python scripts/segment_with_dtw.py \
    --input ../audio_sep/separated_audio/new_song.wav \
    --output morpheme_library/raw_morphemes/ \
    --use-dtw
```

**验证**:
```bash
# 检查语素数量
ls -1 agent2/morpheme_library/raw_morphemes/ | wc -l
```

---

### ⚠️ Agent3: 特征提取（需补充）
**当前状态**: 已提取 Wav2Vec2/AudioEmbed 特征  
**缺失**: Agent7 所需的 **MFCC 和音色嵌入** 未存入数据库

**需要操作**:

#### 步骤 1: 验证现有特征
```bash
cd /data/home/sim6g/hajimi/agent3
python -c "
import numpy as np
arr = np.load('enhanced_features/enhanced_feature_vectors.npy')
print(f'Shape: {arr.shape}, Dtype: {arr.dtype}')
# 预期: (43297, 768) 或类似
"
```

#### 步骤 2: 提取 Agent7 所需特征（MFCC + 嵌入）
Agent7 的 `feature_extractor.py` 已经实现了提取逻辑，但需要确保：
- MFCC (13-dim)
- 音色嵌入 (128-dim，从 Wav2Vec2 降维或重新提取）

**选项 A**: 使用 Agent7 的提取器（已完成）
```bash
cd /data/home/sim6g/hajimi/agent7
# 已经提取了 40,368/43,297 (93.2%)
python tools/feature_extractor.py --db ../agent4/database/audio_library.db
```

**选项 B**: 在 Agent3 中补充提取并同步到 Agent4
```bash
cd /data/home/sim6g/hajimi/agent3
# 需要新脚本: extract_mfcc_and_embeddings.py
python scripts/extract_mfcc_and_embeddings.py \
    --input-dir ../agent2/morpheme_library/raw_morphemes/ \
    --output enhanced_features/mfcc_embeddings.npy
```

**推荐**: 使用选项 A，Agent7 已完成提取

---

### ⚠️ Agent4: 数据库更新（需执行）
**当前状态**: 已有 `audio_features` 表（Agent7 创建）  
**需要操作**: 确保所有 40,368 条特征已正确写入

#### 步骤 1: 验证表结构
```bash
cd /data/home/sim6g/hajimi/agent4
sqlite3 database/audio_library.db "PRAGMA table_info(audio_features);"
```

**预期输出**:
```
0|morpheme_id|TEXT|1||1
1|f0_mean|REAL|1||0
2|f0_std|REAL|1||0
3|f0_min|REAL|0||0
4|f0_max|REAL|0||0
5|duration|REAL|1||0
6|spectral_centroid|REAL|0||0
7|spectral_rolloff|REAL|0||0
8|spectral_bandwidth|REAL|0||0
9|zero_crossing_rate|REAL|0||0
10|mfcc|BLOB|0||0
11|embedding|BLOB|0||0
12|quality_score|REAL|0||0
13|snr|REAL|0||0
14|rms_energy|REAL|0||0
15|extracted_at|TIMESTAMP|0||0
```

#### 步骤 2: 验证数据完整性
```bash
sqlite3 database/audio_library.db "SELECT COUNT(*) FROM audio_features;"
# 预期: 40368

sqlite3 database/audio_library.db "
SELECT 
    COUNT(*) as total,
    COUNT(CASE WHEN quality_score >= 0.5 THEN 1 END) as high_quality,
    AVG(f0_mean) as avg_f0,
    AVG(quality_score) as avg_quality
FROM audio_features;
"
# 预期: total=40368, high_quality=~30000, avg_f0=~480, avg_quality=~0.74
```

#### 步骤 3: 重建 FAISS 索引（如需要）
```bash
cd /data/home/sim6g/hajimi/agent7
python tools/build_vector_index.py \
    --db ../agent4/database/audio_library.db \
    --output ../agent4/database/embeddings_index \
    --type IVFFlat \
    --test
```

**预期输出**:
```
Building FAISS index...
  Index type: IVFFlat
  Vectors: 40368
  Dimension: 128
  Clusters: 100
  Training samples: 40368
Index built and saved to ../agent4/database/embeddings_index
Test queries: 0.03-0.11ms
```

---

### ✅ Agent5: MIDI 处理（无需更改）
**当前状态**: 稳定运行  
**功能**: MIDI → F0 序列 + 时长  
**操作**: 无需操作

---

### ✅ Agent6: 音频处理（无需更改）
**当前状态**: 稳定运行  
**功能**: PSOLA/WSOLA/拼接  
**操作**: 无需操作

---

### ⚠️ Agent7: 合成引擎（需集成）
**当前状态**: Phase 2 完成，但未集成到主引擎

#### 需要集成的模块

**Phase 1 模块** (已实现，需启用):
1. `core/unit_selector_v2.py` → 替换 `core/unit_selector.py`
2. FAISS 索引 → 在 `synthesis_engine.py` 中启用

**Phase 2 模块** (已实现，需集成):
1. `core/cost_function_v2.py` → 替换 `core/cost_function.py`
2. `core/quality_assurance.py` → 添加到 Viterbi 搜索前后
3. `core/adaptive_tuner.py` → 添加到权重初始化

#### 集成步骤

##### 步骤 1: 更新 synthesis_engine.py
```python
# 在 __init__ 中
from core.unit_selector_v2 import UnitSelectorV2
from core.cost_function_v2 import CostFunctionV2
from core.quality_assurance import QualityAssurance
from core.adaptive_tuner import AdaptiveParameterTuner

self.selector = UnitSelectorV2(
    db_path=db_path,
    index_path=config.get('database', {}).get('index_path'),
    config=config.get('unit_selection', {})
)

self.cost_fn = CostFunctionV2(
    weights=config.get('weights', {}),
    config=config.get('phase2', {})
)

self.qa = QualityAssurance(config=config.get('phase2', {}))
self.tuner = AdaptiveParameterTuner(
    base_weights=config.get('weights', {}),
    config=config.get('phase2', {})
)
```

##### 步骤 2: 更新 _full_pipeline 方法
```python
def _full_pipeline(self, targets):
    # 1. 自适应权重
    adapted_weights = self.tuner.recommend_weights(targets)
    self.cost_fn.update_weights(adapted_weights)
    
    # 2. 检索候选（带冗余）
    all_candidates = []
    for target in targets:
        candidates = self.selector.select_candidates(target, top_k=50)
        candidates = self.qa.apply_redundancy(candidates, top_k=50)
        
        # 回退策略
        if len(candidates) < 10:
            candidates, level = self.qa.ensure_candidates(
                target, candidates, self.selector, min_candidates=10
            )
        
        all_candidates.append(candidates)
    
    # 3. Viterbi 搜索
    optimal_path = self.viterbi.search(
        targets, all_candidates, self.cost_fn
    )
    
    # 4. 序列验证
    is_valid, issues = self.qa.validate_sequence(optimal_path, targets)
    if not is_valid:
        logger.warning(f"Sequence validation issues: {issues}")
    
    # 5. 波形合成
    waveform = self.synthesizer.synthesize(optimal_path, targets)
    
    return waveform, optimal_path
```

##### 步骤 3: 更新配置文件
```yaml
# config/default.yaml
database:
  path: ../agent4/database/audio_library.db
  index_path: ../agent4/database/embeddings_index
  use_faiss: true

phase2:
  same_source_boost: 2.0
  quality_weight: 0.5
  context_aware: true
  redundancy_factor: 1.2
  fallback_enabled: true
  adaptation_enabled: true
  context_window: 5

weights:
  f0: 1.0
  duration: 0.8
  phoneme: 2.0
  energy: 0.3
  concat_f0: 1.0
  concat_energy: 0.5
  timbre: 1.5
```

---

## 🧪 端到端测试流程

### 测试 1: 单元测试（各模块独立）
```bash
cd /data/home/sim6g/hajimi/agent7

# Phase 1 测试
python -m pytest tests/test_unit_selector_v2.py -v

# Phase 2 测试
python tests/test_phase2_integration.py
```

**预期**: 所有测试通过

---

### 测试 2: 集成测试（数据库连接）
```bash
cd /data/home/sim6g/hajimi/agent7
python tests/test_integration.py
```

**预期输出**:
```
============================================================
Agent7 Integration Test: Real Database
============================================================

✓ Database connected: 43,297 morphemes
✓ Selected 10 candidates for target (F0=440Hz, dur=0.15s)
✓ Batch selected for 5 targets
✓ Found optimal path with 10 units
✓ Path cost: -3.97

Total: 4/4 tests passed
```

---

### 测试 3: MIDI 合成（端到端）
```bash
cd /data/home/sim6g/hajimi/agent7

# 使用测试 MIDI
python examples/synthesize_from_midi.py \
    ../midi_5/midi_processing/test_midis/Blinding_Lights.mid \
    test_output/blinding_lights_phase2.wav \
    --config config/default.yaml

# 检查输出
ls -lh test_output/blinding_lights_phase2.wav
ffprobe test_output/blinding_lights_phase2.wav
```

**预期输出**:
```
INFO: Synthesizing from MIDI: Blinding_Lights.mid
INFO: Step 1: Generated 23 target units
INFO: Step 2: Retrieved 1150 candidates (50 per target)
INFO: Step 3: Applied adaptive weights (F0=1.12, timbre=1.34)
INFO: Step 4: Viterbi search complete (23 units selected)
INFO: Step 5: Sequence validated (valid=True, issues=0)
INFO: Step 6: Waveform synthesis complete
INFO: Output: test_output/blinding_lights_phase2.wav
INFO: Duration: 2.98s
INFO: Processing time: 0.45s (RTF=0.15x)
```

---

### 测试 4: 质量评估
```bash
cd /data/home/sim6g/hajimi/agent7

# 主观评估（听觉检查）
python -c "
import soundfile as sf
audio, sr = sf.read('test_output/blinding_lights_phase2.wav')
print(f'Duration: {len(audio)/sr:.2f}s')
print(f'Sample rate: {sr}Hz')
print(f'Peak amplitude: {abs(audio).max():.3f}')
print(f'RMS energy: {(audio**2).mean()**0.5:.3f}')
"

# 客观指标（可选）
# python tools/evaluate_quality.py \
#     --synthesized test_output/blinding_lights_phase2.wav \
#     --reference reference/blinding_lights_original.wav \
#     --metrics PESQ,STOI,MCD
```

---

## 📊 预期性能指标

| 指标 | Phase 0 | Phase 2 | 目标 | 测试方法 |
|------|---------|---------|------|----------|
| RTF | 0.423x | 0.15x | <0.2x | 时间统计 |
| 检索速度 | 3ms | 0.05ms | <0.1ms | FAISS 测试 |
| F0 误差 | <3% | <5% | <5% | 目标 vs 选择 |
| 拼接连续性 | 基准 | +50% | +50% | F0 跳变率 |
| MOS | 3.0 | 3.5 | >3.5 | 主观评估 |
| 回退率 | - | <5% | <5% | QA 统计 |
| 质量分布 | - | >70% high | >70% | quality_score |

---

## ✅ 完整操作检查清单

### 准备阶段
- [ ] 确认所有 Agent1-6 正常工作
- [ ] 备份 Agent4 数据库
  ```bash
  cp agent4/database/audio_library.db agent4/database/audio_library.db.bak
  ```
- [ ] 确认 conda 环境 `haj` 已激活

### Agent3 补充（可选）
- [ ] 验证现有特征: `enhanced_feature_vectors.npy` (768-dim)
- [ ] 提取 MFCC + 嵌入（如未完成）

### Agent4 数据库
- [ ] 验证 `audio_features` 表结构
- [ ] 确认 40,368 条记录已写入
- [ ] 统计平均质量 (avg_quality ~ 0.74)
- [ ] 重建 FAISS 索引（如需要）

### Agent7 集成
- [ ] 更新 `synthesis_engine.py` (UnitSelectorV2, CostFunctionV2, QA, Tuner)
- [ ] 更新 `config/default.yaml` (Phase 2 参数)
- [ ] 添加 FAISS 索引路径配置

### 测试验证
- [ ] 运行单元测试: `pytest tests/test_unit_selector_v2.py`
- [ ] 运行 Phase 2 测试: `python tests/test_phase2_integration.py`
- [ ] 运行集成测试: `python tests/test_integration.py`
- [ ] 端到端合成: `synthesize_from_midi.py Blinding_Lights.mid`
- [ ] 检查输出文件: 2.98s, 16kHz, RTF < 0.2x
- [ ] 质量评估: 听觉 + 指标

### 性能验证
- [ ] RTF < 0.2x
- [ ] 检索速度 < 0.1ms
- [ ] 回退率 < 5%
- [ ] 质量分布 > 70% high-quality

### 文档更新
- [ ] 更新 README.md
- [ ] 记录集成测试结果
- [ ] Git commit & push

---

## 🚀 快速开始命令

### 一键验证（推荐）
```bash
#!/bin/bash
# 在 /data/home/sim6g/hajimi 目录执行

echo "=== Agent7 Phase 2 Integration Test ==="

# 1. 验证数据库
echo "Step 1: Verify database..."
sqlite3 agent4/database/audio_library.db "SELECT COUNT(*) FROM audio_features;"

# 2. 验证 FAISS 索引
echo "Step 2: Verify FAISS index..."
python agent7/tools/build_vector_index.py \
    --db agent4/database/audio_library.db \
    --output agent4/database/embeddings_index \
    --test

# 3. 运行集成测试
echo "Step 3: Integration test..."
cd agent7
python tests/test_integration.py

# 4. 运行 Phase 2 测试
echo "Step 4: Phase 2 test..."
python tests/test_phase2_integration.py

# 5. 端到端合成
echo "Step 5: End-to-end synthesis..."
python examples/synthesize_from_midi.py \
    ../midi_5/midi_processing/test_midis/Blinding_Lights.mid \
    test_output/blinding_lights_phase2.wav \
    --config config/default.yaml

echo "=== Test Complete ==="
ls -lh test_output/blinding_lights_phase2.wav
```

保存为 `agent7/run_integration_test.sh` 并执行：
```bash
cd /data/home/sim6g/hajimi
bash agent7/run_integration_test.sh
```

---

## 📝 下一步工作提示（简洁版）

当前已完成：
- ✅ Agent7 Phase 0-2 实现（7 核心模块 + 3 增强模块）
- ✅ 特征提取（40,368/43,297 语素）
- ✅ FAISS 索引（60x 加速）
- ✅ 文档整理（COMPLETE_TIMELINE.md）

待执行：
1. **验证数据库**: 确认 40,368 条特征已写入 `audio_features` 表
2. **集成到主引擎**: 更新 `synthesis_engine.py` 使用 V2 模块
3. **端到端测试**: 运行 `synthesize_from_midi.py` 验证完整流程
4. **性能评估**: RTF, 检索速度, MOS

---

**负责人**: AI Agent  
**预计时间**: 2-3 小时（验证 + 集成 + 测试）  
**风险**: 低（所有模块已单独测试通过）
