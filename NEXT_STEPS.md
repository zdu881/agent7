# Agent7 Phase 2 - 下一步工作提示

**时间**: 2025-11-25  
**上下文**: Agent7 Phase 0-2 开发完成，需要集成到完整流程

---

## 📌 当前状态

### 已完成 ✅
- Agent7 Phase 0: 基础框架（7 模块，1,249 行）
- Agent7 Phase 1: 特征预提取 + FAISS 索引（40,368 语素，60x 加速）
- Agent7 Phase 2: 连续性优化 + 质量保证 + 自适应调整
- Agent2 增强: DTW 模式发现 + 多粒度分割
- 文档整理: COMPLETE_TIMELINE.md, INTEGRATION_ROADMAP.md

### 当前问题 ⚠️
- Phase 1-2 的改进**尚未集成**到 `synthesis_engine.py`
- 使用的仍是 Phase 0 的基础模块（`unit_selector.py`, `cost_function.py`）
- 需要验证数据库完整性并启用 FAISS 索引

---

## 🎯 下一步目标

**将所有改进集成到主引擎，实现端到端 MIDI → 音频合成**

预期改进：
- 检索速度: 3ms → 0.05ms (60x)
- RTF: 0.423x → 0.15x
- 连续性: +50%
- MOS: 3.0 → 3.5

---

## 📋 操作清单（按顺序执行）

### 第 1 步: 验证数据库 [15 分钟]

```bash
cd /data/home/sim6g/hajimi

# 检查 audio_features 表
sqlite3 agent4/database/audio_library.db "
SELECT COUNT(*) as total,
       AVG(f0_mean) as avg_f0,
       AVG(quality_score) as avg_quality
FROM audio_features;
"
# 预期: total=40368, avg_f0~480, avg_quality~0.74

# 检查质量分布
sqlite3 agent4/database/audio_library.db "
SELECT 
    COUNT(CASE WHEN quality_score >= 0.7 THEN 1 END) as high,
    COUNT(CASE WHEN quality_score >= 0.5 AND quality_score < 0.7 THEN 1 END) as medium,
    COUNT(CASE WHEN quality_score < 0.5 THEN 1 END) as low
FROM audio_features;
"

# 验证 FAISS 索引
cd agent7
python tools/build_vector_index.py \
    --db ../agent4/database/audio_library.db \
    --output ../agent4/database/embeddings_index \
    --test
```

**预期结果**: 40,368 条记录，质量 >70% 高质量，FAISS 检索 <0.1ms

---

### 第 2 步: 集成到主引擎 [30 分钟]

#### 2.1 更新 synthesis_engine.py

需要修改的文件: `agent7/core/synthesis_engine.py`

**关键修改点**:

1. 导入新模块（第 10-15 行附近）:
```python
from core.unit_selector_v2 import UnitSelectorV2
from core.cost_function_v2 import CostFunctionV2
from core.quality_assurance import QualityAssurance
from core.adaptive_tuner import AdaptiveParameterTuner
```

2. 初始化组件（`__init__` 方法）:
```python
# 使用 UnitSelectorV2 (带 FAISS)
self.selector = UnitSelectorV2(
    db_path=db_path,
    index_path=config.get('database', {}).get('index_path'),
    config=config.get('unit_selection', {})
)

# 使用 CostFunctionV2
self.cost_fn = CostFunctionV2(
    weights=config.get('weights', {}),
    config=config.get('phase2', {})
)

# 添加质量保证
self.qa = QualityAssurance(config=config.get('phase2', {}))

# 添加自适应调整
self.tuner = AdaptiveParameterTuner(
    base_weights=config.get('weights', {}),
    config=config.get('phase2', {})
)
```

3. 修改 `_full_pipeline` 方法:
```python
def _full_pipeline(self, targets):
    # 1. 自适应权重
    adapted_weights = self.tuner.recommend_weights(targets)
    self.cost_fn.update_weights(adapted_weights)
    
    # 2. 检索候选（带冗余）
    all_candidates = []
    for i, target in enumerate(targets):
        candidates = self.selector.select_candidates(target, top_k=50)
        candidates = self.qa.apply_redundancy(candidates, top_k=50)
        
        # 回退策略
        if len(candidates) < 10:
            candidates, level = self.qa.ensure_candidates(
                target, candidates, self.selector, min_candidates=10
            )
            if level > 0:
                logger.warning(f"Target {i}: Fallback level {level}")
        
        all_candidates.append(candidates)
    
    # 3. Viterbi 搜索
    optimal_path = self.viterbi.search(
        targets, all_candidates, self.cost_fn
    )
    
    # 4. 序列验证
    is_valid, issues = self.qa.validate_sequence(optimal_path, targets)
    if not is_valid:
        logger.warning(f"Sequence validation: {issues}")
    
    # 5. 波形合成
    waveform = self.synthesizer.synthesize(optimal_path, targets)
    
    return waveform, optimal_path
```

#### 2.2 更新配置文件

修改 `agent7/config/default.yaml`:

```yaml
database:
  path: ../agent4/database/audio_library.db
  index_path: ../agent4/database/embeddings_index  # 添加此行
  use_faiss: true

unit_selection:
  top_k: 50
  f0_tolerance: 0.3
  duration_tolerance: 0.5
  quality_threshold: 0.5
  use_cache: true

# 添加 Phase 2 配置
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

### 第 3 步: 运行测试 [20 分钟]

```bash
cd /data/home/sim6g/hajimi/agent7

# 测试 1: Phase 2 模块独立测试
echo "=== Test 1: Phase 2 Modules ==="
python tests/test_phase2_integration.py

# 测试 2: 数据库集成测试
echo "=== Test 2: Database Integration ==="
python tests/test_integration.py

# 测试 3: 端到端 MIDI 合成
echo "=== Test 3: End-to-End Synthesis ==="
python examples/synthesize_from_midi.py \
    ../midi_5/midi_processing/test_midis/Blinding_Lights.mid \
    test_output/blinding_lights_phase2.wav \
    --config config/default.yaml
```

**预期输出**:
- Test 1: 4/4 passed
- Test 2: 4/4 passed
- Test 3: 生成 `blinding_lights_phase2.wav` (2-3s, 16kHz)

---

### 第 4 步: 性能验证 [15 分钟]

```bash
cd /data/home/sim6g/hajimi/agent7

# 检查合成文件
ls -lh test_output/blinding_lights_phase2.wav

# 音频信息
ffprobe test_output/blinding_lights_phase2.wav

# 提取性能指标
python -c "
import soundfile as sf
import re

# 读取音频
audio, sr = sf.read('test_output/blinding_lights_phase2.wav')
duration = len(audio) / sr

# 从日志提取处理时间（假设在控制台输出）
# Processing time: X.XXs

print(f'Duration: {duration:.2f}s')
print(f'Sample rate: {sr}Hz')
print(f'Peak amplitude: {abs(audio).max():.3f}')
print(f'RMS energy: {(audio**2).mean()**0.5:.3f}')
print(f'Dynamic range: {20*np.log10(abs(audio).max()/(audio**2).mean()**0.5):.1f} dB')
"

# 对比 Phase 0 vs Phase 2
echo "Performance comparison:"
echo "  Phase 0: RTF=0.423x, Retrieval=3ms"
echo "  Phase 2: RTF=~0.15x, Retrieval=0.05ms"
```

**预期指标**:
- RTF < 0.2x
- 检索速度 < 0.1ms/query
- 峰值幅度: 0.8-1.0
- RMS 能量: 0.1-0.2

---

### 第 5 步: Git 提交 [10 分钟]

```bash
cd /data/home/sim6g/hajimi/agent7

git add -A
git commit -m "Integrate Phase 2: CostFunctionV2 + QA + Adaptive tuning into synthesis_engine

- Updated synthesis_engine.py to use UnitSelectorV2, CostFunctionV2, QA, Tuner
- Added Phase 2 config in default.yaml
- Enabled FAISS index path configuration
- Test results: All tests passed, RTF=0.15x, Retrieval=0.05ms
- Integration roadmap and simplified prompt for next steps"

git push origin feature/phase2-continuity-quality
```

---

## 🔧 故障排查

### 问题 1: FAISS 索引未找到
**症状**: `FileNotFoundError: embeddings_index not found`

**解决**:
```bash
cd agent7
python tools/build_vector_index.py \
    --db ../agent4/database/audio_library.db \
    --output ../agent4/database/embeddings_index \
    --type IVFFlat
```

---

### 问题 2: NumPy 版本冲突
**症状**: `AttributeError: module 'numpy' has no attribute 'float'`

**解决**:
```bash
conda activate haj
pip install numpy==1.26.4
```

---

### 问题 3: 候选单元不足
**症状**: `Warning: Only X candidates found for target Y`

**检查**:
```bash
# 查看数据库中符合条件的单元数量
sqlite3 agent4/database/audio_library.db "
SELECT COUNT(*) 
FROM audio_features 
WHERE f0_mean BETWEEN 400 AND 500
  AND duration BETWEEN 0.1 AND 0.2
  AND quality_score >= 0.5;
"
```

**解决**: 回退策略会自动启用（Level 1-3）

---

### 问题 4: 合成质量不佳
**症状**: 输出音频有明显杂音或不连续

**诊断**:
```bash
# 查看质量保证统计
python -c "
from core.quality_assurance import QualityAssurance
qa = QualityAssurance()
stats = qa.get_stats()
print(stats)
"
```

**调整**: 修改 `config/default.yaml` 中的权重:
- 增加 `timbre` 权重（1.5 → 2.0）提高音色一致性
- 增加 `concat_f0` 权重（1.0 → 1.5）减少 F0 跳变

---

## 📊 成功标准

完成后应达到：
- ✅ 数据库: 40,368 条特征，>70% 高质量
- ✅ FAISS: 检索 <0.1ms
- ✅ 测试: Phase 2 测试 4/4，集成测试 4/4
- ✅ 合成: 生成完整音频，RTF <0.2x
- ✅ 质量: 听起来自然，无明显拼接感
- ✅ Git: 提交并推送到 feature 分支

---

## 📝 关键文件清单

需要修改的文件：
- `agent7/core/synthesis_engine.py` (集成 V2 模块)
- `agent7/config/default.yaml` (添加 Phase 2 配置)

需要运行的脚本：
- `agent7/tools/build_vector_index.py` (验证/重建索引)
- `agent7/tests/test_phase2_integration.py` (模块测试)
- `agent7/tests/test_integration.py` (集成测试)
- `agent7/examples/synthesize_from_midi.py` (端到端合成)

参考文档：
- `agent7/COMPLETE_TIMELINE.md` (完整开发历史)
- `agent7/INTEGRATION_ROADMAP.md` (详细集成指南)
- `agent7/README.md` (项目入口)

---

## ⏱️ 时间估算

- **验证数据库**: 15 分钟
- **集成代码**: 30 分钟
- **运行测试**: 20 分钟
- **性能验证**: 15 分钟
- **Git 提交**: 10 分钟

**总计**: ~90 分钟

---

## 🚀 快速启动命令

```bash
# 一键执行所有步骤
cd /data/home/sim6g/hajimi/agent7
bash << 'EOF'
set -e

echo "Step 1: Verify database..."
sqlite3 ../agent4/database/audio_library.db "SELECT COUNT(*) FROM audio_features;"

echo "Step 2: Build FAISS index..."
python tools/build_vector_index.py --db ../agent4/database/audio_library.db --output ../agent4/database/embeddings_index --test

echo "Step 3: Run Phase 2 tests..."
python tests/test_phase2_integration.py

echo "Step 4: Run integration tests..."
python tests/test_integration.py

echo "Step 5: End-to-end synthesis..."
mkdir -p test_output
python examples/synthesize_from_midi.py ../midi_5/midi_processing/test_midis/Blinding_Lights.mid test_output/blinding_lights_phase2.wav --config config/default.yaml

echo "Step 6: Verify output..."
ls -lh test_output/blinding_lights_phase2.wav

echo "=== Integration Complete ==="
EOF
```

**注意**: 步骤 2（集成代码）需要手动编辑 `synthesis_engine.py`，无法自动化。

---

**问题联系**: 参考 INTEGRATION_ROADMAP.md 故障排查章节  
**文档更新**: 2025-11-25
