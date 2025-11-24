# Agent7 增强方案 - 连续性与质量保障

## 背景

基于用户需求评估，当前 Agent7 基础设计需要两方面增强：
1. **连续性偏好**：优先选择来自同一段原始录音的连续片段
2. **质量保障**：确保合成结果不是乱音

本文档描述增强方案，待基础方案实施完成后再考虑实施。

---

## 需求 1: 连续性偏好增强

### 问题描述

**场景**：用户希望 "哈基米南北路多" / "锕系噶哈雅库娜鲁" 等连续音频被优先选择

**当前缺陷**：
- 数据库 (Agent4) 中形态单元是离散的，缺少序列信息
- 代价函数不知道两个单元在原始录音中是否相邻
- 可能选择来自不同源的片段，导致音色、韵律不连贯

**示例**：
```
目标: "哈基米南北路多"

数据库有:
  - File A: "哈基米南北路多" (原始连续录音)
  - File B: "哈" (单独片段)
  - File C: "基" (单独片段)

当前算法: 可能选 B的"哈" + C的"基" + ...
         (每个单独匹配度高，但来自不同源)

期望算法: 应优先选 A 的连续片段
         (整体更自然，即使单个匹配度稍低)
```

### 解决方案

#### 1. Agent4 数据库 Schema 扩展

**新增字段**：

```sql
-- audio_morphemes 表扩展
ALTER TABLE audio_morphemes ADD COLUMN source_file TEXT;
ALTER TABLE audio_morphemes ADD COLUMN source_start_time REAL;  -- 在原始文件中的起始时间
ALTER TABLE audio_morphemes ADD COLUMN source_end_time REAL;    -- 在原始文件中的结束时间
ALTER TABLE audio_morphemes ADD COLUMN sequence_index INTEGER;  -- 在原始文件中的顺序
ALTER TABLE audio_morphemes ADD COLUMN prev_morph_id TEXT;      -- 前一个形态ID
ALTER TABLE audio_morphemes ADD COLUMN next_morph_id TEXT;      -- 后一个形态ID

-- 示例数据
INSERT INTO audio_morphemes VALUES (
    'morph_00027',                           -- id
    '/path/to/morph_00027.wav',              -- file_path
    0.35,                                     -- duration
    'vowel',                                  -- category
    0.92,                                     -- quality_score
    '/original/recording_001.wav',            -- source_file (新增)
    2.45,                                     -- source_start_time (新增)
    2.80,                                     -- source_end_time (新增)
    0,                                        -- sequence_index (新增)
    NULL,                                     -- prev_morph_id (新增)
    'morph_00028'                             -- next_morph_id (新增)
);

-- 为快速查询创建索引
CREATE INDEX idx_source_file ON audio_morphemes(source_file);
CREATE INDEX idx_sequence ON audio_morphemes(source_file, sequence_index);
CREATE INDEX idx_prev_next ON audio_morphemes(prev_morph_id, next_morph_id);
```

**数据重建脚本** (Agent4 增强):

```python
# scripts/rebuild_sequence_info.py

import sqlite3
from pathlib import Path
import librosa

def rebuild_sequence_metadata(db_path: str, original_audio_dir: str):
    """重建序列元数据
    
    扫描原始音频文件，为每个形态单元建立序列关系
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 获取所有形态单元
    morphemes = cursor.execute("""
        SELECT id, file_path FROM audio_morphemes ORDER BY id
    """).fetchall()
    
    # 按原始文件分组
    source_groups = {}
    for morph_id, file_path in morphemes:
        # 从文件路径推断原始源
        # 假设命名: morph_00027.wav 来自 recording_001.wav 的第27段
        source_file = infer_source_file(file_path, original_audio_dir)
        if source_file not in source_groups:
            source_groups[source_file] = []
        source_groups[source_file].append(morph_id)
    
    # 为每个源文件建立序列关系
    for source_file, morph_ids in source_groups.items():
        for idx, morph_id in enumerate(sorted(morph_ids)):
            prev_id = morph_ids[idx - 1] if idx > 0 else None
            next_id = morph_ids[idx + 1] if idx < len(morph_ids) - 1 else None
            
            cursor.execute("""
                UPDATE audio_morphemes
                SET source_file = ?,
                    sequence_index = ?,
                    prev_morph_id = ?,
                    next_morph_id = ?
                WHERE id = ?
            """, (source_file, idx, prev_id, next_id, morph_id))
    
    conn.commit()
    conn.close()
    print(f"✓ Rebuilt sequence metadata for {len(source_groups)} source files")
```

#### 2. Agent7 Cost Function 增强

**添加连续性奖励**：

```python
# agent7/cost_function.py

class CostFunction:
    def __init__(self, weights: dict):
        self.weights = weights
        # 新增：连续性奖励权重
        self.continuity_bonus_weight = weights.get('continuity_bonus', 5.0)
        
    def concatenation_cost(
        self,
        unit1: CandidateUnit,
        unit2: CandidateUnit
    ) -> float:
        """拼接代价（增强版）"""
        
        # 原有代价
        spectral_cost = self._spectral_discontinuity(unit1, unit2)
        f0_cost = self._f0_discontinuity(unit1, unit2)
        energy_cost = self._energy_discontinuity(unit1, unit2)
        
        base_cost = (
            self.weights['concat_spectral'] * spectral_cost +
            self.weights['concat_f0'] * f0_cost +
            self.weights['concat_energy'] * energy_cost
        )
        
        # ✅ 新增：连续性奖励
        continuity_bonus = self._compute_continuity_bonus(unit1, unit2)
        
        return base_cost - continuity_bonus  # 注意：bonus 是负代价
    
    def _compute_continuity_bonus(
        self,
        unit1: CandidateUnit,
        unit2: CandidateUnit
    ) -> float:
        """计算连续性奖励
        
        如果两个单元在原始录音中是连续的，给予大幅奖励
        """
        # 检查是否来自同一源文件且相邻
        if self._is_consecutive(unit1, unit2):
            # 完美连续：最大奖励
            return self.continuity_bonus_weight * 2.0
        
        elif self._is_from_same_source(unit1, unit2):
            # 同源但不相邻：中等奖励
            # 距离越近，奖励越大
            distance = abs(unit1.sequence_index - unit2.sequence_index)
            proximity_factor = 1.0 / (1.0 + distance)
            return self.continuity_bonus_weight * proximity_factor
        
        else:
            # 不同源：无奖励
            return 0.0
    
    def _is_consecutive(
        self,
        unit1: CandidateUnit,
        unit2: CandidateUnit
    ) -> bool:
        """检查两个单元是否在原始录音中连续"""
        return (
            unit1.source_file == unit2.source_file and
            unit1.next_morph_id == unit2.unit_id
        )
    
    def _is_from_same_source(
        self,
        unit1: CandidateUnit,
        unit2: CandidateUnit
    ) -> bool:
        """检查是否来自同一源文件"""
        return (
            unit1.source_file is not None and
            unit1.source_file == unit2.source_file
        )
```

**配置文件更新**：

```yaml
# config.yaml

costs:
  weights:
    # ... 原有权重 ...
    continuity_bonus: 5.0  # ✅ 新增：连续性奖励权重
    
  # ✅ 新增：连续性策略
  continuity:
    enable: true
    perfect_consecutive_bonus: 10.0  # 完美连续的奖励
    same_source_bonus: 5.0           # 同源的奖励
    max_distance_for_bonus: 5        # 最大距离仍给奖励
```

#### 3. Agent7 Unit Selector 增强

**上下文感知检索**：

```python
# agent7/unit_selector.py

class UnitSelector:
    def select_candidates(
        self,
        target: TargetUnit,
        top_k: int = 50,
        enable_context_expansion: bool = True
    ) -> List[CandidateUnit]:
        """候选检索（增强版）"""
        
        # 1. 基础检索
        base_candidates = self.db.search(target, top_k=top_k)
        
        if not enable_context_expansion:
            return base_candidates
        
        # 2. ✅ 新增：上下文扩展
        # 为每个候选单元，预加载其前后相邻的单元
        expanded_candidates = []
        seen_ids = set()
        
        for cand in base_candidates:
            # 加入候选本身
            if cand.unit_id not in seen_ids:
                expanded_candidates.append(cand)
                seen_ids.add(cand.unit_id)
            
            # 加入前一个单元（如果存在）
            if cand.prev_morph_id and cand.prev_morph_id not in seen_ids:
                prev_unit = self.db.get_by_id(cand.prev_morph_id)
                if prev_unit:
                    expanded_candidates.append(prev_unit)
                    seen_ids.add(prev_unit.unit_id)
            
            # 加入后一个单元（如果存在）
            if cand.next_morph_id and cand.next_morph_id not in seen_ids:
                next_unit = self.db.get_by_id(cand.next_morph_id)
                if next_unit:
                    expanded_candidates.append(next_unit)
                    seen_ids.add(next_unit.unit_id)
        
        return expanded_candidates
    
    def batch_select_with_lookahead(
        self,
        targets: List[TargetUnit],
        top_k: int = 50
    ) -> List[List[CandidateUnit]]:
        """批量检索 + 前瞻优化
        
        考虑后续目标，优先检索有连续性的候选
        """
        all_candidates = []
        
        for i, target in enumerate(targets):
            candidates = self.select_candidates(target, top_k=top_k)
            
            # ✅ 前瞻：如果当前候选有后续单元，且匹配下一个目标
            if i < len(targets) - 1:
                next_target = targets[i + 1]
                candidates = self._boost_candidates_with_good_continuation(
                    candidates, next_target
                )
            
            all_candidates.append(candidates)
        
        return all_candidates
    
    def _boost_candidates_with_good_continuation(
        self,
        candidates: List[CandidateUnit],
        next_target: TargetUnit
    ) -> List[CandidateUnit]:
        """提升有良好后续的候选的排名"""
        scored = []
        
        for cand in candidates:
            score = 0.0
            
            # 如果这个候选有后续单元
            if cand.next_morph_id:
                next_unit = self.db.get_by_id(cand.next_morph_id)
                if next_unit:
                    # 计算后续单元与下一个目标的匹配度
                    target_cost = self.cost_fn.target_cost(next_target, next_unit)
                    # 匹配度越好，当前候选得分越高
                    score = -target_cost  # 负代价 = 正得分
            
            scored.append((cand, score))
        
        # 按得分降序排列
        scored.sort(key=lambda x: x[1], reverse=True)
        return [cand for cand, _ in scored]
```

#### 4. CandidateUnit 数据结构扩展

```python
# agent7/data_structures.py

@dataclass
class CandidateUnit:
    """候选单元（扩展版）"""
    # 原有字段
    unit_id: str
    audio_path: str
    start_sample: int
    end_sample: int
    phoneme: Optional[str]
    f0_mean: float
    f0_std: float
    duration: float
    energy_mean: float
    features: np.ndarray
    speaker_id: Optional[str] = None
    
    # ✅ 新增：序列信息
    source_file: Optional[str] = None      # 原始录音文件
    source_start_time: Optional[float] = None  # 在原始文件中的起始时间
    source_end_time: Optional[float] = None    # 在原始文件中的结束时间
    sequence_index: Optional[int] = None       # 在原始文件中的顺序
    prev_morph_id: Optional[str] = None        # 前一个形态ID
    next_morph_id: Optional[str] = None        # 后一个形态ID
```

---

## 需求 2: 质量保障增强

### 问题描述

**目标**：确保最终合成结果不是乱音

**潜在风险**：
1. **过度音高变换**：target F0=880Hz, candidate F0=220Hz → 需变换+24半音 → 金属音
2. **音色不一致**：多说话人混杂 → 听起来像拼接怪
3. **韵律不自然**：碎片节奏不一致 → 断断续续
4. **音频伪影**：削波、爆音、噪声、NaN/Inf

### 解决方案

#### 1. 候选过滤增强

**添加质量约束**：

```python
# agent7/unit_selector.py

class UnitSelector:
    def __init__(self, db_interface, config: dict):
        self.db = db_interface
        self.config = config
        
        # ✅ 质量约束参数
        self.max_semitone_shift = config.get('max_semitone_shift', 12)  # ±1个八度
        self.max_duration_ratio = config.get('max_duration_ratio', 2.0)  # 0.5-2.0x
        self.min_duration_ratio = config.get('min_duration_ratio', 0.5)
        self.same_speaker_bonus = config.get('same_speaker_bonus', 2.0)
    
    def select_candidates(self, target: TargetUnit, top_k: int = 50):
        # 检索更多候选（因为会过滤掉一些）
        raw_candidates = self.db.search(target, top_k=top_k * 3)
        
        # ✅ 质量过滤
        filtered = []
        for cand in raw_candidates:
            # 1. 音高约束：限制变换范围
            if cand.f0_mean > 0 and target.f0 > 0:
                semitone_shift = 12 * np.log2(target.f0 / cand.f0_mean)
                if abs(semitone_shift) > self.max_semitone_shift:
                    continue  # 跳过需要过度变换的候选
            
            # 2. 时长约束：限制拉伸比例
            if cand.duration > 0 and target.duration > 0:
                duration_ratio = target.duration / cand.duration
                if duration_ratio < self.min_duration_ratio or \
                   duration_ratio > self.max_duration_ratio:
                    continue  # 跳过需要过度拉伸的候选
            
            # 3. 音色约束：惩罚跨说话人
            if hasattr(target, 'speaker_id') and target.speaker_id:
                if cand.speaker_id != target.speaker_id:
                    # 不完全排除，但增加代价
                    cand.target_cost_penalty = self.same_speaker_bonus
                else:
                    cand.target_cost_penalty = 0.0
            
            # 4. 质量约束：排除低质量片段
            if hasattr(cand, 'quality_score'):
                if cand.quality_score < 0.5:  # 质量分数 < 0.5
                    continue
            
            filtered.append(cand)
        
        # 返回过滤后的 top-k
        return filtered[:top_k]
```

**配置文件更新**：

```yaml
# config.yaml

unit_selection:
  top_k: 50
  
  # ✅ 质量约束
  quality_constraints:
    max_semitone_shift: 12        # 最大音高变换（半音）
    max_duration_ratio: 2.0       # 最大时长拉伸比例
    min_duration_ratio: 0.5       # 最小时长拉伸比例
    min_quality_score: 0.5        # 最低质量分数
    same_speaker_bonus: 2.0       # 同说话人奖励
```

#### 2. 音频处理约束

**添加安全检查**：

```python
# agent7/waveform_synthesizer.py

class WaveformSynthesizer:
    def __init__(self, config: dict):
        self.config = config
        # ✅ 处理限制
        self.max_pitch_shift_semitones = 12
        self.max_time_stretch_ratio = 2.0
        self.enable_validation = True
    
    def _adjust_pitch(
        self,
        audio: np.ndarray,
        src_f0: float,
        tgt_f0: float
    ) -> np.ndarray:
        """音高调整（带约束）"""
        
        # 计算变换量
        semitones = 12 * np.log2(tgt_f0 / src_f0)
        
        # ✅ 约束检查
        if abs(semitones) > self.max_pitch_shift_semitones:
            logging.warning(
                f"Pitch shift {semitones:.1f} semitones exceeds limit "
                f"{self.max_pitch_shift_semitones}, clamping"
            )
            semitones = np.clip(
                semitones,
                -self.max_pitch_shift_semitones,
                self.max_pitch_shift_semitones
            )
        
        # 执行变换
        shifted = psola_shift(audio, self.sr, semitones=semitones)
        
        # ✅ 验证输出
        if self.enable_validation:
            shifted = self._validate_audio(shifted, "pitch_shift")
        
        return shifted
    
    def _adjust_duration(
        self,
        audio: np.ndarray,
        src_dur: float,
        tgt_dur: float
    ) -> np.ndarray:
        """时长调整（带约束）"""
        
        # 计算拉伸比例
        rate = src_dur / tgt_dur
        
        # ✅ 约束检查
        if rate > self.max_time_stretch_ratio or rate < 1.0 / self.max_time_stretch_ratio:
            logging.warning(
                f"Time stretch rate {rate:.2f}x exceeds limit "
                f"{self.max_time_stretch_ratio}x, clamping"
            )
            rate = np.clip(rate, 1.0 / self.max_time_stretch_ratio, self.max_time_stretch_ratio)
        
        # 执行变换
        stretched = wsola_stretch(audio, self.sr, rate=rate)
        
        # ✅ 验证输出
        if self.enable_validation:
            stretched = self._validate_audio(stretched, "time_stretch")
        
        return stretched
    
    def _validate_audio(
        self,
        audio: np.ndarray,
        stage: str
    ) -> np.ndarray:
        """音频验证与修复"""
        
        # 1. 检查 NaN/Inf
        if np.any(~np.isfinite(audio)):
            logging.error(f"[{stage}] Audio contains NaN/Inf, replacing with zeros")
            audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 2. 检查静音
        max_abs = np.max(np.abs(audio))
        if max_abs < 1e-6:
            logging.error(f"[{stage}] Audio is nearly silent (max={max_abs})")
            raise ValueError("Output is silent")
        
        # 3. 检查削波
        if max_abs > 1.0:
            logging.warning(f"[{stage}] Clipping detected (max={max_abs:.2f}), normalizing")
            audio = audio / max_abs * 0.95
        
        return audio
    
    def synthesize(
        self,
        unit_sequence: List[CandidateUnit],
        target_sequence: List[TargetUnit]
    ) -> np.ndarray:
        """合成（带质量保障）"""
        
        try:
            # 主合成流程
            waveform = self._synthesize_impl(unit_sequence, target_sequence)
            
            # ✅ 最终验证
            waveform = self._final_quality_check(waveform)
            
            return waveform
            
        except Exception as e:
            logging.error(f"Synthesis failed: {e}")
            # ✅ 降级策略
            return self._fallback_synthesis(unit_sequence, target_sequence)
    
    def _final_quality_check(self, waveform: np.ndarray) -> np.ndarray:
        """最终质量检查"""
        
        # 验证基本属性
        waveform = self._validate_audio(waveform, "final")
        
        # ✅ 检测爆音
        clicks = self._detect_clicks(waveform)
        if len(clicks) > 0:
            logging.warning(f"Detected {len(clicks)} clicks, attempting removal")
            waveform = remove_clicks(waveform)
        
        # ✅ 后处理
        waveform = enhance_quality(
            waveform,
            self.sr,
            remove_dc=True,
            highpass=True,
            normalize=True,
            limit=True
        )
        
        return waveform
    
    def _detect_clicks(self, audio: np.ndarray) -> list:
        """爆音检测"""
        # 简单实现：检测突变
        diff = np.abs(np.diff(audio))
        threshold = np.percentile(diff, 99.9)
        clicks = np.where(diff > threshold * 3)[0]
        return clicks.tolist()
    
    def _fallback_synthesis(
        self,
        unit_sequence: List[CandidateUnit],
        target_sequence: List[TargetUnit]
    ) -> np.ndarray:
        """降级合成（简化版）"""
        logging.warning("Using fallback synthesis")
        
        # 简单拼接，不做音高/时长调整
        segments = []
        for unit in unit_sequence:
            audio, _ = sf.read(unit.audio_path)
            segments.append(audio)
        
        # 直接拼接（较长交叉淡化）
        result = concatenate_segments(segments, self.sr, crossfade_duration=0.05)
        
        return result
```

#### 3. 质量评估模块

**添加合成后评估**：

```python
# agent7/quality_assessment.py

import librosa
import numpy as np

def assess_synthesis_quality(
    waveform: np.ndarray,
    sr: int,
    target_sequence: List[TargetUnit]
) -> dict:
    """评估合成质量
    
    Returns:
        metrics: 质量指标字典
    """
    metrics = {}
    
    # 1. 基础指标
    metrics['duration'] = len(waveform) / sr
    metrics['max_amplitude'] = float(np.max(np.abs(waveform)))
    metrics['rms_energy'] = float(np.sqrt(np.mean(waveform**2)))
    
    # 2. 噪音检测
    noise_floor = np.percentile(np.abs(waveform), 10)
    metrics['noise_floor_db'] = 20 * np.log10(noise_floor + 1e-10)
    
    # 3. 爆音检测
    diff = np.abs(np.diff(waveform))
    threshold = np.percentile(diff, 99.9)
    clicks = np.where(diff > threshold * 3)[0]
    metrics['num_clicks'] = len(clicks)
    
    # 4. 频谱分析
    D = np.abs(librosa.stft(waveform))
    spectral_flatness = librosa.feature.spectral_flatness(S=D)
    metrics['spectral_flatness_mean'] = float(np.mean(spectral_flatness))
    
    # 5. 动态范围
    metrics['dynamic_range_db'] = 20 * np.log10(
        (np.percentile(np.abs(waveform), 95) + 1e-10) /
        (np.percentile(np.abs(waveform), 5) + 1e-10)
    )
    
    # 6. 质量评分（0-100）
    score = 100.0
    
    # 扣分项
    if metrics['noise_floor_db'] > -30:
        score -= 20  # 噪音过高
    if metrics['num_clicks'] > 10:
        score -= 15  # 爆音过多
    if metrics['spectral_flatness_mean'] > 0.8:
        score -= 10  # 频谱过平（噪声特征）
    if metrics['max_amplitude'] > 0.99:
        score -= 10  # 削波
    
    metrics['quality_score'] = max(0, score)
    
    # 7. 判断是否合格
    metrics['is_acceptable'] = (
        metrics['quality_score'] >= 60 and
        metrics['num_clicks'] < 20 and
        metrics['noise_floor_db'] < -20
    )
    
    return metrics


def generate_quality_report(metrics: dict) -> str:
    """生成可读的质量报告"""
    
    report = "=" * 60 + "\n"
    report += "合成质量评估报告\n"
    report += "=" * 60 + "\n\n"
    
    report += f"时长: {metrics['duration']:.2f}s\n"
    report += f"最大振幅: {metrics['max_amplitude']:.3f}\n"
    report += f"RMS 能量: {metrics['rms_energy']:.3f}\n"
    report += f"噪音底噪: {metrics['noise_floor_db']:.1f} dB\n"
    report += f"爆音数量: {metrics['num_clicks']}\n"
    report += f"频谱平坦度: {metrics['spectral_flatness_mean']:.3f}\n"
    report += f"动态范围: {metrics['dynamic_range_db']:.1f} dB\n\n"
    
    report += f"综合评分: {metrics['quality_score']:.0f}/100\n"
    
    if metrics['is_acceptable']:
        report += "✓ 质量合格\n"
    else:
        report += "✗ 质量不合格，建议重新合成\n"
        
        # 具体问题
        if metrics['noise_floor_db'] > -30:
            report += "  - 噪音过高\n"
        if metrics['num_clicks'] > 20:
            report += "  - 爆音过多\n"
        if metrics['spectral_flatness_mean'] > 0.8:
            report += "  - 频谱异常（疑似噪声）\n"
        if metrics['max_amplitude'] > 0.99:
            report += "  - 存在削波\n"
    
    report += "=" * 60 + "\n"
    
    return report
```

**集成到主引擎**：

```python
# agent7/synthesis_engine.py

class SynthesisEngine:
    def synthesize_from_midi(self, midi_path, output_path, track_name=None):
        # ... 合成流程 ...
        
        waveform = self._full_pipeline(targets)
        
        # ✅ 质量评估
        metrics = assess_synthesis_quality(waveform, self.sr, targets)
        
        # 生成报告
        report = generate_quality_report(metrics)
        logging.info(report)
        
        # 如果质量不合格，警告用户
        if not metrics['is_acceptable']:
            logging.warning("Synthesis quality is not acceptable!")
        
        # 保存
        sf.write(output_path, waveform, self.sr)
        
        return {
            'waveform': waveform,
            'quality_metrics': metrics,
            'quality_report': report
        }
```

---

## 实施计划

### Phase 0: 基础方案实施（当前优先）

按照原 `DESIGN_PROPOSAL.md` 实施：
1. 数据结构定义
2. Target Processor
3. Unit Selector（基础版）
4. Cost Function（基础版）
5. Viterbi Search
6. Waveform Synthesizer（基础版）
7. 基础测试

**预计时间**：4-6 周

---

### Phase 1: 连续性增强（基础方案完成后）

**Step 1.1: 数据库扩展**（2-3天）
- [ ] 修改 Agent4 schema，添加序列字段
- [ ] 编写 `rebuild_sequence_info.py` 脚本
- [ ] 重建数据库元数据
- [ ] 验证序列关系正确性

**Step 1.2: 代价函数增强**（2天）
- [ ] 实现 `_compute_continuity_bonus()`
- [ ] 实现 `_is_consecutive()` 和 `_is_from_same_source()`
- [ ] 更新配置文件
- [ ] 单元测试

**Step 1.3: 检索策略增强**（2-3天）
- [ ] 实现上下文扩展检索
- [ ] 实现 `batch_select_with_lookahead()`
- [ ] 性能优化（缓存）
- [ ] 集成测试

**Step 1.4: 验证**（1-2天）
- [ ] A/B 测试：增强版 vs 基础版
- [ ] 验证连续片段是否被优先选择
- [ ] 主观听感评测

**预计时间**：1-2 周

---

### Phase 2: 质量保障增强（连续性增强完成后）

**Step 2.1: 候选过滤**（1-2天）
- [ ] 实现质量约束过滤
- [ ] 配置参数调优
- [ ] 单元测试

**Step 2.2: 音频处理约束**（2-3天）
- [ ] 实现 `_validate_audio()`
- [ ] 添加约束检查到所有处理函数
- [ ] 实现降级策略
- [ ] 单元测试

**Step 2.3: 质量评估**（2天）
- [ ] 实现 `assess_synthesis_quality()`
- [ ] 实现 `generate_quality_report()`
- [ ] 集成到主引擎
- [ ] 测试

**Step 2.4: 综合验证**（2-3天）
- [ ] 大规模测试（100+ MIDI 文件）
- [ ] 质量统计分析
- [ ] 边界情况测试
- [ ] 参数调优

**预计时间**：1-2 周

---

## 配置参数建议

### 连续性参数

```yaml
costs:
  weights:
    continuity_bonus: 5.0  # 基础建议值
    
continuity:
  enable: true
  perfect_consecutive_bonus: 10.0  # 可调范围: 5.0-20.0
  same_source_bonus: 5.0           # 可调范围: 2.0-10.0
  max_distance_for_bonus: 5        # 可调范围: 3-10
```

**调优策略**：
- 如果仍然选择不连续的片段 → 增大 `perfect_consecutive_bonus`
- 如果过度偏好连续性导致音质下降 → 减小 bonus 值
- 通过 A/B 测试找到最佳平衡点

### 质量参数

```yaml
unit_selection:
  quality_constraints:
    max_semitone_shift: 12        # 可调范围: 6-18
    max_duration_ratio: 2.0       # 可调范围: 1.5-3.0
    min_duration_ratio: 0.5       # 可调范围: 0.3-0.7
    min_quality_score: 0.5        # 可调范围: 0.3-0.7
    
synthesis:
  validation:
    enable: true
    noise_floor_threshold_db: -30   # 可调范围: -40 to -20
    max_click_count: 20             # 可调范围: 10-50
    quality_score_threshold: 60     # 可调范围: 50-80
```

---

## 验证方法

### 连续性验证

**指标**：
1. **连续性使用率**: 选择的单元中，有多少比例是连续的
   ```python
   consecutive_pairs = sum(is_consecutive(u1, u2) for u1, u2 in zip(units[:-1], units[1:]))
   continuity_rate = consecutive_pairs / (len(units) - 1)
   ```

2. **同源率**: 选择的单元中，有多少来自同一源文件
   ```python
   same_source_pairs = sum(u1.source_file == u2.source_file for u1, u2 in zip(units[:-1], units[1:]))
   same_source_rate = same_source_pairs / (len(units) - 1)
   ```

3. **主观评测**: MOS（Mean Opinion Score）评分
   - 无增强版 vs 连续性增强版
   - 评测维度：自然度、流畅度、整体质量

### 质量验证

**客观指标**：
1. PESQ (Perceptual Evaluation of Speech Quality)
2. STOI (Short-Time Objective Intelligibility)
3. 噪音底噪 (SNR)
4. 动态范围

**主观指标**：
1. MOS 评分（1-5分）
2. 可接受率（A/B 测试中选择率）
3. 缺陷检测率（听众报告的问题数）

---

## 风险与缓解

### 风险 1: 连续性过度优化

**风险**：过度追求连续性，忽略目标匹配度，导致音质下降

**缓解**：
- 权重可配置，默认值保守（5.0）
- 添加 A/B 测试对比
- 允许用户关闭连续性优化

### 风险 2: 数据库重建成本

**风险**：重建序列元数据需要扫描所有原始音频，耗时长

**缓解**：
- 增量更新：只重建新增数据
- 离线处理：在服务器端预处理
- 缓存结果：将序列信息持久化

### 风险 3: 检索性能下降

**风险**：上下文扩展导致候选数量增加，Viterbi 搜索变慢

**缓解**：
- Beam search 限制搜索宽度
- 智能剪枝：提前过滤低质量候选
- 并行化：利用多核 CPU

---

## 总结

本增强方案解决两个关键需求：

1. **连续性偏好**：通过数据库序列信息 + 代价函数奖励 + 上下文感知检索，确保"哈基米南北路多"这样的连续音频被优先选择

2. **质量保障**：通过候选过滤 + 处理约束 + 输出验证 + 降级策略，确保合成结果不是乱音

**实施建议**：
- ✅ **先完成基础方案**（4-6周）
- ✅ **再实施连续性增强**（1-2周）
- ✅ **最后实施质量保障**（1-2周）
- ✅ **持续调优参数**（根据测试结果）

---

**文档版本**: v1.0  
**创建日期**: 2024-11-25  
**状态**: 待实施（基础方案完成后）
