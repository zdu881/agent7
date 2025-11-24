# Agent7 增强方案实施计划

基于 `ENHANCEMENT_PLAN.md` 和 `AGENT8_ANALYSIS.md` 的分析，本文档提供详细的实施步骤。

---

## Phase 1: 数据库特征预提取 ⭐⭐⭐⭐⭐

**优先级**：🔥 最高  
**预期工作量**：40-60 小时  
**预期收益**：检索速度提升 6 倍，候选质量显著改善

### 1.1 数据库 Schema 扩展

创建新的特征表：

```sql
-- 音频特征表
CREATE TABLE audio_features (
    morpheme_id TEXT PRIMARY KEY,
    
    -- 基础声学特征
    f0_mean REAL NOT NULL,
    f0_std REAL NOT NULL,
    f0_min REAL,
    f0_max REAL,
    duration REAL NOT NULL,
    
    -- 频谱特征
    spectral_centroid REAL,
    spectral_rolloff REAL,
    spectral_bandwidth REAL,
    zero_crossing_rate REAL,
    
    -- MFCC 特征（13维）
    mfcc BLOB,  -- numpy array, shape (13,)
    
    -- 深度嵌入特征（128维）
    embedding BLOB,  -- numpy array, shape (128,)
    
    -- 质量与元数据
    quality_score REAL DEFAULT 0.8,
    snr REAL,  -- 信噪比
    rms_energy REAL,
    
    -- 时间戳
    extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    FOREIGN KEY (morpheme_id) REFERENCES audio_morphemes(id)
);

CREATE INDEX idx_f0_mean ON audio_features(f0_mean);
CREATE INDEX idx_duration ON audio_features(duration);
CREATE INDEX idx_quality ON audio_features(quality_score);
```

### 1.2 特征提取工具

创建 `agent7/tools/feature_extractor.py`：

```python
"""批量特征提取工具"""
import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm
import sqlite3

class FeatureExtractor:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.sr = 16000  # 目标采样率
        
    def extract_all(self):
        """提取所有音频的特征"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 获取所有音频文件
        rows = cursor.execute("""
            SELECT id, file_path FROM audio_morphemes
        """).fetchall()
        
        print(f"提取 {len(rows)} 个音频的特征...")
        
        for morpheme_id, file_path in tqdm(rows):
            try:
                features = self.extract_single(file_path)
                self.save_features(cursor, morpheme_id, features)
            except Exception as e:
                print(f"Failed: {morpheme_id} - {e}")
                
        conn.commit()
        conn.close()
        
    def extract_single(self, file_path: str) -> dict:
        """提取单个音频的特征"""
        # 加载音频
        audio, sr = librosa.load(file_path, sr=self.sr)
        
        # F0 提取（使用 PYIN）
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7')
        )
        f0_clean = f0[voiced_flag]
        
        # 基础特征
        features = {
            'duration': len(audio) / sr,
            'f0_mean': np.nanmean(f0_clean) if len(f0_clean) > 0 else 0,
            'f0_std': np.nanstd(f0_clean) if len(f0_clean) > 0 else 0,
            'f0_min': np.nanmin(f0_clean) if len(f0_clean) > 0 else 0,
            'f0_max': np.nanmax(f0_clean) if len(f0_clean) > 0 else 0,
        }
        
        # 频谱特征
        features['spectral_centroid'] = np.mean(
            librosa.feature.spectral_centroid(y=audio, sr=sr)
        )
        features['spectral_rolloff'] = np.mean(
            librosa.feature.spectral_rolloff(y=audio, sr=sr)
        )
        features['spectral_bandwidth'] = np.mean(
            librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        )
        features['zero_crossing_rate'] = np.mean(
            librosa.feature.zero_crossing_rate(audio)
        )
        
        # MFCC (13维)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        features['mfcc'] = np.mean(mfcc, axis=1)  # shape (13,)
        
        # 质量指标
        features['rms_energy'] = np.sqrt(np.mean(audio**2))
        features['snr'] = self.estimate_snr(audio)
        features['quality_score'] = self.compute_quality(features)
        
        # TODO: 深度嵌入（VGGish/PANNs）
        features['embedding'] = np.random.randn(128)  # 占位符
        
        return features
    
    def estimate_snr(self, audio: np.ndarray) -> float:
        """估算信噪比"""
        # 简单方法：使用前后10%作为噪声估计
        noise_samples = np.concatenate([
            audio[:len(audio)//10],
            audio[-len(audio)//10:]
        ])
        noise_power = np.mean(noise_samples**2)
        signal_power = np.mean(audio**2)
        
        if noise_power > 0:
            snr = 10 * np.log10(signal_power / noise_power)
            return max(0, min(snr, 60))  # clip to [0, 60]
        return 40.0
    
    def compute_quality(self, features: dict) -> float:
        """计算综合质量得分"""
        score = 1.0
        
        # F0 稳定性
        if features['f0_std'] > 0:
            f0_stability = 1 - min(features['f0_std'] / features['f0_mean'], 1.0)
            score *= (0.5 + 0.5 * f0_stability)
        
        # 能量
        if features['rms_energy'] < 0.01:
            score *= 0.5
        
        # SNR
        snr_factor = min(features.get('snr', 20) / 40, 1.0)
        score *= (0.7 + 0.3 * snr_factor)
        
        return np.clip(score, 0, 1)
```

### 1.3 FAISS 向量索引

创建 `agent7/tools/vector_index.py`：

```python
"""FAISS 向量索引构建"""
import faiss
import numpy as np
import pickle

class VectorIndex:
    def __init__(self, dimension: int = 128):
        self.dimension = dimension
        self.index = None
        self.id_map = []
        
    def build(self, embeddings: np.ndarray, ids: list):
        """构建索引"""
        # 使用 IVF + PQ 的混合索引
        quantizer = faiss.IndexFlatL2(self.dimension)
        self.index = faiss.IndexIVFPQ(
            quantizer,
            self.dimension,
            nlist=100,  # 聚类数
            m=8,        # PQ 子空间数
            nbits=8     # 每个子空间的 bits
        )
        
        # 训练
        self.index.train(embeddings)
        
        # 添加向量
        self.index.add(embeddings)
        
        # 保存 ID 映射
        self.id_map = ids
        
    def search(self, query: np.ndarray, k: int = 50):
        """搜索最近邻"""
        distances, indices = self.index.search(query, k)
        results = [self.id_map[i] for i in indices[0]]
        return results, distances[0]
    
    def save(self, path: str):
        """保存索引"""
        faiss.write_index(self.index, path + '.index')
        with open(path + '.ids', 'wb') as f:
            pickle.dump(self.id_map, f)
    
    def load(self, path: str):
        """加载索引"""
        self.index = faiss.read_index(path + '.index')
        with open(path + '.ids', 'rb') as f:
            self.id_map = pickle.load(f)
```

### 1.4 更新 UnitSelector

修改 `agent7/core/unit_selector.py` 使用预提取特征：

```python
class UnitSelector:
    def __init__(self, db, config: dict = None):
        self.db = db
        self.config = config or {}
        self.use_faiss = config.get('use_faiss', True)
        
        if self.use_faiss:
            from tools.vector_index import VectorIndex
            self.vector_index = VectorIndex()
            index_path = config.get('index_path', 'data/vector_index')
            self.vector_index.load(index_path)
    
    def select_candidates(self, target: TargetUnit, top_k: int = 50):
        """使用特征检索候选"""
        if self.use_faiss:
            return self._select_with_faiss(target, top_k)
        else:
            return self._select_with_db(target, top_k)
    
    def _select_with_faiss(self, target: TargetUnit, top_k: int):
        """使用 FAISS 检索"""
        # 构建查询向量（基于 target 特征）
        query = self._build_query_vector(target)
        
        # FAISS 搜索
        candidate_ids, distances = self.vector_index.search(query, k=top_k*2)
        
        # 从数据库获取详细信息
        candidates = []
        for morpheme_id, distance in zip(candidate_ids, distances):
            features = self.db.get_features(morpheme_id)
            
            # 过滤：F0 和 duration 在合理范围内
            if self._is_valid_candidate(target, features):
                candidate = self._create_candidate(morpheme_id, features)
                candidates.append(candidate)
                
            if len(candidates) >= top_k:
                break
        
        return candidates
    
    def _is_valid_candidate(self, target: TargetUnit, features: dict) -> bool:
        """验证候选是否有效"""
        # F0 范围检查
        if target.f0 > 0:
            f0_ratio = features['f0_mean'] / target.f0
            if f0_ratio < 0.5 or f0_ratio > 2.0:
                return False
        
        # Duration 范围检查
        dur_ratio = features['duration'] / target.duration
        if dur_ratio < 0.3 or dur_ratio > 3.0:
            return False
        
        # 质量阈值
        if features.get('quality_score', 0) < 0.5:
            return False
        
        return True
```

### 1.5 执行步骤

```bash
# 1. 创建特征表
cd /data/home/sim6g/hajimi/agent7
python tools/create_feature_table.py

# 2. 批量提取特征（约 2-4 小时，43,297 个文件）
python tools/extract_features.py --db ../agent4/database/audio_library.db

# 3. 构建 FAISS 索引
python tools/build_vector_index.py --db ../agent4/database/audio_library.db

# 4. 测试新的检索系统
python tests/test_feature_retrieval.py

# 5. 基准测试对比
python tests/benchmark_retrieval.py --old-method random --new-method faiss
```

### 1.6 验收标准

- ✅ 所有 43,297 个音频特征提取完成
- ✅ FAISS 索引构建成功
- ✅ 检索时间：< 1ms/target（从 3ms）
- ✅ 候选质量：F0 误差 < 5%（从 10%+）
- ✅ 向后兼容：旧版本仍可运行

---

## Phase 2: 增强功能实施 ⭐⭐⭐⭐☆

**优先级**：🔥 高  
**预期工作量**：60-80 小时  
**依赖**：Phase 1 完成

### 2.1 连续性优化

#### 2.1.1 同源偏好机制

修改 `core/cost_function.py`：

```python
class CostFunction:
    def concatenation_cost(
        self,
        unit1: CandidateUnit,
        unit2: CandidateUnit,
        boost_same_source: bool = True
    ) -> float:
        """计算拼接代价（含同源偏好）"""
        
        # 基础拼接代价
        cost = 0.0
        
        # F0 连续性
        if unit1.f0_mean > 0 and unit2.f0_mean > 0:
            f0_diff = abs(unit1.f0_mean - unit2.f0_mean) / unit1.f0_mean
            cost += self.weights.get('concat_f0', 1.0) * f0_diff
        
        # 能量连续性
        energy_diff = abs(unit1.energy_mean - unit2.energy_mean)
        cost += self.weights.get('concat_energy', 0.5) * energy_diff
        
        # 频谱连续性
        if hasattr(unit1, 'mfcc') and hasattr(unit2, 'mfcc'):
            spectral_dist = np.linalg.norm(unit1.mfcc - unit2.mfcc)
            cost += self.weights.get('concat_spectral', 0.3) * spectral_dist
        
        # 同源偏好
        if boost_same_source and self._is_same_source(unit1, unit2):
            cost *= 0.5  # 减半（boost factor = 2.0）
        
        return cost
    
    def _is_same_source(self, unit1: CandidateUnit, unit2: CandidateUnit) -> bool:
        """判断是否同源"""
        # 方法1：检查文件路径前缀
        path1 = unit1.audio_path.split('/')[-2] if '/' in unit1.audio_path else ''
        path2 = unit2.audio_path.split('/')[-2] if '/' in unit2.audio_path else ''
        if path1 and path2 and path1 == path2:
            return True
        
        # 方法2：检查 cluster/category
        if unit1.category and unit2.category:
            return unit1.category == unit2.category
        
        # 方法3：音色相似度
        if hasattr(unit1, 'embedding') and hasattr(unit2, 'embedding'):
            similarity = np.dot(unit1.embedding, unit2.embedding)
            return similarity > 0.9
        
        return False
```

#### 2.1.2 音色一致性优化

添加全局音色约束：

```python
class ViterbiSearch:
    def search(self, targets, candidates):
        """Viterbi 搜索（含音色一致性）"""
        N = len(targets)
        K = len(candidates[0]) if candidates else 0
        
        # 初始化
        dp = np.full((N, K), np.inf)
        backpointer = np.zeros((N, K), dtype=int)
        
        # 第一个单元
        for k in range(K):
            dp[0][k] = self.cost_fn.target_cost(targets[0], candidates[0][k])
        
        # 动态规划
        for i in range(1, N):
            for k in range(K):
                target_cost = self.cost_fn.target_cost(targets[i], candidates[i][k])
                
                for k_prev in range(K):
                    concat_cost = self.cost_fn.concatenation_cost(
                        candidates[i-1][k_prev],
                        candidates[i][k]
                    )
                    
                    # 音色一致性惩罚
                    if i > 1:
                        timbre_penalty = self._timbre_consistency_penalty(
                            candidates[i-2][backpointer[i-1][k_prev]],
                            candidates[i-1][k_prev],
                            candidates[i][k]
                        )
                        concat_cost += timbre_penalty
                    
                    total = dp[i-1][k_prev] + target_cost + concat_cost
                    
                    if total < dp[i][k]:
                        dp[i][k] = total
                        backpointer[i][k] = k_prev
        
        # 回溯
        path = self._backtrack(dp, backpointer, candidates)
        return path
    
    def _timbre_consistency_penalty(self, unit_prev2, unit_prev1, unit_curr) -> float:
        """三单元音色一致性惩罚"""
        if not all(hasattr(u, 'embedding') for u in [unit_prev2, unit_prev1, unit_curr]):
            return 0.0
        
        # 计算音色变化
        change1 = 1 - np.dot(unit_prev2.embedding, unit_prev1.embedding)
        change2 = 1 - np.dot(unit_prev1.embedding, unit_curr.embedding)
        
        # 惩罚剧烈变化
        if change2 > 2 * change1:
            return 0.5  # 音色突变惩罚
        
        return 0.0
```

### 2.2 质量保证机制

#### 2.2.1 多候选冗余

```python
class UnitSelector:
    def select_candidates(self, target: TargetUnit, top_k: int = 50):
        """检索候选（含冗余）"""
        # 多取 20%
        extended_k = int(top_k * 1.2)
        candidates = self._retrieve_candidates(target, extended_k)
        
        # 质量过滤
        candidates = [c for c in candidates if c.quality_score > 0.5]
        
        # 多样性采样
        candidates = self._diversity_sampling(candidates, top_k)
        
        return candidates
    
    def _diversity_sampling(self, candidates: List[CandidateUnit], k: int):
        """多样性采样（避免重复）"""
        selected = []
        remaining = candidates[:]
        
        # 贪心选择
        while len(selected) < k and remaining:
            if not selected:
                selected.append(remaining.pop(0))
            else:
                # 选择与已选最不相似的
                max_distance = -1
                best_idx = 0
                
                for i, cand in enumerate(remaining):
                    min_sim = min(
                        self._similarity(cand, s) for s in selected
                    )
                    if min_sim > max_distance:
                        max_distance = min_sim
                        best_idx = i
                
                selected.append(remaining.pop(best_idx))
        
        return selected
```

#### 2.2.2 降级策略

```python
class WaveformSynthesizer:
    def synthesize(self, units, targets):
        """合成（含降级策略）"""
        processed_segments = []
        
        for unit, target in zip(units, targets):
            try:
                # 主策略：完整处理
                audio = self._full_processing(unit, target)
                processed_segments.append(audio)
                
            except Exception as e:
                logging.warning(f"Full processing failed for {unit.unit_id}: {e}")
                
                try:
                    # 降级1：跳过 pitch shift
                    audio = self._processing_without_pitch(unit, target)
                    processed_segments.append(audio)
                    
                except Exception as e2:
                    logging.warning(f"Fallback 1 failed: {e2}")
                    
                    try:
                        # 降级2：使用原始音频
                        audio = self._load_original(unit)
                        processed_segments.append(audio)
                        
                    except Exception as e3:
                        logging.error(f"All strategies failed: {e3}")
                        # 降级3：插入静音
                        silence = np.zeros(int(target.duration * self.sr))
                        processed_segments.append(silence)
        
        # 拼接
        return self._concatenate(processed_segments)
```

### 2.3 自适应参数

```python
class AdaptiveCostFunction(CostFunction):
    def __init__(self, base_weights: dict):
        super().__init__(base_weights)
        self.context_weights = base_weights.copy()
    
    def update_weights(self, context: dict):
        """根据上下文调整权重"""
        # 高音区：增加 F0 权重
        if context.get('f0_mean', 440) > 600:
            self.context_weights['f0'] = self.base_weights['f0'] * 1.5
        
        # 快速节奏：增加 duration 权重
        if context.get('tempo', 120) > 140:
            self.context_weights['duration'] = self.base_weights['duration'] * 1.3
        
        # 情感强度：调整 concat 权重
        if context.get('emotion_intensity', 0.5) > 0.7:
            self.context_weights['concat_f0'] *= 1.2
            self.context_weights['concat_energy'] *= 1.2
```

### 2.4 执行步骤

```bash
# 1. 实施连续性优化
cd /data/home/sim6g/hajimi/agent7
git checkout -b feature/continuity-optimization

# 修改文件
# - core/cost_function.py
# - core/viterbi_search.py

pytest tests/test_continuity.py

# 2. 实施质量保证
# 修改文件
# - core/unit_selector.py
# - core/waveform_synthesizer.py

pytest tests/test_quality_assurance.py

# 3. 实施自适应参数
# 修改文件
# - core/cost_function.py
# - core/synthesis_engine.py

pytest tests/test_adaptive.py

# 4. 集成测试
python tests/test_midi_synthesis.py
python examples/synthesize_from_midi.py ../midi_5/midi_processing/test_midis/Blinding_Lights.mid output_enhanced.wav

# 5. A/B 对比
python tools/compare_versions.py --v1 output_basic.wav --v2 output_enhanced.wav
```

### 2.5 验收标准

- ✅ 连续性：主观评分提升 30%+
- ✅ 自然度：MOS > 3.5
- ✅ 鲁棒性：降级策略覆盖 100% 失败情况
- ✅ 性能：RTF < 0.15x
- ✅ 测试：单元测试覆盖率 > 80%

---

## Phase 3: 质量评估与优化 ⭐⭐⭐☆☆

**优先级**：中-高  
**预期工作量**：30-40 小时  
**依赖**：Phase 2 完成

### 3.1 客观评估指标

创建 `agent7/evaluation/objective_metrics.py`：

```python
"""客观质量评估"""
import numpy as np
from pesq import pesq
from pystoi import stoi
import librosa

class ObjectiveEvaluator:
    def evaluate(self, reference_path: str, synthesized_path: str):
        """评估合成质量"""
        # 加载音频
        ref, sr_ref = librosa.load(reference_path, sr=16000)
        syn, sr_syn = librosa.load(synthesized_path, sr=16000)
        
        # 对齐长度
        min_len = min(len(ref), len(syn))
        ref = ref[:min_len]
        syn = syn[:min_len]
        
        metrics = {}
        
        # PESQ（感知语音质量评估）
        try:
            metrics['pesq'] = pesq(16000, ref, syn, 'wb')
        except:
            metrics['pesq'] = None
        
        # STOI（短时客观可懂度）
        try:
            metrics['stoi'] = stoi(ref, syn, 16000, extended=False)
        except:
            metrics['stoi'] = None
        
        # Mel-Cepstral Distortion
        metrics['mcd'] = self.compute_mcd(ref, syn, sr_ref)
        
        # F0 RMSE
        metrics['f0_rmse'] = self.compute_f0_rmse(ref, syn, sr_ref)
        
        return metrics
    
    def compute_mcd(self, ref: np.ndarray, syn: np.ndarray, sr: int) -> float:
        """Mel-Cepstral Distortion"""
        ref_mfcc = librosa.feature.mfcc(y=ref, sr=sr, n_mfcc=13)
        syn_mfcc = librosa.feature.mfcc(y=syn, sr=sr, n_mfcc=13)
        
        min_frames = min(ref_mfcc.shape[1], syn_mfcc.shape[1])
        ref_mfcc = ref_mfcc[:, :min_frames]
        syn_mfcc = syn_mfcc[:, :min_frames]
        
        diff = ref_mfcc - syn_mfcc
        mcd = np.mean(np.sqrt(np.sum(diff**2, axis=0)))
        
        return float(mcd)
    
    def compute_f0_rmse(self, ref: np.ndarray, syn: np.ndarray, sr: int) -> float:
        """F0 RMSE"""
        ref_f0, _, _ = librosa.pyin(ref, fmin=librosa.note_to_hz('C2'), 
                                     fmax=librosa.note_to_hz('C7'), sr=sr)
        syn_f0, _, _ = librosa.pyin(syn, fmin=librosa.note_to_hz('C2'), 
                                     fmax=librosa.note_to_hz('C7'), sr=sr)
        
        min_len = min(len(ref_f0), len(syn_f0))
        ref_f0 = ref_f0[:min_len]
        syn_f0 = syn_f0[:min_len]
        
        # 只考虑有声段
        valid = ~np.isnan(ref_f0) & ~np.isnan(syn_f0)
        if np.sum(valid) > 0:
            rmse = np.sqrt(np.mean((ref_f0[valid] - syn_f0[valid])**2))
            return float(rmse)
        
        return 0.0
```

### 3.2 主观评估框架

创建 `agent7/evaluation/subjective_test.py`：

```python
"""主观质量评估（MOS测试）"""
import json
from pathlib import Path

class MOSTest:
    def __init__(self, test_dir: str):
        self.test_dir = Path(test_dir)
        self.results = []
    
    def prepare_test(self, audio_files: list):
        """准备测试样本"""
        # 生成随机顺序
        import random
        random.shuffle(audio_files)
        
        # 创建测试配置
        config = {
            'samples': [
                {
                    'id': i,
                    'file': str(f),
                    'questions': [
                        '自然度 (1-5)',
                        '清晰度 (1-5)',
                        '音色相似度 (1-5)',
                        '整体质量 (1-5)'
                    ]
                }
                for i, f in enumerate(audio_files)
            ]
        }
        
        with open(self.test_dir / 'test_config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"测试配置已保存至 {self.test_dir / 'test_config.json'}")
        print(f"请邀请 5-10 名评估者完成测试")
    
    def analyze_results(self, results_file: str):
        """分析 MOS 结果"""
        with open(results_file) as f:
            results = json.load(f)
        
        # 计算平均分
        scores = {}
        for sample in results['samples']:
            sample_id = sample['id']
            scores[sample_id] = {
                '自然度': np.mean([r['自然度'] for r in sample['ratings']]),
                '清晰度': np.mean([r['清晰度'] for r in sample['ratings']]),
                '音色相似度': np.mean([r['音色相似度'] for r in sample['ratings']]),
                '整体质量': np.mean([r['整体质量'] for r in sample['ratings']]),
            }
        
        overall_mos = np.mean([s['整体质量'] for s in scores.values()])
        
        print(f"整体 MOS: {overall_mos:.2f}")
        return scores, overall_mos
```

### 3.3 参数优化

```python
"""网格搜索最优参数"""
from itertools import product

class ParameterOptimizer:
    def grid_search(self, param_grid: dict, test_set: list):
        """网格搜索"""
        results = []
        
        # 生成参数组合
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        for combo in product(*values):
            params = dict(zip(keys, combo))
            
            # 测试参数
            score = self.evaluate_params(params, test_set)
            results.append((params, score))
            
            print(f"Params: {params} -> Score: {score:.4f}")
        
        # 返回最佳参数
        best_params, best_score = max(results, key=lambda x: x[1])
        return best_params, best_score
    
    def evaluate_params(self, params: dict, test_set: list) -> float:
        """评估参数组合"""
        # 使用该参数合成测试集
        # 计算客观指标
        # 返回综合得分
        pass
```

### 3.4 执行步骤

```bash
# 1. 客观评估
python evaluation/run_objective_eval.py --test-dir tests/eval_samples

# 2. 主观评估
python evaluation/prepare_mos_test.py --samples tests/eval_samples/*.wav
# 收集评分
python evaluation/analyze_mos_results.py --results evaluation/mos_results.json

# 3. 参数优化
python evaluation/optimize_parameters.py --grid config/param_grid.yaml
```

### 3.5 验收标准

- ✅ PESQ > 3.0
- ✅ STOI > 0.85
- ✅ MOS > 3.5
- ✅ MCD < 8.0
- ✅ F0 RMSE < 30 Hz

---

## 实施时间线

| 阶段 | 任务 | 工作量 | 周期 |
|------|------|--------|------|
| **Phase 1** | 特征预提取 + FAISS | 50h | Week 1 |
| **Phase 2.1** | 连续性优化 | 30h | Week 2 |
| **Phase 2.2** | 质量保证 | 20h | Week 2-3 |
| **Phase 2.3** | 自适应参数 | 20h | Week 3 |
| **Phase 3** | 评估与优化 | 35h | Week 4 |
| **总计** | | **155h** | **4 周** |

---

## 成功标准总结

### 技术指标
- ✅ RTF < 0.1x（从 0.423x）
- ✅ 检索时间 < 1ms/target（从 3ms）
- ✅ F0 误差 < 2%（从 3%）
- ✅ PESQ > 3.0
- ✅ STOI > 0.85
- ✅ MOS > 3.5

### 功能完整性
- ✅ 特征预提取（43,297 单元）
- ✅ FAISS 向量索引
- ✅ 连续性优化（同源偏好）
- ✅ 质量保证（多候选+降级）
- ✅ 自适应参数
- ✅ 评估框架

### 代码质量
- ✅ 单元测试覆盖率 > 80%
- ✅ 文档完整
- ✅ 性能基准
- ✅ 示例代码

---

**下一步行动**：立即开始 Phase 1 - 数据库特征预提取

*更新日期：2024-11-25*
