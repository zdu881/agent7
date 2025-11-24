"""Unit selector V2: 使用预提取特征和 FAISS 索引进行快速检索"""
import sys
from pathlib import Path
from typing import List, Optional
import sqlite3
import pickle
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.data_structures import TargetUnit, CandidateUnit

try:
    import faiss
except ImportError:
    faiss = None
    print("Warning: FAISS not installed, falling back to brute force search")


class UnitSelectorV2:
    """单元选择器 V2：使用预提取特征 + FAISS 索引"""
    
    def __init__(
        self, 
        db_path: str, 
        index_path: Optional[str] = None,
        config: dict = None
    ):
        """初始化
        
        Args:
            db_path: 数据库路径
            index_path: FAISS 索引路径（不含扩展名），None 则不使用索引
            config: 配置字典
        """
        self.db_path = db_path
        self.index_path = index_path
        self.config = config or {}
        
        # 数据库连接
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.cursor = self.conn.cursor()
        
        # FAISS 索引
        self.faiss_index = None
        self.id_map = None
        if index_path and faiss:
            self._load_faiss_index(index_path)
        
        # 缓存
        self.cache = {}
        self.use_cache = self.config.get('use_cache', True)
        
    def _load_faiss_index(self, index_path: str):
        """加载 FAISS 索引"""
        try:
            index_file = index_path + '.index'
            id_map_file = index_path + '.ids'
            
            self.faiss_index = faiss.read_index(index_file)
            with open(id_map_file, 'rb') as f:
                self.id_map = pickle.load(f)
            
            print(f"✓ Loaded FAISS index: {len(self.id_map)} vectors")
        except Exception as e:
            print(f"Warning: Failed to load FAISS index: {e}")
            self.faiss_index = None
    
    def select_candidates(
        self,
        target: TargetUnit,
        top_k: int = 50
    ) -> List[CandidateUnit]:
        """为单个目标选择候选单元
        
        Args:
            target: 目标单元
            top_k: 返回前 K 个候选
            
        Returns:
            候选单元列表
        """
        # 检查缓存
        cache_key = self._make_cache_key(target)
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]
        
        # 使用 FAISS 索引或数据库过滤
        if self.faiss_index:
            candidates = self._search_with_faiss(target, top_k)
        else:
            candidates = self._search_with_database(target, top_k)
        
        # 缓存结果
        if self.use_cache:
            self.cache[cache_key] = candidates
        
        return candidates
    
    def _search_with_faiss(
        self, 
        target: TargetUnit, 
        top_k: int
    ) -> List[CandidateUnit]:
        """使用 FAISS 向量检索"""
        # 构建目标特征向量（简化版，实际应该更复杂）
        # TODO: 使用与 feature_extractor 相同的特征提取方法
        target_embedding = self._build_target_embedding(target)
        
        # FAISS 检索
        query = target_embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.faiss_index.search(query, top_k * 2)
        
        # 获取候选 ID
        candidate_ids = [self.id_map[i] for i in indices[0] if i >= 0]
        
        # 从数据库加载完整信息并过滤
        candidates = []
        for morpheme_id in candidate_ids:
            candidate = self._load_candidate_from_db(morpheme_id)
            if candidate and self._matches_constraints(candidate, target):
                candidates.append(candidate)
                if len(candidates) >= top_k:
                    break
        
        return candidates
    
    def _search_with_database(
        self, 
        target: TargetUnit, 
        top_k: int
    ) -> List[CandidateUnit]:
        """使用数据库 SQL 查询（回退方案）"""
        # F0 范围
        f0_tolerance = self.config.get('f0_tolerance', 0.3)
        f0_min = target.f0 * (1 - f0_tolerance)
        f0_max = target.f0 * (1 + f0_tolerance)
        
        # Duration 范围
        dur_tolerance = self.config.get('duration_tolerance', 0.5)
        dur_min = target.duration * (1 - dur_tolerance)
        dur_max = target.duration * (1 + dur_tolerance)
        
        # SQL 查询
        query = """
            SELECT 
                m.id, m.file_path, m.phoneme, m.speaker_id,
                f.f0_mean, f.f0_std, f.f0_min, f.f0_max,
                f.duration, f.rms_energy, f.quality_score,
                f.mfcc, f.embedding
            FROM audio_morphemes m
            INNER JOIN audio_features f ON m.id = f.morpheme_id
            WHERE f.f0_mean BETWEEN ? AND ?
              AND f.duration BETWEEN ? AND ?
              AND f.quality_score > ?
            ORDER BY 
                ABS(f.f0_mean - ?) + ABS(f.duration - ?) * 100
            LIMIT ?
        """
        
        quality_threshold = self.config.get('quality_threshold', 0.3)
        
        rows = self.cursor.execute(query, (
            f0_min, f0_max,
            dur_min, dur_max,
            quality_threshold,
            target.f0, target.duration,
            top_k
        )).fetchall()
        
        # 转换为 CandidateUnit
        candidates = []
        for row in rows:
            candidate = self._row_to_candidate(row)
            candidates.append(candidate)
        
        return candidates
    
    def _load_candidate_from_db(self, morpheme_id: str) -> Optional[CandidateUnit]:
        """从数据库加载单个候选单元"""
        query = """
            SELECT 
                m.id, m.file_path, m.category,
                m.source_file, m.sequence_index, m.prev_morph_id, m.next_morph_id,
                f.f0_mean, f.f0_std, f.f0_min, f.f0_max,
                f.duration, f.rms_energy, f.quality_score,
                f.mfcc, f.embedding
            FROM audio_morphemes m
            INNER JOIN audio_features f ON m.id = f.morpheme_id
            WHERE m.id = ?
        """
        
        row = self.cursor.execute(query, (morpheme_id,)).fetchone()
        if row:
            return self._row_to_candidate(row)
        return None
    
    def _row_to_candidate(self, row: sqlite3.Row) -> CandidateUnit:
        """将数据库行转换为 CandidateUnit"""
        candidate = CandidateUnit(
            unit_id=row['id'],
            audio_path=row['file_path'],
            start_sample=0,
            end_sample=0,
            phoneme=row['category'],  # 使用 category 作为 phoneme
            f0_mean=row['f0_mean'],
            f0_std=row['f0_std'],
            duration=row['duration'],
            energy_mean=row['rms_energy'],
            speaker_id=None,  # 数据库中无此字段
            quality_score=row['quality_score'],
            # Phase 2.5: 序列信息
            source_file=row['source_file'],
            sequence_index=row['sequence_index'],
            prev_morph_id=row['prev_morph_id'],
            next_morph_id=row['next_morph_id'],
        )
        
        # 加载 MFCC 特征
        if row['mfcc']:
            try:
                candidate.features = pickle.loads(row['mfcc'])
            except:
                pass
        
        # 加载 embedding
        if row['embedding']:
            try:
                candidate.embedding = pickle.loads(row['embedding'])
            except:
                pass
        
        return candidate
    
    def _matches_constraints(self, candidate: CandidateUnit, target: TargetUnit) -> bool:
        """检查候选是否满足约束条件"""
        # F0 约束
        f0_tolerance = self.config.get('f0_tolerance', 0.3)
        f0_diff = abs(candidate.f0_mean - target.f0) / target.f0
        if f0_diff > f0_tolerance:
            return False
        
        # Duration 约束
        dur_tolerance = self.config.get('duration_tolerance', 0.5)
        dur_diff = abs(candidate.duration - target.duration) / target.duration
        if dur_diff > dur_tolerance:
            return False
        
        # 质量约束
        quality_threshold = self.config.get('quality_threshold', 0.3)
        if candidate.quality_score < quality_threshold:
            return False
        
        return True
    
    def _build_target_embedding(self, target: TargetUnit) -> np.ndarray:
        """构建目标的嵌入向量（占位符）
        
        TODO: 实际应该使用与训练数据相同的方法提取特征
        当前使用简单的启发式方法
        """
        # 简化版：使用 F0, duration, energy 构建向量
        # 实际应该使用神经网络提取
        embedding = np.random.randn(128).astype(np.float32)
        
        # 在前几维注入实际特征
        embedding[0] = target.f0 / 1000.0  # 归一化 F0
        embedding[1] = target.duration  # Duration
        embedding[2] = target.energy if hasattr(target, 'energy') else 0.5
        
        return embedding
    
    def batch_select(
        self,
        targets: List[TargetUnit],
        top_k: int = 50
    ) -> List[List[CandidateUnit]]:
        """批量检索"""
        all_candidates = []
        
        for target in targets:
            candidates = self.select_candidates(target, top_k=top_k)
            all_candidates.append(candidates)
        
        return all_candidates
    
    def _make_cache_key(self, target: TargetUnit) -> str:
        """生成缓存键"""
        return f"f0_{target.f0:.1f}_dur_{target.duration:.3f}_ph_{target.phoneme}"
    
    def clear_cache(self):
        """清除缓存"""
        self.cache.clear()
    
    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()
    
    def __del__(self):
        """析构函数"""
        self.close()
