"""Unit selector: Retrieve candidate units from database."""
import sys
from pathlib import Path
from typing import List, Optional

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'midi_5'))

import numpy as np
from core.data_structures import TargetUnit, CandidateUnit

try:
    from midi_to_query import MorphemeSearchInterface
except ImportError:
    print("Warning: midi_5 modules not found")
    MorphemeSearchInterface = None


class UnitSelector:
    """单元选择器：从数据库检索候选单元"""
    
    def __init__(self, db_interface: 'MorphemeSearchInterface', config: dict = None):
        """初始化
        
        Args:
            db_interface: 数据库接口
            config: 配置字典
        """
        self.db = db_interface
        self.config = config or {}
        self.cache = {}  # 查询缓存
        self.use_cache = self.config.get('use_cache', True)
        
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
        
        # 构建查询
        query = self._build_query(target)
        
        # 从数据库检索
        results = self.db.search(query, top_k=top_k)
        
        # 转换为 CandidateUnit
        candidates = []
        for result in results:
            candidate = self._result_to_candidate(result)
            candidates.append(candidate)
        
        # 缓存结果
        if self.use_cache:
            self.cache[cache_key] = candidates
        
        return candidates
    
    def batch_select(
        self,
        targets: List[TargetUnit],
        top_k: int = 50
    ) -> List[List[CandidateUnit]]:
        """批量检索（性能优化）
        
        Args:
            targets: 目标单元列表
            top_k: 每个目标返回的候选数
            
        Returns:
            二维列表：每个目标的候选列表
        """
        all_candidates = []
        
        for target in targets:
            candidates = self.select_candidates(target, top_k=top_k)
            all_candidates.append(candidates)
        
        return all_candidates
    
    def _build_query(self, target: TargetUnit) -> dict:
        """构建数据库查询"""
        query = {
            'f0_target': target.f0,
            'duration_target': target.duration,
            'f0_tolerance': 0.3,  # 30%
            'duration_tolerance': 0.5,  # 50%
        }
        
        if target.phoneme:
            query['phoneme'] = target.phoneme
        
        if target.speaker_id:
            query['speaker_id'] = target.speaker_id
        
        return query
    
    def _result_to_candidate(self, result: dict) -> CandidateUnit:
        """将数据库结果转换为 CandidateUnit"""
        candidate = CandidateUnit(
            unit_id=result.get('id', ''),
            audio_path=result.get('file_path', ''),
            start_sample=result.get('start_sample', 0),
            end_sample=result.get('end_sample', 0),
            phoneme=result.get('phoneme'),
            f0_mean=result.get('f0_mean', 0.0),
            f0_std=result.get('f0_std', 0.0),
            duration=result.get('duration', 0.0),
            energy_mean=result.get('energy_mean', 0.0),
            speaker_id=result.get('speaker_id'),
            quality_score=result.get('quality_score', 1.0),
        )
        
        # 特征向量（如果有）
        if 'features' in result:
            candidate.features = np.array(result['features'])
        
        return candidate
    
    def _make_cache_key(self, target: TargetUnit) -> str:
        """生成缓存键"""
        return f"f0_{target.f0:.1f}_dur_{target.duration:.3f}_ph_{target.phoneme}"
    
    def clear_cache(self):
        """清除缓存"""
        self.cache.clear()
