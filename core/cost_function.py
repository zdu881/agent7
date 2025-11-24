"""Cost function: Calculate target cost and concatenation cost."""
import numpy as np
from typing import Tuple, List
from core.data_structures import TargetUnit, CandidateUnit


class CostFunction:
    """代价函数计算器"""
    
    def __init__(self, weights: dict):
        """初始化
        
        Args:
            weights: 权重字典，包含:
                - f0: F0 代价权重
                - duration: 时长代价权重
                - phoneme: 音素代价权重
                - spectral: 频谱代价权重
                - concat_spectral: 拼接频谱代价权重
                - concat_f0: 拼接 F0 代价权重
                - concat_energy: 拼接能量代价权重
        """
        self.weights = weights
        
    def target_cost(
        self,
        target: TargetUnit,
        candidate: CandidateUnit
    ) -> float:
        """计算目标代价：候选单元与目标的匹配度
        
        Args:
            target: 目标单元
            candidate: 候选单元
            
        Returns:
            代价值（越小越好）
        """
        cost = 0.0
        
        # 1. F0 代价
        if target.f0 > 0 and candidate.f0_mean > 0:
            f0_diff = abs(target.f0 - candidate.f0_mean) / target.f0
            cost += self.weights.get('f0', 1.0) * f0_diff
        
        # 2. 时长代价
        if target.duration > 0 and candidate.duration > 0:
            dur_diff = abs(target.duration - candidate.duration) / target.duration
            cost += self.weights.get('duration', 0.8) * dur_diff
        
        # 3. 音素代价
        if target.phoneme and candidate.phoneme:
            if target.phoneme != candidate.phoneme:
                cost += self.weights.get('phoneme', 2.0)
        
        # 4. 说话人代价（可选）
        if target.speaker_id and candidate.speaker_id:
            if target.speaker_id != candidate.speaker_id:
                cost += self.weights.get('speaker', 2.0)
        
        # 5. 频谱代价（如果有特征向量）
        # 暂时简化，可后续添加
        
        return cost
    
    def concatenation_cost(
        self,
        unit1: CandidateUnit,
        unit2: CandidateUnit
    ) -> float:
        """计算拼接代价：两个单元的平滑度
        
        Args:
            unit1: 第一个单元
            unit2: 第二个单元
            
        Returns:
            代价值（越小越好）
        """
        cost = 0.0
        
        # 1. F0 不连续性
        if unit1.f0_mean > 0 and unit2.f0_mean > 0:
            f0_discontinuity = abs(unit1.f0_mean - unit2.f0_mean) / unit1.f0_mean
            cost += self.weights.get('concat_f0', 0.8) * f0_discontinuity
        
        # 2. 能量不连续性
        if unit1.energy_mean > 0 and unit2.energy_mean > 0:
            energy_discontinuity = abs(unit1.energy_mean - unit2.energy_mean) / unit1.energy_mean
            cost += self.weights.get('concat_energy', 0.6) * energy_discontinuity
        
        # 3. 频谱不连续性（如果有特征向量）
        if unit1.features is not None and unit2.features is not None:
            # 使用余弦距离
            similarity = self._cosine_similarity(unit1.features, unit2.features)
            spectral_cost = 1.0 - similarity  # 相似度转代价
            cost += self.weights.get('concat_spectral', 1.0) * spectral_cost
        
        # 4. 说话人一致性奖励
        if unit1.speaker_id and unit2.speaker_id:
            if unit1.speaker_id == unit2.speaker_id:
                cost -= 0.5  # 同说话人给予奖励（负代价）
            else:
                cost += 1.0  # 不同说话人惩罚
        
        return cost
    
    def compute_cost_matrix(
        self,
        targets: List[TargetUnit],
        candidates: List[List[CandidateUnit]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """计算全局代价矩阵（用于 Viterbi）
        
        Args:
            targets: 目标单元列表
            candidates: 候选单元列表（二维：每个目标的候选）
            
        Returns:
            (target_costs, concat_costs)
            - target_costs: [N_targets, K_candidates] 目标代价矩阵
            - concat_costs: [N_targets-1, K, K] 拼接代价张量
        """
        N = len(targets)
        K = len(candidates[0]) if candidates else 0
        
        # 目标代价矩阵
        target_costs = np.zeros((N, K))
        for i, target in enumerate(targets):
            for j, candidate in enumerate(candidates[i]):
                target_costs[i, j] = self.target_cost(target, candidate)
        
        # 拼接代价张量
        concat_costs = np.zeros((N - 1, K, K))
        for i in range(N - 1):
            for j in range(K):
                for k in range(K):
                    if j < len(candidates[i]) and k < len(candidates[i + 1]):
                        concat_costs[i, j, k] = self.concatenation_cost(
                            candidates[i][j],
                            candidates[i + 1][k]
                        )
        
        return target_costs, concat_costs
    
    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
