"""Cost function V2: Enhanced with continuity, quality, and adaptive parameters"""
import numpy as np
from typing import Tuple, List, Optional
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from core.data_structures import TargetUnit, CandidateUnit


class CostFunctionV2:
    """代价函数 V2：增强连续性、质量保证、自适应参数"""
    
    def __init__(self, weights: dict, config: dict = None):
        """初始化
        
        Args:
            weights: 权重字典
            config: 配置字典，包含:
                - same_source_boost: 同源加成因子 (default: 2.0)
                - quality_weight: 质量权重 (default: 0.5)
                - context_aware: 是否启用上下文感知 (default: True)
        """
        self.weights = weights
        self.config = config or {}
        
        # Phase 2 参数
        self.same_source_boost = self.config.get('same_source_boost', 2.0)
        self.quality_weight = self.config.get('quality_weight', 0.5)
        self.context_aware = self.config.get('context_aware', True)
        
        # 上下文状态
        self.context = {
            'prev_speaker': None,
            'prev_source_file': None,
            'avg_f0': None,
            'avg_energy': None,
        }
        
    def target_cost(
        self,
        target: TargetUnit,
        candidate: CandidateUnit,
        position: int = 0,
        total_length: int = 1
    ) -> float:
        """计算目标代价（增强版）
        
        Args:
            target: 目标单元
            candidate: 候选单元
            position: 当前位置
            total_length: 总长度
            
        Returns:
            代价值（越小越好）
        """
        cost = 0.0
        
        # 1. F0 代价（自适应权重）
        if target.f0 > 0 and candidate.f0_mean > 0:
            f0_diff = abs(target.f0 - candidate.f0_mean) / target.f0
            
            # 自适应：根据 F0 范围调整
            f0_weight = self._adaptive_f0_weight(target.f0)
            cost += f0_weight * f0_diff
        
        # 2. 时长代价 (优化版：允许时间伸缩)
        if target.duration > 0 and candidate.duration > 0:
            ratio = candidate.duration / target.duration
            # 理想比例是 1.0。允许 0.5x 到 2.0x 的伸缩
            # 使用对数比例来对称处理拉伸和压缩
            stretch_factor = abs(np.log2(ratio))  # log2(1)=0, log2(2)=1, log2(0.5)=1
            
            # 如果在合理范围内 (0.5x - 2.0x)，代价较小
            # 超过范围则代价指数增长
            if 0.5 <= ratio <= 2.0:
                dur_cost = stretch_factor * 0.5
            else:
                dur_cost = stretch_factor * 2.0
                
            cost += self.weights.get('duration', 0.8) * dur_cost

        # 2.5 短语素惩罚 (防止古神低语)
        # 惩罚小于 200ms 的语素，除非目标本身就很短
        if candidate.duration < 0.2 and target.duration > 0.15:
            cost += 2.0 * (0.2 - candidate.duration)
        
        # 3. 音素代价（使用 category 代替 phoneme）
        # 注意：数据库中无 phoneme 列，使用 category，权重降低避免过度惩罚
        if target.phoneme and candidate.phoneme:
            if target.phoneme != candidate.phoneme:
                cost += self.weights.get('phoneme', 0.5)  # 降低权重从 2.0 到 0.5
        
        # 4. 质量代价（Phase 2 新增）
        quality_penalty = 1.0 - candidate.quality_score
        cost += self.quality_weight * quality_penalty
        
        # 5. 能量代价（如果有）
        if hasattr(target, 'energy') and candidate.energy_mean > 0:
            energy_diff = abs(target.energy - candidate.energy_mean)
            cost += self.weights.get('energy', 0.3) * energy_diff
        
        return cost
    
    def concatenation_cost(
        self,
        unit1: CandidateUnit,
        unit2: CandidateUnit,
        prev_units: List[CandidateUnit] = None
    ) -> float:
        """计算拼接代价（增强版）
        
        Args:
            unit1: 第一个单元
            unit2: 第二个单元
            prev_units: 之前的单元列表（用于连续性分析）
            
        Returns:
            代价值（越小越好）
        """
        cost = 0.0
        
        # 1. F0 连续性
        if unit1.f0_mean > 0 and unit2.f0_mean > 0:
            f0_jump = abs(unit2.f0_mean - unit1.f0_mean) / unit1.f0_mean
            cost += self.weights.get('concat_f0', 1.0) * f0_jump
        
        # 2. 能量连续性
        if unit1.energy_mean > 0 and unit2.energy_mean > 0:
            energy_jump = abs(unit2.energy_mean - unit1.energy_mean)
            cost += self.weights.get('concat_energy', 0.5) * energy_jump
        
        # 3. 音色一致性（Phase 2 新增）
        timbre_penalty = self._timbre_consistency_penalty(unit1, unit2)
        cost += self.weights.get('timbre', 1.5) * timbre_penalty
        
        # 4. 连续序列加成（Phase 2.5 新增 - 最重要！）
        if self._is_consecutive_sequence(unit1, unit2):
            # 如果是原始连续序列，给予巨大加成
            cost *= 0.1  # 降低到原来的 10%！
        elif self._is_same_source(unit1, unit2):
            # 同源但不连续，仍有加成
            cost *= (1.0 / self.same_source_boost)  # 降低代价
        
        # 5. 长期连续性（Phase 2 新增）
        if prev_units and len(prev_units) >= 2:
            continuity_bonus = self._long_term_continuity(prev_units, unit1, unit2)
            cost *= continuity_bonus
        
        return cost
    
    def _adaptive_f0_weight(self, f0: float) -> float:
        """自适应 F0 权重（根据音高范围）
        
        高音区对 F0 误差更敏感
        """
        base_weight = self.weights.get('f0', 1.0)
        
        if not self.context_aware:
            return base_weight
        
        # F0 范围分类
        if f0 < 200:  # 低音
            return base_weight * 0.8
        elif f0 < 500:  # 中音
            return base_weight * 1.0
        else:  # 高音
            return base_weight * 1.3
    
    def _timbre_consistency_penalty(
        self, 
        unit1: CandidateUnit, 
        unit2: CandidateUnit
    ) -> float:
        """音色一致性惩罚
        
        基于 MFCC 或 embedding 的相似度
        """
        # 如果有 embedding，使用余弦距离
        if hasattr(unit1, 'embedding') and hasattr(unit2, 'embedding'):
            if unit1.embedding is not None and unit2.embedding is not None:
                cos_sim = self._cosine_similarity(unit1.embedding, unit2.embedding)
                # 余弦距离：1 - cos_sim
                return 1.0 - cos_sim
        
        # 如果有 MFCC，使用欧氏距离
        if hasattr(unit1, 'features') and hasattr(unit2, 'features'):
            if unit1.features is not None and unit2.features is not None:
                mfcc_dist = np.linalg.norm(unit1.features - unit2.features)
                # 归一化到 [0, 1]
                return min(mfcc_dist / 10.0, 1.0)
        
        # 回退：频谱距离估计
        if unit1.f0_std > 0 and unit2.f0_std > 0:
            std_diff = abs(unit1.f0_std - unit2.f0_std) / max(unit1.f0_std, unit2.f0_std)
            return std_diff
        
        return 0.5  # 默认中等惩罚
    
    def _is_consecutive_sequence(
        self, 
        unit1: CandidateUnit, 
        unit2: CandidateUnit
    ) -> bool:
        """检查是否为原始录音中的连续序列
        
        这是最强的连续性约束！
        """
        # 方法 1: 通过 next_morph_id 检查
        if unit1.next_morph_id and unit2.unit_id:
            if unit1.next_morph_id == unit2.unit_id:
                return True
        
        # 方法 2: 通过 source_file + sequence_index 检查
        if (unit1.source_file and unit2.source_file and 
            unit1.sequence_index is not None and unit2.sequence_index is not None):
            if (unit1.source_file == unit2.source_file and 
                unit2.sequence_index == unit1.sequence_index + 1):
                return True
        
        return False
    
    def _is_same_source(
        self, 
        unit1: CandidateUnit, 
        unit2: CandidateUnit
    ) -> bool:
        """检查是否来自同一音频源（但不一定连续）
        
        注意：数据库中无 speaker_id 列，使用 source_file 判断
        """
        # 优先使用 source_file
        if unit1.source_file and unit2.source_file:
            return unit1.source_file == unit2.source_file
        
        # 回退：检查音频文件路径
        if unit1.audio_path and unit2.audio_path:
            return unit1.audio_path == unit2.audio_path
        
        return False
    
    def _long_term_continuity(
        self,
        prev_units: List[CandidateUnit],
        current: CandidateUnit,
        next_unit: CandidateUnit
    ) -> float:
        """长期连续性分析
        
        奖励保持稳定轨迹的选择
        """
        if len(prev_units) < 2:
            return 1.0
        
        # 分析最近几个单元的趋势
        recent = prev_units[-3:] + [current]
        
        # F0 趋势
        f0_values = [u.f0_mean for u in recent if u.f0_mean > 0]
        if len(f0_values) >= 3:
            # 检查下一个单元是否符合趋势
            f0_trend = np.mean(np.diff(f0_values))
            expected_f0 = current.f0_mean + f0_trend
            
            if next_unit.f0_mean > 0 and expected_f0 > 0:
                f0_deviation = abs(next_unit.f0_mean - expected_f0) / expected_f0
                
                # 如果符合趋势，给予奖励
                if f0_deviation < 0.2:
                    return 0.8  # 降低 20% 代价
                elif f0_deviation > 0.5:
                    return 1.3  # 增加 30% 代价
        
        return 1.0
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """余弦相似度"""
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 < 1e-10 or norm2 < 1e-10:
            return 0.0
        
        return dot / (norm1 * norm2)
    
    def update_context(self, selected_unit: CandidateUnit):
        """更新上下文状态"""
        if selected_unit.speaker_id:
            self.context['prev_speaker'] = selected_unit.speaker_id
        
        if selected_unit.audio_path:
            self.context['prev_source_file'] = selected_unit.audio_path
        
        if selected_unit.f0_mean > 0:
            if self.context['avg_f0'] is None:
                self.context['avg_f0'] = selected_unit.f0_mean
            else:
                # 移动平均
                alpha = 0.3
                self.context['avg_f0'] = (
                    alpha * selected_unit.f0_mean + 
                    (1 - alpha) * self.context['avg_f0']
                )
        
        if selected_unit.energy_mean > 0:
            if self.context['avg_energy'] is None:
                self.context['avg_energy'] = selected_unit.energy_mean
            else:
                alpha = 0.3
                self.context['avg_energy'] = (
                    alpha * selected_unit.energy_mean + 
                    (1 - alpha) * self.context['avg_energy']
                )
    
    def reset_context(self):
        """重置上下文"""
        self.context = {
            'prev_speaker': None,
            'prev_source_file': None,
            'avg_f0': None,
            'avg_energy': None,
        }
    
    def update_weights(self, new_weights: dict):
        """更新权重
        
        Args:
            new_weights: 新的权重字典
        """
        self.weights.update(new_weights)
    
    def batch_target_cost(
        self,
        targets: List[TargetUnit],
        candidates: List[List[CandidateUnit]]
    ) -> np.ndarray:
        """批量计算目标代价（性能优化）
        
        Returns:
            代价矩阵 (N_targets, N_candidates_per_target)
        """
        costs = []
        
        for i, (target, cand_list) in enumerate(zip(targets, candidates)):
            target_costs = [
                self.target_cost(target, cand, i, len(targets))
                for cand in cand_list
            ]
            costs.append(target_costs)
        
        return np.array(costs)
