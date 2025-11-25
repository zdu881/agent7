"""Quality Assurance Module: Multi-candidate redundancy and fallback strategies"""
import numpy as np
from typing import List, Optional, Tuple
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from core.data_structures import TargetUnit, CandidateUnit
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QualityAssurance:
    """质量保证模块：多候选冗余 + 三级回退策略"""
    
    def __init__(self, config: dict = None):
        """初始化
        
        Args:
            config: 配置字典
                - redundancy_factor: 冗余因子 (default: 1.2)
                - min_quality: 最小质量阈值 (default: 0.3)
                - fallback_enabled: 是否启用回退 (default: True)
        """
        self.config = config or {}
        self.redundancy_factor = self.config.get('redundancy_factor', 1.2)
        self.min_quality = self.config.get('min_quality', 0.3)
        self.fallback_enabled = self.config.get('fallback_enabled', True)
        
        # 统计信息
        self.stats = {
            'total_queries': 0,
            'fallback_level1': 0,  # 放宽参数
            'fallback_level2': 0,  # 使用通用单元
            'fallback_level3': 0,  # 静音填充
        }
    
    def apply_redundancy(
        self,
        candidates: List[CandidateUnit],
        top_k: int
    ) -> List[CandidateUnit]:
        """应用多候选冗余策略
        
        返回 top_k * redundancy_factor 个候选，供后续选择
        
        Args:
            candidates: 候选列表
            top_k: 目标数量
            
        Returns:
            扩展后的候选列表
        """
        expanded_k = int(top_k * self.redundancy_factor)
        
        # 质量过滤
        quality_filtered = [
            c for c in candidates 
            if c.quality_score >= self.min_quality
        ]
        
        if len(quality_filtered) >= expanded_k:
            return quality_filtered[:expanded_k]
        
        # 如果高质量候选不足，补充中等质量候选
        logger.warning(
            f"High-quality candidates insufficient: "
            f"{len(quality_filtered)}/{expanded_k}, using medium quality"
        )
        
        medium_quality = [
            c for c in candidates
            if self.min_quality * 0.5 <= c.quality_score < self.min_quality
        ]
        
        combined = quality_filtered + medium_quality
        return combined[:expanded_k]
    
    def ensure_candidates(
        self,
        target: TargetUnit,
        candidates: List[CandidateUnit],
        selector: 'UnitSelector',
        min_candidates: int = 10
    ) -> Tuple[List[CandidateUnit], int]:
        """确保候选数量充足，必要时启用回退策略
        
        Args:
            target: 目标单元
            candidates: 当前候选列表
            selector: 单元选择器（用于回退查询）
            min_candidates: 最小候选数
            
        Returns:
            (candidates, fallback_level)
            - candidates: 候选列表
            - fallback_level: 回退级别 (0=无, 1=放宽, 2=通用, 3=静音)
        """
        self.stats['total_queries'] += 1
        
        # Level 0: 正常情况
        if len(candidates) >= min_candidates:
            return candidates, 0
        
        if not self.fallback_enabled:
            logger.warning(f"Insufficient candidates: {len(candidates)}/{min_candidates}")
            return candidates, 0
        
        # Level 1: 放宽参数
        logger.info(f"Fallback Level 1: Relaxing constraints for target F0={target.f0:.1f}Hz")
        self.stats['fallback_level1'] += 1
        
        relaxed_candidates = self._fallback_level1(target, selector)
        if len(relaxed_candidates) >= min_candidates:
            return relaxed_candidates[:min_candidates * 2], 1
        
        # Level 2: 使用通用单元
        logger.info(f"Fallback Level 2: Using generic units")
        self.stats['fallback_level2'] += 1
        
        generic_candidates = self._fallback_level2(target, selector)
        if len(generic_candidates) > 0:
            return generic_candidates[:min_candidates], 2
        
        # Level 3: 静音填充
        logger.warning(f"Fallback Level 3: Using silence padding")
        self.stats['fallback_level3'] += 1
        
        silence_candidate = self._fallback_level3(target)
        return [silence_candidate], 3
    
    def _fallback_level1(
        self,
        target: TargetUnit,
        selector: 'UnitSelector'
    ) -> List[CandidateUnit]:
        """回退级别1：放宽 F0 和 duration 约束"""
        # 扩大搜索范围
        relaxed_target = TargetUnit(
            index=target.index,
            f0=target.f0,
            duration=target.duration,
            phoneme=target.phoneme,
            energy=target.energy if hasattr(target, 'energy') else 0.5,
            speaker_id=target.speaker_id
        )
        
        # 使用更宽松的容差
        # 假设 selector 有 config 属性
        original_config = getattr(selector, 'config', {})
        selector.config = {
            **original_config,
            'f0_tolerance': 0.5,  # 50%（原来 30%）
            'duration_tolerance': 0.8,  # 80%（原来 50%）
            'quality_threshold': 0.2,  # 降低质量要求
        }
        
        candidates = selector.select_candidates(relaxed_target, top_k=100)
        
        # 恢复原配置
        selector.config = original_config
        
        return candidates
    
    def _fallback_level2(
        self,
        target: TargetUnit,
        selector: 'UnitSelector'
    ) -> List[CandidateUnit]:
        """回退级别2：使用通用单元（忽略音素约束）"""
        # 创建通用目标（只保留 F0 和 duration）
        generic_target = TargetUnit(
            index=target.index,
            f0=target.f0,
            duration=target.duration,
            phoneme=None,  # 忽略音素
            energy=0.5,
            speaker_id=None  # 忽略说话人
        )
        
        # 极宽松的容差
        original_config = getattr(selector, 'config', {})
        selector.config = {
            **original_config,
            'f0_tolerance': 0.8,
            'duration_tolerance': 1.0,
            'quality_threshold': 0.1,
        }
        
        candidates = selector.select_candidates(generic_target, top_k=50)
        
        selector.config = original_config
        
        # 如果候选仍然不足，尝试 Level 2.5（变调）
        if len(candidates) < 10:
            candidates.extend(self._fallback_level2_5(target, selector))
        
        return candidates
    
    def _fallback_level2_5(
        self,
        target: TargetUnit,
        selector: 'UnitSelector'
    ) -> List[CandidateUnit]:
        """回退级别2.5：变调回退（搜索相邻八度）"""
        import copy
        import logging
        logger = logging.getLogger(__name__)
        
        logger.info(f"Level 2.5: Pitch shift fallback for F0={target.f0:.1f}Hz")
        
        # 保存原始配置
        original_config = getattr(selector, 'config', {})
        
        # 使用极宽松的容差（类似 Level 2）
        selector.config = {
            **original_config,
            'f0_tolerance': 0.8,
            'duration_tolerance': 1.0,
            'quality_threshold': 0.1,
        }
        
        candidates = []
        
        # 策略 1: 搜索高八度（用于降调）- 适用于低音区
        if target.f0 < 300:
            high_target = TargetUnit(
                index=target.index,
                f0=target.f0 * 2,  # 高八度
                duration=target.duration,
                phoneme=None,
                energy=target.energy if hasattr(target, 'energy') else 0.5
            )
            high_candidates = selector.select_candidates(high_target, top_k=30)
            for c in high_candidates:
                c_copy = copy.copy(c)
                c_copy.pitch_shift_ratio = 0.5  # 需要降调 50%
                c_copy.quality_score *= 0.8  # 降低质量分（变调有损）
                candidates.append(c_copy)
            
            logger.info(f"  High octave ({target.f0*2:.1f}Hz): found {len(high_candidates)} candidates")
        
        # 策略 2: 搜索低八度（用于升调）- 适用于中高音区
        if target.f0 > 200:
            low_target = TargetUnit(
                index=target.index,
                f0=target.f0 / 2,  # 低八度
                duration=target.duration,
                phoneme=None,
                energy=target.energy if hasattr(target, 'energy') else 0.5
            )
            low_candidates = selector.select_candidates(low_target, top_k=30)
            for c in low_candidates:
                c_copy = copy.copy(c)
                c_copy.pitch_shift_ratio = 2.0  # 需要升调 100%
                c_copy.quality_score *= 0.8
                candidates.append(c_copy)
            
            logger.info(f"  Low octave ({target.f0/2:.1f}Hz): found {len(low_candidates)} candidates")
        
        # 恢复原始配置
        selector.config = original_config
        
        logger.info(f"  Total pitch-shift candidates: {len(candidates)}")
        return candidates
    
    def _fallback_level3(self, target: TargetUnit) -> CandidateUnit:
        """回退级别3：创建静音单元"""
        silence = CandidateUnit(
            unit_id='__SILENCE__',
            audio_path='',
            start_sample=0,
            end_sample=int(target.duration * 16000),  # 假设 16kHz
            phoneme='sil',
            f0_mean=0.0,
            f0_std=0.0,
            duration=target.duration,
            energy_mean=0.0,
            speaker_id=None,
            quality_score=0.1,  # 低质量标记
        )
        
        return silence
    
    def validate_sequence(
        self,
        selected_units: List[CandidateUnit],
        targets: List[TargetUnit]
    ) -> Tuple[bool, List[str]]:
        """验证合成序列的质量
        
        Args:
            selected_units: 选中的单元序列
            targets: 目标序列
            
        Returns:
            (is_valid, issues)
            - is_valid: 是否通过验证
            - issues: 问题列表
        """
        issues = []
        
        # 1. 检查长度匹配
        if len(selected_units) != len(targets):
            issues.append(
                f"Length mismatch: {len(selected_units)} units vs {len(targets)} targets"
            )
            return False, issues
        
        # 2. 检查质量分布
        quality_scores = [u.quality_score for u in selected_units]
        avg_quality = np.mean(quality_scores)
        min_quality = np.min(quality_scores)
        
        if avg_quality < 0.5:
            issues.append(f"Low average quality: {avg_quality:.2f}")
        
        if min_quality < 0.2:
            issues.append(f"Very low minimum quality: {min_quality:.2f}")
        
        # 3. 检查 F0 连续性
        f0_jumps = []
        for i in range(len(selected_units) - 1):
            u1, u2 = selected_units[i], selected_units[i + 1]
            if u1.f0_mean > 0 and u2.f0_mean > 0:
                jump = abs(u2.f0_mean - u1.f0_mean) / u1.f0_mean
                f0_jumps.append(jump)
        
        if f0_jumps:
            max_jump = np.max(f0_jumps)
            if max_jump > 0.5:
                issues.append(f"Large F0 jump detected: {max_jump:.2f}")
        
        # 4. 检查静音单元比例
        silence_count = sum(1 for u in selected_units if u.unit_id == '__SILENCE__')
        silence_ratio = silence_count / len(selected_units)
        
        if silence_ratio > 0.3:
            issues.append(f"Too many silence units: {silence_ratio:.1%}")
        
        # 判断是否通过
        is_valid = len(issues) == 0 or (avg_quality >= 0.6 and silence_ratio < 0.1)
        
        return is_valid, issues
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        total = self.stats['total_queries']
        if total == 0:
            return self.stats
        
        return {
            **self.stats,
            'fallback_rate_1': self.stats['fallback_level1'] / total,
            'fallback_rate_2': self.stats['fallback_level2'] / total,
            'fallback_rate_3': self.stats['fallback_level3'] / total,
        }
    
    def reset_stats(self):
        """重置统计信息"""
        self.stats = {
            'total_queries': 0,
            'fallback_level1': 0,
            'fallback_level2': 0,
            'fallback_level3': 0,
        }
