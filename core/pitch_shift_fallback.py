"""变调回退策略：使用 PSOLA 扩展候选池"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'agent6'))

import logging
from typing import List
import copy
from core.data_structures import TargetUnit, CandidateUnit

logger = logging.getLogger(__name__)


class PitchShiftFallback:
    """变调回退策略：当找不到匹配的候选时，使用变调技术"""
    
    def __init__(self, config: dict = None):
        """初始化
        
        Args:
            config: 配置字典，包含:
                - enabled: 是否启用变调回退
                - max_semitones: 最大变调半音数 (default: 12)
                - prefer_shift_over_silence: 优先变调而非静音 (default: True)
        """
        self.config = config or {}
        self.enabled = self.config.get('enabled', True)
        self.max_semitones = self.config.get('max_semitones', 12)
        self.prefer_shift = self.config.get('prefer_shift_over_silence', True)
    
    def extend_with_pitch_shift(
        self,
        target: TargetUnit,
        candidates: List[CandidateUnit],
        selector: 'UnitSelector',
        min_candidates: int = 10
    ) -> List[CandidateUnit]:
        """使用变调技术扩展候选池
        
        当原始候选不足时，搜索相邻八度的单元并标记需要变调
        
        Args:
            target: 目标单元
            candidates: 当前候选列表
            selector: 单元选择器（用于检索）
            min_candidates: 最小候选数量
            
        Returns:
            扩展后的候选列表
        """
        if not self.enabled:
            return candidates
        
        if len(candidates) >= min_candidates:
            return candidates
        
        logger.info(
            f"Pitch shift fallback: target F0={target.f0:.1f}Hz, "
            f"current candidates={len(candidates)}"
        )
        
        extended = list(candidates)
        
        # 策略 1: 搜索高八度（降调使用）
        if target.f0 < 400:  # 只对中低音使用
            high_target = copy.copy(target)
            high_target.f0 = target.f0 * 2  # 高八度
            
            high_candidates = selector.select_candidates(high_target, top_k=20)
            
            for c in high_candidates:
                c = copy.copy(c)  # 复制避免修改原对象
                c.pitch_shift_ratio = 0.5  # 需要降调 50%
                c.quality_score *= 0.9  # 轻微降低质量分（因为需要变调）
                extended.append(c)
            
            if high_candidates:
                logger.info(
                    f"  Added {len(high_candidates)} high-octave candidates "
                    f"(will be pitch-shifted down)"
                )
        
        # 策略 2: 搜索低八度（升调使用）
        if target.f0 > 200:  # 只对中高音使用
            low_target = copy.copy(target)
            low_target.f0 = target.f0 / 2  # 低八度
            
            low_candidates = selector.select_candidates(low_target, top_k=20)
            
            for c in low_candidates:
                c = copy.copy(c)
                c.pitch_shift_ratio = 2.0  # 需要升调 100%
                c.quality_score *= 0.9  # 轻微降低质量分
                extended.append(c)
            
            if low_candidates:
                logger.info(
                    f"  Added {len(low_candidates)} low-octave candidates "
                    f"(will be pitch-shifted up)"
                )
        
        # 策略 3: 半音微调（±5 半音）
        if len(extended) < min_candidates:
            for semitones in [-5, -3, 3, 5]:
                shift_ratio = 2 ** (semitones / 12)
                shift_target = copy.copy(target)
                shift_target.f0 = target.f0 * shift_ratio
                
                shift_candidates = selector.select_candidates(shift_target, top_k=10)
                
                for c in shift_candidates:
                    c = copy.copy(c)
                    c.pitch_shift_ratio = 1.0 / shift_ratio
                    c.quality_score *= 0.95  # 轻微降低
                    extended.append(c)
                
                if len(extended) >= min_candidates:
                    break
        
        logger.info(
            f"  Total candidates after pitch shift: {len(extended)}"
        )
        
        return extended[:min_candidates * 2]  # 限制最大数量
    
    def calculate_semitones(self, src_f0: float, tgt_f0: float) -> float:
        """计算需要变调的半音数
        
        Args:
            src_f0: 源 F0
            tgt_f0: 目标 F0
            
        Returns:
            半音数（正数=升调，负数=降调）
        """
        import math
        
        if src_f0 <= 0 or tgt_f0 <= 0:
            return 0.0
        
        ratio = tgt_f0 / src_f0
        semitones = 12 * math.log2(ratio)
        
        return semitones
    
    def is_reasonable_shift(self, semitones: float) -> bool:
        """判断变调幅度是否合理
        
        Args:
            semitones: 变调半音数
            
        Returns:
            是否在合理范围内
        """
        return abs(semitones) <= self.max_semitones


# 在 WaveformSynthesizer 中添加变调支持
class PitchShiftSynthesizer:
    """支持变调的波形合成器"""
    
    @staticmethod
    def needs_pitch_shift(unit: CandidateUnit) -> bool:
        """检查是否需要变调"""
        return hasattr(unit, 'pitch_shift_ratio') and unit.pitch_shift_ratio is not None
    
    @staticmethod
    def apply_pitch_shift(audio, src_f0: float, tgt_f0: float, sr: int = 16000):
        """应用 PSOLA 变调
        
        Args:
            audio: 输入音频
            src_f0: 源 F0
            tgt_f0: 目标 F0
            sr: 采样率
            
        Returns:
            变调后的音频
        """
        try:
            from audio_processing.pitch_shift import psola_shift
            
            if abs(tgt_f0 - src_f0) < 1:  # F0 差异小于 1Hz，无需变调
                return audio
            
            # 计算变调比例
            ratio = tgt_f0 / src_f0
            
            # 使用 PSOLA 变调
            shifted = psola_shift(audio, ratio, sr)
            
            logger.info(
                f"Applied PSOLA pitch shift: {src_f0:.1f}Hz → {tgt_f0:.1f}Hz "
                f"(ratio={ratio:.3f})"
            )
            
            return shifted
            
        except ImportError:
            logger.warning("PSOLA not available, returning original audio")
            return audio
        except Exception as e:
            logger.error(f"Pitch shift failed: {e}, returning original audio")
            return audio
