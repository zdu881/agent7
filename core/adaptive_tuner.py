"""Adaptive Parameter Tuner: Context-aware weight adjustment"""
import numpy as np
from typing import List, Dict, Optional
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from core.data_structures import TargetUnit
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdaptiveParameterTuner:
    """自适应参数调整器：根据上下文动态调整权重"""
    
    def __init__(self, base_weights: dict, config: dict = None):
        """初始化
        
        Args:
            base_weights: 基础权重字典
            config: 配置字典
                - adaptation_enabled: 是否启用自适应 (default: True)
                - context_window: 上下文窗口大小 (default: 5)
        """
        self.base_weights = base_weights.copy()
        self.config = config or {}
        self.adaptation_enabled = self.config.get('adaptation_enabled', True)
        self.context_window = self.config.get('context_window', 5)
        
        # 上下文历史
        self.history = {
            'f0_range': [],
            'tempo': [],
            'energy': [],
        }
        
    def get_adaptive_weights(
        self,
        targets: List[TargetUnit],
        position: int
    ) -> dict:
        """获取自适应权重
        
        Args:
            targets: 目标序列
            position: 当前位置
            
        Returns:
            调整后的权重字典
        """
        if not self.adaptation_enabled:
            return self.base_weights.copy()
        
        # 分析当前上下文
        context = self._analyze_context(targets, position)
        
        # 调整权重
        adapted_weights = self.base_weights.copy()
        
        # 1. 根据 F0 范围调整
        adapted_weights = self._adapt_by_f0_range(adapted_weights, context)
        
        # 2. 根据节奏速度调整
        adapted_weights = self._adapt_by_tempo(adapted_weights, context)
        
        # 3. 根据情感强度调整
        adapted_weights = self._adapt_by_emotion(adapted_weights, context)
        
        return adapted_weights
    
    def _analyze_context(
        self,
        targets: List[TargetUnit],
        position: int
    ) -> Dict:
        """分析当前上下文"""
        # 获取上下文窗口
        start = max(0, position - self.context_window)
        end = min(len(targets), position + self.context_window + 1)
        window = targets[start:end]
        
        context = {}
        
        # F0 范围
        f0_values = [t.f0 for t in window if t.f0 > 0]
        if f0_values:
            context['f0_mean'] = np.mean(f0_values)
            context['f0_std'] = np.std(f0_values)
            context['f0_range'] = np.max(f0_values) - np.min(f0_values)
        else:
            context['f0_mean'] = 440.0
            context['f0_std'] = 50.0
            context['f0_range'] = 100.0
        
        # 节奏（duration 变化率）
        durations = [t.duration for t in window if t.duration > 0]
        if len(durations) >= 2:
            tempo_variation = np.std(durations) / np.mean(durations)
            context['tempo_variation'] = tempo_variation
        else:
            context['tempo_variation'] = 0.3
        
        # 能量
        energies = [t.energy for t in window if hasattr(t, 'energy') and t.energy > 0]
        if energies:
            context['energy_mean'] = np.mean(energies)
            context['energy_std'] = np.std(energies)
        else:
            context['energy_mean'] = 0.5
            context['energy_std'] = 0.1
        
        return context
    
    def _adapt_by_f0_range(self, weights: dict, context: Dict) -> dict:
        """根据 F0 范围调整权重"""
        f0_range = context.get('f0_range', 100.0)
        f0_mean = context.get('f0_mean', 440.0)
        
        # 分类 F0 范围
        if f0_range < 50:
            # 窄范围（单调）- 降低 F0 权重，提高连续性
            weights['f0'] *= 0.8
            weights['concat_f0'] *= 1.3
            logger.debug(f"Narrow F0 range ({f0_range:.1f}Hz): Prioritize continuity")
            
        elif f0_range > 300:
            # 宽范围（变化大）- 提高 F0 权重
            weights['f0'] *= 1.4
            weights['concat_f0'] *= 0.9
            logger.debug(f"Wide F0 range ({f0_range:.1f}Hz): Prioritize F0 accuracy")
        
        # 高音区额外调整
        if f0_mean > 700:
            weights['f0'] *= 1.2
            logger.debug(f"High pitch ({f0_mean:.1f}Hz): Increase F0 weight")
        
        return weights
    
    def _adapt_by_tempo(self, weights: dict, context: Dict) -> dict:
        """根据节奏速度调整权重"""
        tempo_var = context.get('tempo_variation', 0.3)
        
        if tempo_var < 0.2:
            # 稳定节奏 - 提高 duration 权重
            weights['duration'] *= 1.3
            logger.debug(f"Stable tempo (var={tempo_var:.2f}): Prioritize duration match")
            
        elif tempo_var > 0.5:
            # 变化节奏 - 降低 duration 权重，允许更多灵活性
            weights['duration'] *= 0.7
            logger.debug(f"Variable tempo (var={tempo_var:.2f}): Allow duration flexibility")
        
        return weights
    
    def _adapt_by_emotion(self, weights: dict, context: Dict) -> dict:
        """根据情感强度调整权重
        
        使用能量作为情感代理
        """
        energy_mean = context.get('energy_mean', 0.5)
        energy_std = context.get('energy_std', 0.1)
        
        # 高能量 = 强情感
        if energy_mean > 0.7:
            # 强调音色一致性
            weights['timbre'] = weights.get('timbre', 1.0) * 1.4
            weights['quality_weight'] = weights.get('quality_weight', 0.5) * 1.2
            logger.debug(f"High energy ({energy_mean:.2f}): Emphasize timbre & quality")
            
        elif energy_mean < 0.3:
            # 低能量 - 放松约束
            weights['timbre'] = weights.get('timbre', 1.0) * 0.8
            logger.debug(f"Low energy ({energy_mean:.2f}): Relax timbre constraint")
        
        # 能量变化大 - 提高连续性
        if energy_std > 0.2:
            weights['concat_energy'] = weights.get('concat_energy', 0.5) * 1.3
            logger.debug(f"High energy variation ({energy_std:.2f}): Prioritize smoothness")
        
        return weights
    
    def update_history(self, target: TargetUnit):
        """更新历史记录"""
        if target.f0 > 0:
            self.history['f0_range'].append(target.f0)
            if len(self.history['f0_range']) > self.context_window * 2:
                self.history['f0_range'].pop(0)
        
        if target.duration > 0:
            self.history['tempo'].append(target.duration)
            if len(self.history['tempo']) > self.context_window * 2:
                self.history['tempo'].pop(0)
        
        if hasattr(target, 'energy') and target.energy > 0:
            self.history['energy'].append(target.energy)
            if len(self.history['energy']) > self.context_window * 2:
                self.history['energy'].pop(0)
    
    def get_global_statistics(self) -> Dict:
        """获取全局统计信息"""
        stats = {}
        
        if self.history['f0_range']:
            stats['f0_mean'] = np.mean(self.history['f0_range'])
            stats['f0_std'] = np.std(self.history['f0_range'])
            stats['f0_min'] = np.min(self.history['f0_range'])
            stats['f0_max'] = np.max(self.history['f0_range'])
        
        if self.history['tempo']:
            stats['tempo_mean'] = np.mean(self.history['tempo'])
            stats['tempo_std'] = np.std(self.history['tempo'])
        
        if self.history['energy']:
            stats['energy_mean'] = np.mean(self.history['energy'])
            stats['energy_std'] = np.std(self.history['energy'])
        
        return stats
    
    def reset_history(self):
        """重置历史"""
        self.history = {
            'f0_range': [],
            'tempo': [],
            'energy': [],
        }
    
    def recommend_weights(self, targets: List[TargetUnit]) -> dict:
        """推荐整体权重配置
        
        分析整个目标序列，推荐最佳权重
        """
        # 全局分析
        f0_values = [t.f0 for t in targets if t.f0 > 0]
        durations = [t.duration for t in targets if t.duration > 0]
        
        recommended = self.base_weights.copy()
        
        if f0_values:
            f0_range = np.max(f0_values) - np.min(f0_values)
            f0_mean = np.mean(f0_values)
            
            # 根据全局特征调整
            if f0_range > 500:
                recommended['f0'] *= 1.5
                logger.info(f"Wide pitch range ({f0_range:.1f}Hz): Increase F0 weight 50%")
            
            if f0_mean > 800:
                recommended['f0'] *= 1.3
                logger.info(f"High pitch register ({f0_mean:.1f}Hz): Increase F0 weight 30%")
        
        if durations:
            tempo_var = np.std(durations) / np.mean(durations)
            
            if tempo_var > 0.6:
                recommended['duration'] *= 0.6
                logger.info(f"High tempo variation ({tempo_var:.2f}): Reduce duration weight")
        
        return recommended
