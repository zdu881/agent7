"""Target processor: Convert MIDI data to target unit sequence."""
import sys
from pathlib import Path
from typing import List, Optional

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'midi_5'))

import numpy as np
from core.data_structures import TargetUnit, ProsodyFeatures

try:
    from midi_processing.midi_parser import MidiProcessor, MidiData
    from midi_processing.f0_generator import generate_f0_sequence, generate_target_sequence
except ImportError:
    print("Warning: midi_5 modules not found, some features will be limited")
    MidiProcessor = None
    MidiData = None


class TargetProcessor:
    """处理合成目标规格（从 MIDI 生成）"""
    
    def __init__(self, config: dict):
        """初始化
        
        Args:
            config: 配置字典，包含:
                - f0_interpolation: F0 插值方法 ('step', 'linear', 'smooth')
                - vibrato_detection: 是否检测颤音
                - context_window: 上下文窗口大小
        """
        self.config = config
        self.f0_interpolation = config.get('f0_interpolation', 'smooth')
        self.vibrato_detection = config.get('vibrato_detection', True)
        self.context_window = config.get('context_window', 2)
        
    def process_midi(
        self,
        midi_path: str,
        track_name: Optional[str] = None
    ) -> List[TargetUnit]:
        """从 MIDI 文件生成目标序列
        
        Args:
            midi_path: MIDI 文件路径
            track_name: 要处理的轨道名称（可选）
            
        Returns:
            目标单元序列
        """
        if MidiProcessor is None:
            raise ImportError("midi_5 modules not available")
        
        # 解析 MIDI
        processor = MidiProcessor()
        midi_data = processor.parse_midi(midi_path)
        
        # 生成目标序列
        targets = generate_target_sequence(
            midi_data,
            track_filter=[track_name] if track_name else None,
            monophonic=True
        )
        
        # 转换为 TargetUnit 对象
        target_units = []
        for i, target in enumerate(targets):
            unit = TargetUnit(
                index=i,
                f0=target.get('f0_hz', target.get('f0', 440.0)),
                duration=target['duration'],
                start_time=target['start_time'],
                end_time=target['end_time'],
                phoneme=target.get('phoneme'),
                energy=target.get('velocity', 64) / 127.0  # 将 velocity 转为 energy
            )
            target_units.append(unit)
        
        # 添加上下文信息
        target_units = self._add_context(target_units)
        
        return target_units
    
    def process_f0_contour(
        self,
        f0_contour: np.ndarray,
        time_stamps: np.ndarray,
        sample_rate: int = 16000
    ) -> List[TargetUnit]:
        """从 F0 轮廓生成目标序列
        
        Args:
            f0_contour: F0 值数组 (Hz)
            time_stamps: 时间戳数组 (seconds)
            sample_rate: 采样率
            
        Returns:
            目标单元序列
        """
        target_units = []
        
        # 简单分段：将连续的有效F0段作为一个单元
        voiced_mask = f0_contour > 0
        
        # 找到连续段
        segments = []
        start_idx = None
        
        for i, is_voiced in enumerate(voiced_mask):
            if is_voiced and start_idx is None:
                start_idx = i
            elif not is_voiced and start_idx is not None:
                segments.append((start_idx, i))
                start_idx = None
        
        if start_idx is not None:
            segments.append((start_idx, len(voiced_mask)))
        
        # 为每个段创建 TargetUnit
        for idx, (start, end) in enumerate(segments):
            f0_seg = f0_contour[start:end]
            time_seg = time_stamps[start:end]
            
            unit = TargetUnit(
                index=idx,
                f0=float(np.mean(f0_seg)),  # 平均 F0
                duration=float(time_seg[-1] - time_seg[0]),
                start_time=float(time_seg[0]),
                end_time=float(time_seg[-1]),
                energy=None  # 暂不提供
            )
            target_units.append(unit)
        
        return target_units
    
    def extract_prosody_features(
        self,
        midi_data: 'MidiData'
    ) -> ProsodyFeatures:
        """提取韵律特征
        
        Args:
            midi_data: MIDI 数据
            
        Returns:
            韵律特征对象
        """
        # 生成 F0 轮廓
        from midi_processing.f0_generator import generate_f0_sequence
        
        f0_sequence = generate_f0_sequence(
            midi_data,
            interpolation=self.f0_interpolation
        )
        
        f0_contour = f0_sequence['f0']
        time_stamps = f0_sequence['time']
        
        # 生成能量轮廓（简化版：与 F0 相关）
        energy_contour = np.where(f0_contour > 0, 0.8, 0.1)
        
        # 检测颤音（简化版：F0 标准差）
        vibrato_params = None
        if self.vibrato_detection:
            f0_std = np.std(f0_contour[f0_contour > 0])
            if f0_std > 10.0:  # 简单阈值
                vibrato_params = {
                    'detected': True,
                    'rate': 5.0,  # Hz
                    'extent': f0_std
                }
        
        return ProsodyFeatures(
            f0_contour=f0_contour,
            energy_contour=energy_contour,
            tempo_curve=None,  # 暂不实现
            vibrato_params=vibrato_params
        )
    
    def _add_context(
        self,
        target_units: List[TargetUnit]
    ) -> List[TargetUnit]:
        """为目标单元添加上下文信息"""
        for i, unit in enumerate(target_units):
            # 前一个音素
            if i > 0:
                unit.context_prev = target_units[i-1].phoneme
            
            # 后一个音素
            if i < len(target_units) - 1:
                unit.context_next = target_units[i+1].phoneme
        
        return target_units
