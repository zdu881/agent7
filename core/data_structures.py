"""Data structures for Agent7 synthesis engine."""
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np


@dataclass
class TargetUnit:
    """目标单元规格（来自 MIDI 输入）"""
    
    index: int                              # 在序列中的索引
    phoneme: Optional[str] = None           # 音素标签（可选）
    f0: float = 0.0                         # 目标基频 (Hz)
    duration: float = 0.0                   # 目标时长 (seconds)
    energy: Optional[float] = None          # 目标能量
    start_time: float = 0.0                 # 在合成中的起始时间
    end_time: float = 0.0                   # 在合成中的结束时间
    
    # 上下文信息
    context_prev: Optional[str] = None      # 前一个音素
    context_next: Optional[str] = None      # 后一个音素
    
    # 额外参数
    speaker_id: Optional[str] = None        # 说话人ID（可选）
    vibrato: bool = False                   # 是否有颤音
    
    def __repr__(self):
        return (f"TargetUnit(idx={self.index}, f0={self.f0:.1f}Hz, "
                f"dur={self.duration:.3f}s, phoneme={self.phoneme})")


@dataclass
class CandidateUnit:
    """候选单元（来自数据库）"""
    
    unit_id: str                            # 数据库唯一标识
    audio_path: str                         # 音频文件路径
    start_sample: int = 0                   # 起始采样点
    end_sample: int = 0                     # 结束采样点
    
    # 音学特征
    phoneme: Optional[str] = None           # 音素标签
    f0_mean: float = 0.0                    # 平均基频 (Hz)
    f0_std: float = 0.0                     # 基频标准差
    duration: float = 0.0                   # 时长 (seconds)
    energy_mean: float = 0.0                # 平均能量
    
    # 特征向量
    features: Optional[np.ndarray] = None   # 特征向量（用于匹配）
    
    # 序列信息（Phase 2.5 新增）
    source_file: Optional[str] = None       # 源文件名
    sequence_index: Optional[int] = None    # 在源文件中的序列索引
    prev_morph_id: Optional[str] = None     # 前一个语素ID
    next_morph_id: Optional[str] = None     # 后一个语素ID
    
    # 元数据
    speaker_id: Optional[str] = None        # 说话人ID
    quality_score: float = 1.0              # 质量分数 (0-1)
    
    # 代价缓存
    target_cost: float = 0.0                # 目标代价（计算后缓存）
    concat_cost: float = 0.0                # 拼接代价（计算后缓存）
    
    def __repr__(self):
        return (f"CandidateUnit(id={self.unit_id}, f0={self.f0_mean:.1f}Hz, "
                f"dur={self.duration:.3f}s, phoneme={self.phoneme})")


@dataclass
class SynthesisResult:
    """合成结果"""
    
    waveform: np.ndarray                    # 合成的波形
    sample_rate: int                        # 采样率
    
    # 选择的单元序列
    unit_sequence: List[CandidateUnit]      # 使用的候选单元
    target_sequence: List[TargetUnit]       # 目标单元
    
    # 统计信息
    statistics: dict = field(default_factory=dict)
    
    # 质量指标
    quality_metrics: Optional[dict] = None
    
    def __repr__(self):
        duration = len(self.waveform) / self.sample_rate
        return (f"SynthesisResult(duration={duration:.2f}s, "
                f"num_units={len(self.unit_sequence)}, "
                f"sr={self.sample_rate}Hz)")


@dataclass
class ProsodyFeatures:
    """韵律特征"""
    
    f0_contour: np.ndarray                  # F0 轮廓
    energy_contour: np.ndarray              # 能量轮廓
    tempo_curve: Optional[np.ndarray] = None    # 速度曲线
    vibrato_params: Optional[dict] = None       # 颤音参数
    
    def __repr__(self):
        return f"ProsodyFeatures(f0_len={len(self.f0_contour)})"
