"""Waveform synthesizer: Generate final audio using Agent6 tools."""
import sys
from pathlib import Path
from typing import List
import logging

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'agent6'))

import numpy as np
import soundfile as sf
from core.data_structures import TargetUnit, CandidateUnit

try:
    from audio_processing.pitch_shift import psola_shift
    from audio_processing.time_stretch import wsola_stretch, match_duration
    from audio_processing.concatenation import concatenate_segments
    from audio_processing.post_processing import enhance_quality
except ImportError:
    print("Warning: agent6 modules not found, synthesis will be limited")
    psola_shift = None
    wsola_stretch = None
    concatenate_segments = None
    enhance_quality = None


class WaveformSynthesizer:
    """波形合成器：组装最终音频"""
    
    def __init__(self, config: dict):
        """初始化
        
        Args:
            config: 配置字典，包含:
                - sample_rate: 采样率
                - pitch_shift_method: 音高变换方法
                - time_stretch_method: 时间拉伸方法
                - crossfade_duration: 交叉淡化时长
                - post_processing: 后处理配置
        """
        self.config = config
        self.sr = config.get('sample_rate', 16000)
        self.pitch_method = config.get('pitch_shift_method', 'psola')
        self.time_method = config.get('time_stretch_method', 'wsola')
        self.crossfade_dur = config.get('crossfade_duration', 0.01)
        self.post_config = config.get('post_processing', {})
        
    def synthesize(
        self,
        unit_sequence: List[CandidateUnit],
        target_sequence: List[TargetUnit]
    ) -> np.ndarray:
        """合成最终音频
        
        Pipeline:
        1. 加载音频片段
        2. 音高调整 (PSOLA)
        3. 时长调整 (WSOLA)
        4. 拼接 (crossfade)
        5. 后处理 (normalization, EQ, limiting)
        
        Args:
            unit_sequence: 选择的候选单元序列
            target_sequence: 目标单元序列
            
        Returns:
            合成的波形
        """
        if len(unit_sequence) != len(target_sequence):
            raise ValueError("Unit and target sequence length mismatch")
        
        if not unit_sequence:
            return np.array([])
        
        # 1. 处理每个单元
        processed_segments = []
        
        for unit, target in zip(unit_sequence, target_sequence):
            try:
                # 加载音频片段
                audio = self._load_segment(unit)
                
                # 音高调整
                if target.f0 > 0 and unit.f0_mean > 0:
                    audio = self._adjust_pitch(audio, unit.f0_mean, target.f0)
                
                # 时长调整
                if target.duration > 0 and len(audio) > 0:
                    audio = self._adjust_duration(audio, unit.duration, target.duration)
                
                processed_segments.append(audio)
                
            except Exception as e:
                logging.warning(f"Failed to process unit {unit.unit_id}: {e}")
                # 使用原始音频作为降级
                try:
                    audio = self._load_segment(unit)
                    processed_segments.append(audio)
                except:
                    # 如果完全失败，插入静音
                    silence = np.zeros(int(target.duration * self.sr))
                    processed_segments.append(silence)
        
        # 2. 拼接所有片段
        if concatenate_segments:
            waveform = concatenate_segments(
                processed_segments,
                self.sr,
                crossfade_duration=self.crossfade_dur
            )
        else:
            # 降级：简单拼接
            waveform = np.concatenate(processed_segments)
        
        # 3. 后处理
        if enhance_quality and self.post_config.get('enable', True):
            waveform = enhance_quality(
                waveform,
                self.sr,
                remove_dc=self.post_config.get('remove_dc', True),
                highpass=self.post_config.get('highpass', True),
                normalize=self.post_config.get('normalize', True),
                limit=self.post_config.get('limit', True)
            )
        
        return waveform
    
    def _load_segment(self, unit: CandidateUnit) -> np.ndarray:
        """从数据库加载音频片段"""
        try:
            # 特殊处理：静音单元
            if unit.unit_id == '__SILENCE__' or not unit.audio_path or unit.audio_path == '':
                # 生成静音片段
                duration = unit.duration if unit.duration > 0 else 0.1
                silence_samples = int(duration * self.sr)
                return np.zeros(silence_samples, dtype=np.float32)
            
            audio, sr = sf.read(unit.audio_path)
            
            # 重采样（如果需要）
            if sr != self.sr:
                from scipy.signal import resample
                target_len = int(len(audio) * self.sr / sr)
                audio = resample(audio, target_len)
            
            # 提取指定片段（如果有起止点）
            if unit.start_sample > 0 or unit.end_sample > 0:
                end = unit.end_sample if unit.end_sample > 0 else len(audio)
                audio = audio[unit.start_sample:end]
            
            # 转换为 float32
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            
            # Level 2.5: 应用变调（如果需要）
            if hasattr(unit, 'pitch_shift_ratio') and unit.pitch_shift_ratio != 1.0:
                try:
                    import sys
                    sys.path.insert(0, '/data/home/sim6g/hajimi/agent6')
                    from audio_processing.pitch_shift import psola_shift
                    
                    # 转换 ratio 到 semitones: ratio = 2^(semitones/12)
                    # semitones = 12 * log2(ratio)
                    semitones = 12 * np.log2(unit.pitch_shift_ratio)
                    
                    logging.info(f"Pitch shifting {unit.unit_id}: {unit.pitch_shift_ratio:.2f}x ({semitones:+.1f} semitones)")
                    audio = psola_shift(audio, sr=self.sr, semitones=semitones, preserve_formants=True)
                except Exception as e:
                    logging.warning(f"Pitch shift failed for {unit.unit_id}: {e}, using original audio")
            
            return audio
            
        except Exception as e:
            logging.error(f"Failed to load audio {unit.audio_path}: {e}")
            raise
    
    def _adjust_pitch(
        self,
        audio: np.ndarray,
        src_f0: float,
        tgt_f0: float
    ) -> np.ndarray:
        """音高调整（调用 Agent6）"""
        if psola_shift is None:
            logging.warning("psola_shift not available, skipping pitch adjustment")
            return audio
        
        # 计算半音数
        semitones = 12 * np.log2(tgt_f0 / src_f0)
        
        # 限制变换范围（避免过度）
        semitones = np.clip(semitones, -12, 12)
        
        try:
            shifted = psola_shift(audio, self.sr, semitones=float(semitones))
            return shifted
        except Exception as e:
            logging.warning(f"Pitch shift failed: {e}, using original")
            return audio
    
    def _adjust_duration(
        self,
        audio: np.ndarray,
        src_dur: float,
        tgt_dur: float
    ) -> np.ndarray:
        """时长调整（调用 Agent6）"""
        if match_duration is None:
            logging.warning("match_duration not available, skipping duration adjustment")
            return audio
        
        try:
            stretched = match_duration(audio, self.sr, tgt_dur)
            return stretched
        except Exception as e:
            logging.warning(f"Duration adjustment failed: {e}, using original")
            return audio
