"""Main synthesis engine: Orchestrates all modules."""
import sys
from pathlib import Path
import logging
import time
from typing import List, Optional, Dict

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'midi_5'))

import numpy as np
import soundfile as sf
import yaml

from core.data_structures import TargetUnit, CandidateUnit, SynthesisResult
from core.target_processor import TargetProcessor
from core.unit_selector_v2 import UnitSelectorV2
from core.cost_function_v2 import CostFunctionV2
from core.quality_assurance import QualityAssurance
from core.adaptive_tuner import AdaptiveParameterTuner
from core.viterbi_search import ViterbiSearch
from core.waveform_synthesizer import WaveformSynthesizer
from core.database_adapter import DatabaseAdapter


class SynthesisEngine:
    """主合成引擎：协调所有模块"""
    
    def __init__(self, config_path: Optional[str] = None):
        """初始化引擎
        
        Args:
            config_path: 配置文件路径（YAML）
        """
        # 日志
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # 加载配置
        if config_path and Path(config_path).exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        else:
            # 使用默认配置
            self.config = self._default_config()
        
        # 初始化组件
        self._init_components()
        self.logger = logging.getLogger(__name__)
        
    def _init_components(self):
        """初始化所有组件"""
        # 数据库接口
        db_config = self.config.get('database', {})
        db_path = db_config.get('path', '')
        if db_path and Path(db_path).exists():
            self.db = DatabaseAdapter(db_path)
            self.logger.info(f"Database loaded: {db_path}")
        else:
            self.db = None
            self.logger.warning(f"Database interface not available (path: {db_path})")
        
        # 目标处理器
        target_config = self.config.get('target', {})
        self.target_processor = TargetProcessor(target_config)
        
        # 单元选择器 V2 (带 FAISS)
        selector_config = self.config.get('unit_selection', {})
        index_path = db_config.get('index_path')
        self.unit_selector = UnitSelectorV2(
            db_path=db_path,
            index_path=index_path,
            config=selector_config
        )
        
        # 代价函数 V2 (连续性优化)
        cost_config = self.config.get('costs', {})
        cost_weights = cost_config.get('weights', {})
        phase2_config = self.config.get('phase2', {})
        self.cost_function = CostFunctionV2(
            weights=cost_weights,
            config=phase2_config
        )
        
        # 质量保证模块
        self.qa = QualityAssurance(config=phase2_config)
        
        # 自适应参数调整器
        self.tuner = AdaptiveParameterTuner(
            base_weights=cost_weights,
            config=phase2_config
        )
        
        # Viterbi 搜索
        viterbi_config = self.config.get('viterbi', {})
        self.viterbi = ViterbiSearch(self.cost_function, viterbi_config)
        
        # 波形合成器
        synthesis_config = self.config.get('synthesis', {})
        self.synthesizer = WaveformSynthesizer(synthesis_config)
        
        self.sr = synthesis_config.get('sample_rate', 16000)
    
    def synthesize_from_midi(
        self,
        midi_path: str,
        output_path: str,
        track_name: Optional[str] = None
    ) -> SynthesisResult:
        """从 MIDI 文件合成音频
        
        Args:
            midi_path: MIDI 文件路径
            track_name: 要处理的轨道名称（可选）
            output_path: 输出音频路径
            
        Returns:
            合成结果对象
        """
        self.logger.info(f"Synthesizing from MIDI: {midi_path}")
        start_time = time.time()
        
        # 1. 处理 MIDI → 目标序列
        self.logger.info("Step 1: Processing MIDI to target sequence...")
        targets = self.target_processor.process_midi(midi_path, track_name)
        self.logger.info(f"  Generated {len(targets)} target units")
        
        # 2. 合成
        result = self.synthesize_from_targets(targets, output_path)
        
        # 统计信息
        elapsed = time.time() - start_time
        result.statistics['total_time'] = elapsed
        result.statistics['rtf'] = elapsed / (len(result.waveform) / self.sr)
        
        self.logger.info(f"Synthesis completed in {elapsed:.2f}s "
                        f"(RTF: {result.statistics['rtf']:.3f}x)")
        
        return result
    
    def synthesize_from_targets(
        self,
        targets: List[TargetUnit],
        output_path: str
    ) -> SynthesisResult:
        """从目标序列合成音频（高级 API）
        
        Args:
            targets: 目标单元序列
            output_path: 输出音频路径
            
        Returns:
            合成结果对象
        """
        if not targets:
            raise ValueError("Empty target sequence")
        
        # 执行完整流程
        waveform, unit_sequence = self._full_pipeline(targets)
        
        # 保存音频
        sf.write(output_path, waveform, self.sr)
        self.logger.info(f"Saved synthesized audio to {output_path}")
        
        # 构建结果
        result = SynthesisResult(
            waveform=waveform,
            sample_rate=self.sr,
            unit_sequence=unit_sequence,
            target_sequence=targets,
            statistics={
                'num_targets': len(targets),
                'num_units': len(unit_sequence),
                'duration': len(waveform) / self.sr
            }
        )
        
        return result
    
    def _full_pipeline(
        self,
        targets: List[TargetUnit]
    ) -> tuple:
        """完整合成流程 (Phase 2 增强版)
        
        Returns:
            (waveform, unit_sequence)
        """
        # 1. 自适应权重调整
        self.logger.info("Step 2a: Adaptive parameter tuning...")
        adapted_weights = self.tuner.recommend_weights(targets)
        self.cost_function.update_weights(adapted_weights)
        
        # 2. 候选检索 (带冗余)
        self.logger.info("Step 2b: Retrieving candidate units...")
        top_k = self.config.get('unit_selection', {}).get('top_k', 50)
        all_candidates = []
        
        for i, target in enumerate(targets):
            # 检索候选
            candidates = self.unit_selector.select_candidates(target, top_k=top_k)
            
            # 应用冗余策略
            candidates = self.qa.apply_redundancy(candidates, top_k=top_k)
            
            # 回退策略（确保足够候选）
            if len(candidates) < 10:
                candidates, level = self.qa.ensure_candidates(
                    target, candidates, self.unit_selector, min_candidates=10
                )
                if level > 0:
                    self.logger.warning(f"Target {i}: Fallback level {level} activated")
            
            all_candidates.append(candidates)
        
        total_candidates = sum(len(cands) for cands in all_candidates)
        self.logger.info(f"  Retrieved {total_candidates} candidates "
                        f"({len(all_candidates)} targets × ~{top_k} each)")
        
        # 3. Viterbi 搜索
        self.logger.info("Step 3: Running Viterbi search...")
        optimal_units = self.viterbi.search(targets, all_candidates)
        
        if not optimal_units:
            raise RuntimeError("Viterbi search failed to find a path")
        
        path_cost = self.viterbi.get_path_cost(targets, optimal_units)
        self.logger.info(f"  Found optimal path (cost: {path_cost:.2f})")
        
        # 4. 序列验证
        is_valid, issues = self.qa.validate_sequence(optimal_units, targets)
        if not is_valid:
            self.logger.warning(f"Sequence validation issues: {issues}")
        
        # 5. 波形合成
        self.logger.info("Step 4: Synthesizing waveform...")
        waveform = self.synthesizer.synthesize(optimal_units, targets)
        self.logger.info(f"  Generated {len(waveform)/self.sr:.2f}s audio")
        
        return waveform, optimal_units
    
    @staticmethod
    def _default_config() -> dict:
        """默认配置"""
        return {
            'database': {
                'path': '/data/home/sim6g/hajimi/agent4/database/audio_library.db',
                'cache_size': 1000,
            },
            'target': {
                'f0_interpolation': 'smooth',
                'vibrato_detection': True,
                'context_window': 2,
            },
            'unit_selection': {
                'top_k': 50,
                'use_cache': True,
            },
            'costs': {
                'weights': {
                    'f0': 1.0,
                    'duration': 0.8,
                    'phoneme': 2.0,
                    'spectral': 1.5,
                    'concat_spectral': 1.0,
                    'concat_f0': 0.8,
                    'concat_energy': 0.6,
                }
            },
            'viterbi': {
                'beam_width': None,  # Full search
                'pruning_threshold': 100.0,
            },
            'synthesis': {
                'sample_rate': 16000,
                'pitch_shift_method': 'psola',
                'time_stretch_method': 'wsola',
                'crossfade_duration': 0.01,
                'post_processing': {
                    'enable': True,
                    'normalize': True,
                    'highpass': True,
                    'remove_dc': True,
                    'limit': True,
                }
            }
        }
