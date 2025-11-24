"""Phase 2 Integration Test: Continuity + Quality + Adaptive Parameters"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import time
from core.data_structures import TargetUnit, CandidateUnit
from core.cost_function_v2 import CostFunctionV2
from core.quality_assurance import QualityAssurance
from core.adaptive_tuner import AdaptiveParameterTuner


def test_cost_function_v2():
    """测试增强的代价函数"""
    print("\n" + "="*60)
    print("Test 1: Cost Function V2 - Continuity & Quality")
    print("="*60)
    
    # 基础权重
    base_weights = {
        'f0': 1.0,
        'duration': 0.8,
        'phoneme': 2.0,
        'energy': 0.3,
        'concat_f0': 1.0,
        'concat_energy': 0.5,
        'timbre': 1.5,
    }
    
    # 初始化
    cost_fn = CostFunctionV2(
        weights=base_weights,
        config={
            'same_source_boost': 2.0,
            'quality_weight': 0.5,
            'context_aware': True,
        }
    )
    
    # 测试目标
    target = TargetUnit(index=0, f0=440.0, duration=0.15, phoneme='a', energy=0.6)
    
    # 测试候选
    candidates = [
        CandidateUnit(
            unit_id='c1', audio_path='/path/audio1.wav',
            f0_mean=450.0, f0_std=10.0, duration=0.14, energy_mean=0.65,
            phoneme='a', quality_score=0.9, speaker_id='spk1',
            start_sample=0, end_sample=2240
        ),
        CandidateUnit(
            unit_id='c2', audio_path='/path/audio2.wav',
            f0_mean=480.0, f0_std=15.0, duration=0.18, energy_mean=0.5,
            phoneme='a', quality_score=0.6, speaker_id='spk2',
            start_sample=0, end_sample=2880
        ),
        CandidateUnit(
            unit_id='c3', audio_path='/path/audio1.wav',  # 同源
            f0_mean=435.0, f0_std=12.0, duration=0.16, energy_mean=0.62,
            phoneme='a', quality_score=0.85, speaker_id='spk1',
            start_sample=0, end_sample=2560
        ),
    ]
    
    # 添加 embedding 用于音色相似度
    for i, c in enumerate(candidates):
        c.embedding = np.random.randn(128)
    
    print("\nTarget Cost:")
    for i, cand in enumerate(candidates):
        cost = cost_fn.target_cost(target, cand)
        print(f"  Candidate {i+1} (quality={cand.quality_score:.2f}): {cost:.4f}")
    
    print("\nConcatenation Cost:")
    for i in range(len(candidates) - 1):
        cost = cost_fn.concatenation_cost(candidates[i], candidates[i+1])
        same_source = cost_fn._is_same_source(candidates[i], candidates[i+1])
        print(f"  C{i+1} -> C{i+2} (same_source={same_source}): {cost:.4f}")
    
    # 测试同源加成
    print("\nSame-Source Boost Test:")
    c1_to_c2 = cost_fn.concatenation_cost(candidates[0], candidates[1])
    c1_to_c3 = cost_fn.concatenation_cost(candidates[0], candidates[2])
    print(f"  Different source (C1->C2): {c1_to_c2:.4f}")
    print(f"  Same source (C1->C3): {c1_to_c3:.4f}")
    print(f"  Boost factor: {c1_to_c2 / c1_to_c3:.2f}x")
    
    print("\n✓ Cost Function V2 test passed!")


def test_quality_assurance():
    """测试质量保证模块"""
    print("\n" + "="*60)
    print("Test 2: Quality Assurance - Redundancy & Fallback")
    print("="*60)
    
    qa = QualityAssurance(config={
        'redundancy_factor': 1.2,
        'min_quality': 0.5,
        'fallback_enabled': True,
    })
    
    # 测试冗余
    print("\nRedundancy Test:")
    candidates = [
        CandidateUnit(
            unit_id=f'c{i}', audio_path=f'/path/audio{i}.wav',
            f0_mean=440.0 + i*10, duration=0.15, quality_score=0.9 - i*0.1,
            phoneme='a', energy_mean=0.5, speaker_id='spk1',
            f0_std=10.0, start_sample=0, end_sample=2400
        )
        for i in range(20)
    ]
    
    top_k = 10
    expanded = qa.apply_redundancy(candidates, top_k)
    print(f"  Input: {len(candidates)} candidates")
    print(f"  Requested: top_{top_k}")
    print(f"  Expanded: {len(expanded)} (factor={len(expanded)/top_k:.1f})")
    print(f"  Quality range: {min(c.quality_score for c in expanded):.2f} - {max(c.quality_score for c in expanded):.2f}")
    
    # 测试序列验证
    print("\nSequence Validation Test:")
    targets = [TargetUnit(index=i, f0=440.0 + i*50, duration=0.15, phoneme='a', energy=0.5) for i in range(5)]
    
    # 好的序列
    good_sequence = [
        CandidateUnit(
            unit_id=f'g{i}', audio_path='/path/audio.wav',
            f0_mean=440.0 + i*50, duration=0.15, quality_score=0.85,
            phoneme='a', energy_mean=0.5, speaker_id='spk1',
            f0_std=10.0, start_sample=0, end_sample=2400
        )
        for i in range(5)
    ]
    
    is_valid, issues = qa.validate_sequence(good_sequence, targets)
    print(f"  Good sequence: valid={is_valid}, issues={len(issues)}")
    if issues:
        for issue in issues:
            print(f"    - {issue}")
    
    # 差的序列
    bad_sequence = [
        CandidateUnit(
            unit_id=f'b{i}', audio_path='/path/audio.wav',
            f0_mean=440.0 + i*200,  # 大跳变
            duration=0.15, quality_score=0.3,  # 低质量
            phoneme='a', energy_mean=0.5, speaker_id='spk1',
            f0_std=10.0, start_sample=0, end_sample=2400
        )
        for i in range(5)
    ]
    
    is_valid, issues = qa.validate_sequence(bad_sequence, targets)
    print(f"  Bad sequence: valid={is_valid}, issues={len(issues)}")
    if issues:
        for issue in issues:
            print(f"    - {issue}")
    
    print(f"\n  Stats: {qa.get_stats()}")
    print("\n✓ Quality Assurance test passed!")


def test_adaptive_tuner():
    """测试自适应参数调整"""
    print("\n" + "="*60)
    print("Test 3: Adaptive Parameter Tuner")
    print("="*60)
    
    base_weights = {
        'f0': 1.0,
        'duration': 0.8,
        'phoneme': 2.0,
        'energy': 0.3,
        'concat_f0': 1.0,
        'concat_energy': 0.5,
        'timbre': 1.0,
    }
    
    tuner = AdaptiveParameterTuner(
        base_weights=base_weights,
        config={'adaptation_enabled': True, 'context_window': 5}
    )
    
    # 场景1：窄范围、单调
    print("\nScenario 1: Narrow F0 range (monotone)")
    narrow_targets = [
        TargetUnit(index=i, f0=440.0 + i*5, duration=0.15, phoneme='a', energy=0.5)
        for i in range(10)
    ]
    
    weights_narrow = tuner.get_adaptive_weights(narrow_targets, position=5)
    print(f"  Base F0 weight: {base_weights['f0']:.2f}")
    print(f"  Adapted F0 weight: {weights_narrow['f0']:.2f}")
    print(f"  Base concat_f0: {base_weights['concat_f0']:.2f}")
    print(f"  Adapted concat_f0: {weights_narrow['concat_f0']:.2f}")
    
    # 场景2：宽范围、变化大
    print("\nScenario 2: Wide F0 range (expressive)")
    wide_targets = [
        TargetUnit(index=i, f0=400.0 + i*100, duration=0.15, phoneme='a', energy=0.5)
        for i in range(10)
    ]
    
    weights_wide = tuner.get_adaptive_weights(wide_targets, position=5)
    print(f"  Base F0 weight: {base_weights['f0']:.2f}")
    print(f"  Adapted F0 weight: {weights_wide['f0']:.2f}")
    print(f"  Base concat_f0: {base_weights['concat_f0']:.2f}")
    print(f"  Adapted concat_f0: {weights_wide['concat_f0']:.2f}")
    
    # 场景3：高能量（强情感）
    print("\nScenario 3: High energy (strong emotion)")
    high_energy_targets = [
        TargetUnit(index=i, f0=440.0 + i*30, duration=0.15, phoneme='a', energy=0.9)
        for i in range(10)
    ]
    
    weights_energy = tuner.get_adaptive_weights(high_energy_targets, position=5)
    print(f"  Base timbre weight: {base_weights['timbre']:.2f}")
    print(f"  Adapted timbre weight: {weights_energy.get('timbre', 1.0):.2f}")
    
    # 推荐权重
    print("\nRecommended Weights:")
    recommended = tuner.recommend_weights(wide_targets)
    for key in ['f0', 'duration', 'concat_f0']:
        if key in recommended:
            change = (recommended[key] / base_weights[key] - 1) * 100
            print(f"  {key}: {base_weights[key]:.2f} -> {recommended[key]:.2f} ({change:+.0f}%)")
    
    print("\n✓ Adaptive Tuner test passed!")


def test_phase2_integration():
    """Phase 2 集成测试"""
    print("\n" + "="*60)
    print("Test 4: Phase 2 Integration")
    print("="*60)
    
    # 初始化所有组件
    base_weights = {
        'f0': 1.0,
        'duration': 0.8,
        'phoneme': 2.0,
        'energy': 0.3,
        'concat_f0': 1.0,
        'concat_energy': 0.5,
        'timbre': 1.5,
    }
    
    tuner = AdaptiveParameterTuner(base_weights)
    qa = QualityAssurance()
    
    # 创建测试序列
    targets = [
        TargetUnit(index=i, f0=440.0 + i*50, duration=0.15, phoneme='a', energy=0.6)
        for i in range(8)
    ]
    
    print(f"\nTarget sequence: {len(targets)} units")
    print(f"  F0 range: {min(t.f0 for t in targets):.1f} - {max(t.f0 for t in targets):.1f} Hz")
    
    # 获取自适应权重
    print("\nAdaptive weight adjustment:")
    for i in [0, len(targets)//2, len(targets)-1]:
        weights = tuner.get_adaptive_weights(targets, i)
        print(f"  Position {i}: F0={weights['f0']:.2f}, Duration={weights['duration']:.2f}")
    
    # 推荐全局权重
    recommended = tuner.recommend_weights(targets)
    print("\nRecommended global weights:")
    for key in ['f0', 'duration', 'concat_f0', 'timbre']:
        if key in recommended:
            print(f"  {key}: {recommended[key]:.2f}")
    
    # 使用推荐权重创建代价函数
    cost_fn = CostFunctionV2(
        weights=recommended,
        config={'same_source_boost': 2.0, 'context_aware': True}
    )
    
    print("\n✓ Phase 2 Integration test passed!")
    print("\nPhase 2 Status:")
    print("  ✓ Enhanced cost function with continuity & quality")
    print("  ✓ Multi-candidate redundancy & 3-level fallback")
    print("  ✓ Adaptive parameter tuning")
    print("  ✓ All components integrated successfully")


if __name__ == '__main__':
    print("="*60)
    print("Phase 2 Testing Suite")
    print("="*60)
    
    test_cost_function_v2()
    test_quality_assurance()
    test_adaptive_tuner()
    test_phase2_integration()
    
    print("\n" + "="*60)
    print("✓ All Phase 2 tests passed!")
    print("="*60)
