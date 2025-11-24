"""Simple test: Basic functionality of Agent7 modules."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from core.data_structures import TargetUnit, CandidateUnit
from core.cost_function import CostFunction
from core.viterbi_search import ViterbiSearch


def test_data_structures():
    """测试数据结构"""
    print("Testing data structures...")
    
    target = TargetUnit(
        index=0,
        f0=440.0,
        duration=0.5,
        start_time=0.0,
        end_time=0.5,
        phoneme='a'
    )
    
    candidate = CandidateUnit(
        unit_id='test_001',
        audio_path='/path/to/audio.wav',
        f0_mean=445.0,
        duration=0.48,
        phoneme='a'
    )
    
    print(f"  Target: {target}")
    print(f"  Candidate: {candidate}")
    print("✓ Data structures OK\n")


def test_cost_function():
    """测试代价函数"""
    print("Testing cost function...")
    
    weights = {
        'f0': 1.0,
        'duration': 0.8,
        'phoneme': 2.0,
        'concat_f0': 0.8,
        'concat_energy': 0.6
    }
    
    cost_fn = CostFunction(weights)
    
    # 目标代价
    target = TargetUnit(index=0, f0=440.0, duration=0.5, phoneme='a')
    candidate = CandidateUnit(
        unit_id='test_001',
        audio_path='/path/to/audio.wav',
        f0_mean=445.0,
        duration=0.48,
        phoneme='a'
    )
    
    target_cost = cost_fn.target_cost(target, candidate)
    print(f"  Target cost: {target_cost:.4f}")
    
    # 拼接代价
    cand1 = CandidateUnit(
        unit_id='test_001',
        audio_path='/path/to/audio1.wav',
        f0_mean=440.0,
        energy_mean=0.8
    )
    cand2 = CandidateUnit(
        unit_id='test_002',
        audio_path='/path/to/audio2.wav',
        f0_mean=445.0,
        energy_mean=0.85
    )
    
    concat_cost = cost_fn.concatenation_cost(cand1, cand2)
    print(f"  Concatenation cost: {concat_cost:.4f}")
    print("✓ Cost function OK\n")


def test_viterbi_search():
    """测试 Viterbi 搜索"""
    print("Testing Viterbi search...")
    
    # 创建简单的测试用例
    targets = [
        TargetUnit(index=0, f0=440.0, duration=0.5),
        TargetUnit(index=1, f0=445.0, duration=0.5),
        TargetUnit(index=2, f0=450.0, duration=0.5),
    ]
    
    candidates = [
        [
            CandidateUnit(unit_id=f't0_c{i}', audio_path='', f0_mean=440.0+i*2, duration=0.5)
            for i in range(3)
        ],
        [
            CandidateUnit(unit_id=f't1_c{i}', audio_path='', f0_mean=445.0+i*2, duration=0.5)
            for i in range(3)
        ],
        [
            CandidateUnit(unit_id=f't2_c{i}', audio_path='', f0_mean=450.0+i*2, duration=0.5)
            for i in range(3)
        ],
    ]
    
    # 创建代价函数和搜索器
    weights = {'f0': 1.0, 'duration': 0.8, 'concat_f0': 0.8}
    cost_fn = CostFunction(weights)
    viterbi = ViterbiSearch(cost_fn)
    
    # 搜索最优路径
    optimal = viterbi.search(targets, candidates)
    
    print(f"  Optimal path length: {len(optimal)}")
    print(f"  Optimal units: {[u.unit_id for u in optimal]}")
    
    # 计算路径代价
    path_cost = viterbi.get_path_cost(targets, optimal)
    print(f"  Path cost: {path_cost:.4f}")
    print("✓ Viterbi search OK\n")


def test_beam_search():
    """测试 Beam search"""
    print("Testing Beam search...")
    
    targets = [
        TargetUnit(index=i, f0=440.0+i*5, duration=0.5)
        for i in range(5)
    ]
    
    candidates = [
        [
            CandidateUnit(unit_id=f't{i}_c{j}', audio_path='', 
                         f0_mean=440.0+i*5+j*2, duration=0.5)
            for j in range(10)
        ]
        for i in range(5)
    ]
    
    weights = {'f0': 1.0, 'duration': 0.8, 'concat_f0': 0.8}
    cost_fn = CostFunction(weights)
    
    # 带 beam search
    viterbi_beam = ViterbiSearch(cost_fn, config={'beam_width': 3})
    optimal_beam = viterbi_beam.search(targets, candidates)
    
    print(f"  Beam search path length: {len(optimal_beam)}")
    print(f"  First 3 units: {[u.unit_id for u in optimal_beam[:3]]}")
    print("✓ Beam search OK\n")


if __name__ == '__main__':
    print("=" * 60)
    print("Agent7 Basic Tests")
    print("=" * 60 + "\n")
    
    test_data_structures()
    test_cost_function()
    test_viterbi_search()
    test_beam_search()
    
    print("=" * 60)
    print("✓ All basic tests passed!")
    print("=" * 60)
