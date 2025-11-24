"""测试 Phase 1: 预提取特征 + FAISS 索引性能"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import numpy as np
from core.data_structures import TargetUnit
from core.unit_selector_v2 import UnitSelectorV2


def test_phase1_performance():
    """测试 Phase 1 性能提升"""
    print("="*60)
    print("Phase 1 Performance Test")
    print("="*60)
    
    # 初始化
    db_path = str(Path(__file__).parent.parent / '../agent4/database/audio_library.db')
    index_path = str(Path(__file__).parent.parent / '../agent4/database/embeddings_index')
    
    print(f"\nDatabase: {db_path}")
    print(f"Index: {index_path}")
    
    # 测试配置
    configs = [
        {
            'name': 'V2 with FAISS',
            'use_index': True,
        },
        {
            'name': 'V2 without FAISS (SQL only)',
            'use_index': False,
        }
    ]
    
    # 测试查询
    test_targets = [
        TargetUnit(f0=440.0, duration=0.15, phoneme='a', energy=0.5),
        TargetUnit(f0=523.25, duration=0.20, phoneme='e', energy=0.6),
        TargetUnit(f0=698.46, duration=0.12, phoneme='i', energy=0.55),
        TargetUnit(f0=261.63, duration=0.25, phoneme='o', energy=0.4),
        TargetUnit(f0=880.0, duration=0.10, phoneme='u', energy=0.7),
    ]
    
    print(f"\nTest queries: {len(test_targets)}")
    print()
    
    results = {}
    
    for config in configs:
        name = config['name']
        print(f"\n{'='*60}")
        print(f"Testing: {name}")
        print(f"{'='*60}")
        
        # 初始化选择器
        selector = UnitSelectorV2(
            db_path=db_path,
            index_path=index_path if config['use_index'] else None,
            config={'f0_tolerance': 0.3, 'duration_tolerance': 0.5}
        )
        
        # Warm up
        _ = selector.select_candidates(test_targets[0], top_k=50)
        
        # 性能测试
        times = []
        candidate_counts = []
        
        for i, target in enumerate(test_targets, 1):
            start = time.time()
            candidates = selector.select_candidates(target, top_k=50)
            elapsed = (time.time() - start) * 1000  # ms
            
            times.append(elapsed)
            candidate_counts.append(len(candidates))
            
            print(f"  Query {i}: {elapsed:.2f}ms, {len(candidates)} candidates")
        
        selector.close()
        
        # 统计
        avg_time = np.mean(times)
        min_time = np.min(times)
        max_time = np.max(times)
        avg_candidates = np.mean(candidate_counts)
        
        print(f"\nStatistics:")
        print(f"  Avg time: {avg_time:.2f}ms")
        print(f"  Min time: {min_time:.2f}ms")
        print(f"  Max time: {max_time:.2f}ms")
        print(f"  Avg candidates: {avg_candidates:.1f}")
        
        results[name] = {
            'avg_time': avg_time,
            'min_time': min_time,
            'max_time': max_time,
            'avg_candidates': avg_candidates,
        }
    
    # 对比
    print(f"\n{'='*60}")
    print("Performance Comparison")
    print(f"{'='*60}")
    
    if len(results) == 2:
        v2_faiss = results['V2 with FAISS']
        v2_sql = results['V2 without FAISS (SQL only)']
        
        speedup = v2_sql['avg_time'] / v2_faiss['avg_time']
        
        print(f"\nWith FAISS:    {v2_faiss['avg_time']:.2f}ms")
        print(f"Without FAISS: {v2_sql['avg_time']:.2f}ms")
        print(f"Speedup:       {speedup:.2f}x")
        
        if speedup >= 3.0:
            print("\n✓ Phase 1 目标达成：检索速度提升 ≥3x")
        elif speedup >= 2.0:
            print("\n⚠ 部分达成：检索速度提升 2-3x")
        else:
            print("\n✗ 未达到目标：检索速度提升 <2x")
    
    print(f"\n{'='*60}")
    print("✓ Test completed!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    test_phase1_performance()
