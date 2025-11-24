"""测试连续序列功能"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import sqlite3
from core.unit_selector_v2 import UnitSelectorV2
from core.cost_function_v2 import CostFunctionV2
from core.data_structures import TargetUnit, CandidateUnit

# 数据库路径
DB_PATH = "/data/home/sim6g/hajimi/agent4/database/audio_library.db"

def test_sequence_detection():
    """测试连续序列检测"""
    print("=" * 60)
    print("Test: Consecutive Sequence Detection")
    print("=" * 60)
    
    # 连接数据库
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # 查找一个有连续序列的例子
    query = """
        SELECT m1.id as id1, m1.next_morph_id,
               m2.id as id2, m2.prev_morph_id,
               m1.source_file, m1.sequence_index,
               f1.f0_mean as f0_1, f2.f0_mean as f0_2
        FROM audio_morphemes m1
        INNER JOIN audio_morphemes m2 ON m1.next_morph_id = m2.id
        INNER JOIN audio_features f1 ON m1.id = f1.morpheme_id
        INNER JOIN audio_features f2 ON m2.id = f2.morpheme_id
        WHERE m1.next_morph_id IS NOT NULL
        LIMIT 5
    """
    
    # 先执行查询
    cursor.execute(query)
    results = cursor.fetchall()
    
    if not results:
        print("✗ No consecutive sequences found!")
        conn.close()
        return
    
    print(f"✓ Found {len(results)} consecutive pairs")
    print("\nExample pairs:")
    for row in results:
        print(f"  {row['id1']} → {row['id2']}")
        print(f"    Source: {row['source_file'][:40]}...")
        print(f"    Index: {row['sequence_index']} → {row['sequence_index']+1}")
        print(f"    F0: {row['f0_1']:.1f}Hz → {row['f0_2']:.1f}Hz")
        print()
    
    conn.close()


def test_cost_function_boost():
    """测试代价函数的连续序列加成"""
    print("=" * 60)
    print("Test: Cost Function Sequence Boost")
    print("=" * 60)
    
    # 创建代价函数
    cost_fn = CostFunctionV2(
        weights={'concat_f0': 1.0, 'concat_energy': 0.5},
        config={'same_source_boost': 2.0}
    )
    
    # 模拟连续单元
    unit1 = CandidateUnit(
        unit_id='morph_00027',
        audio_path='/path/to/audio.wav',
        f0_mean=440.0,
        energy_mean=0.5,
        source_file='test_song.wav',
        sequence_index=0,
        next_morph_id='morph_00028'
    )
    
    unit2_consecutive = CandidateUnit(
        unit_id='morph_00028',
        audio_path='/path/to/audio.wav',
        f0_mean=450.0,
        energy_mean=0.5,
        source_file='test_song.wav',
        sequence_index=1,
        prev_morph_id='morph_00027'
    )
    
    unit2_different = CandidateUnit(
        unit_id='morph_99999',
        audio_path='/other/audio.wav',
        f0_mean=450.0,
        energy_mean=0.5,
        source_file='other_song.wav',
        sequence_index=0
    )
    
    # 计算代价
    cost_consecutive = cost_fn.concatenation_cost(unit1, unit2_consecutive)
    cost_different = cost_fn.concatenation_cost(unit1, unit2_different)
    
    boost_factor = cost_different / cost_consecutive
    
    print(f"Concatenation cost:")
    print(f"  Consecutive sequence: {cost_consecutive:.4f}")
    print(f"  Different source:     {cost_different:.4f}")
    print(f"  Boost factor:         {boost_factor:.2f}x")
    
    if boost_factor > 5:
        print(f"✓ Consecutive sequence has {boost_factor:.1f}x advantage!")
    else:
        print(f"⚠ Boost factor is only {boost_factor:.1f}x, expected >5x")


def test_sequence_statistics():
    """统计数据库中的序列信息"""
    print("=" * 60)
    print("Test: Database Sequence Statistics")
    print("=" * 60)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 统计
    stats = cursor.execute("""
        SELECT 
            COUNT(*) as total,
            COUNT(source_file) as with_source,
            COUNT(next_morph_id) as with_next,
            AVG(CASE WHEN next_morph_id IS NOT NULL THEN 1.0 ELSE 0.0 END) * 100 as pct_has_next
        FROM audio_morphemes
    """).fetchone()
    
    print(f"Total morphemes: {stats[0]:,}")
    print(f"With source_file: {stats[1]:,} ({stats[1]/stats[0]*100:.1f}%)")
    print(f"With next_morph_id: {stats[2]:,} ({stats[2]/stats[0]*100:.1f}%)")
    print(f"Percentage with continuation: {stats[3]:.1f}%")
    
    # 源文件统计
    source_stats = cursor.execute("""
        SELECT 
            source_file,
            COUNT(*) as morph_count,
            AVG(CASE WHEN next_morph_id IS NOT NULL THEN 1 ELSE 0 END) as continuity_rate
        FROM audio_morphemes
        WHERE source_file IS NOT NULL
        GROUP BY source_file
        ORDER BY morph_count DESC
        LIMIT 5
    """).fetchall()
    
    print("\nTop 5 source files:")
    for row in source_stats:
        print(f"  {row[0][:40]:40s}: {row[1]:4d} morphs, {row[2]*100:.1f}% continuity")
    
    conn.close()


if __name__ == '__main__':
    test_sequence_statistics()
    print()
    test_sequence_detection()
    print()
    test_cost_function_boost()
    print("\n✓ All tests completed!")
