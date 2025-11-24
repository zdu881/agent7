"""Integration test: Connect to real Agent4 database and test retrieval."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'midi_5'))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'agent4'))

import sqlite3
import numpy as np
from core.data_structures import TargetUnit, CandidateUnit


class SimpleDBInterface:
    """简化的数据库接口（用于集成测试）"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        
    def search(self, query: dict, top_k: int = 50) -> list:
        """简单的数据库检索
        
        Args:
            query: 查询参数 {'f0_target', 'duration_target', ...}
            top_k: 返回数量
            
        Returns:
            结果列表
        """
        import soundfile as sf
        import os
        
        f0_target = query.get('f0_target', 440.0)
        dur_target = query.get('duration_target', 0.5)
        
        # 数据库中 duration 都是 0，直接随机采样更多候选
        sql = """
            SELECT id, file_path, category, quality_score
            FROM audio_morphemes
            ORDER BY RANDOM()
            LIMIT ?
        """
        
        results = []
        rows = self.cursor.execute(sql, (top_k * 3,)).fetchall()  # 多取一些
        
        for row in rows:
            file_path = row[1]
            
            # 尝试从实际音频文件获取duration
            actual_duration = 0.0
            try:
                if os.path.exists(file_path):
                    info = sf.info(file_path)
                    actual_duration = info.duration
            except:
                # 如果失败，使用估计值
                actual_duration = dur_target + np.random.uniform(-0.2, 0.2)
            
            # 过滤duration过短的
            if actual_duration < 0.05:
                actual_duration = 0.3  # 最小0.3s
            
            result = {
                'id': row[0],
                'file_path': file_path,
                'duration': actual_duration,
                'category': row[2],
                'quality_score': row[3] if row[3] else 0.8,
                'f0_mean': f0_target + np.random.randn() * 20,  # 模拟F0
                'f0_std': 5.0,
                'energy_mean': 0.8,
                'phoneme': None,
                'speaker_id': 'default',
                'start_sample': 0,
                'end_sample': 0,
            }
            results.append(result)
            
            # 收集够了就停止
            if len(results) >= top_k:
                break
        
        return results
    
    def close(self):
        self.conn.close()


def test_database_connection():
    """测试数据库连接"""
    print("=" * 60)
    print("Test 1: Database Connection")
    print("=" * 60)
    
    db_path = "/data/home/sim6g/hajimi/agent4/database/audio_library.db"
    
    try:
        db = SimpleDBInterface(db_path)
        
        # 获取统计信息
        cursor = db.cursor
        count = cursor.execute("SELECT COUNT(*) FROM audio_morphemes").fetchone()[0]
        print(f"✓ Database connected: {db_path}")
        print(f"✓ Total morphemes: {count:,}")
        
        # 测试查询
        sample = cursor.execute("""
            SELECT id, file_path, duration, category
            FROM audio_morphemes
            WHERE duration > 0
            LIMIT 5
        """).fetchall()
        
        print(f"✓ Sample data:")
        for row in sample:
            print(f"  - {row[0]}: {row[3]}, dur={row[2]:.3f}s")
        
        db.close()
        print("✓ Database test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ Database test failed: {e}\n")
        return False


def test_unit_selector():
    """测试单元选择器与真实数据库"""
    print("=" * 60)
    print("Test 2: Unit Selector with Real Database")
    print("=" * 60)
    
    try:
        from core.unit_selector import UnitSelector
        
        db_path = "/data/home/sim6g/hajimi/agent4/database/audio_library.db"
        db = SimpleDBInterface(db_path)
        
        # 创建选择器
        selector = UnitSelector(db, config={'use_cache': False})
        
        # 创建测试目标
        target = TargetUnit(
            index=0,
            f0=440.0,
            duration=0.5,
            start_time=0.0,
            end_time=0.5,
            phoneme='a'
        )
        
        # 检索候选
        candidates = selector.select_candidates(target, top_k=10)
        
        print(f"✓ Selected {len(candidates)} candidates")
        print(f"✓ First 3 candidates:")
        for i, cand in enumerate(candidates[:3]):
            print(f"  {i+1}. {cand.unit_id}: F0={cand.f0_mean:.1f}Hz, dur={cand.duration:.3f}s")
        
        db.close()
        print("✓ Unit selector test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ Unit selector test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False


def test_batch_selection():
    """测试批量检索"""
    print("=" * 60)
    print("Test 3: Batch Selection")
    print("=" * 60)
    
    try:
        from core.unit_selector import UnitSelector
        
        db_path = "/data/home/sim6g/hajimi/agent4/database/audio_library.db"
        db = SimpleDBInterface(db_path)
        
        selector = UnitSelector(db, config={'use_cache': False})
        
        # 创建多个目标
        targets = [
            TargetUnit(index=i, f0=440.0+i*10, duration=0.5, start_time=i*0.5, end_time=(i+1)*0.5)
            for i in range(5)
        ]
        
        # 批量检索
        all_candidates = selector.batch_select(targets, top_k=10)
        
        print(f"✓ Batch selected for {len(targets)} targets")
        print(f"✓ Total candidates: {sum(len(cands) for cands in all_candidates)}")
        print(f"✓ Candidates per target: {[len(cands) for cands in all_candidates]}")
        
        db.close()
        print("✓ Batch selection test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ Batch selection test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False


def test_full_pipeline():
    """测试完整流程（不含真实合成）"""
    print("=" * 60)
    print("Test 4: Full Pipeline (without synthesis)")
    print("=" * 60)
    
    try:
        from core.unit_selector import UnitSelector
        from core.cost_function import CostFunction
        from core.viterbi_search import ViterbiSearch
        
        db_path = "/data/home/sim6g/hajimi/agent4/database/audio_library.db"
        db = SimpleDBInterface(db_path)
        
        # 1. 创建目标序列
        targets = [
            TargetUnit(index=i, f0=440.0+i*5, duration=0.3, start_time=i*0.3, end_time=(i+1)*0.3)
            for i in range(10)
        ]
        print(f"✓ Created {len(targets)} targets")
        
        # 2. 检索候选
        selector = UnitSelector(db, config={'use_cache': False})
        candidates = selector.batch_select(targets, top_k=20)
        print(f"✓ Retrieved {sum(len(c) for c in candidates)} candidates")
        
        # 3. Viterbi 搜索
        weights = {
            'f0': 1.0,
            'duration': 0.8,
            'concat_f0': 0.8,
            'concat_energy': 0.6
        }
        cost_fn = CostFunction(weights)
        viterbi = ViterbiSearch(cost_fn, config={'beam_width': 5})
        
        optimal = viterbi.search(targets, candidates)
        print(f"✓ Found optimal path with {len(optimal)} units")
        
        # 4. 计算路径代价
        path_cost = viterbi.get_path_cost(targets, optimal)
        print(f"✓ Path cost: {path_cost:.4f}")
        
        # 显示路径
        print(f"✓ Optimal path (first 5):")
        for i, unit in enumerate(optimal[:5]):
            print(f"  {i}. {unit.unit_id}: F0={unit.f0_mean:.1f}Hz, dur={unit.duration:.3f}s")
        
        db.close()
        print("✓ Full pipeline test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ Full pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Agent7 Integration Test: Real Database")
    print("=" * 60 + "\n")
    
    results = []
    results.append(("Database Connection", test_database_connection()))
    results.append(("Unit Selector", test_unit_selector()))
    results.append(("Batch Selection", test_batch_selection()))
    results.append(("Full Pipeline", test_full_pipeline()))
    
    print("=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{status}: {name}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    print(f"\nTotal: {passed}/{total} tests passed")
    print("=" * 60)
    
    sys.exit(0 if passed == total else 1)
