"""MIDI synthesis test: Use Blinding_Lights.mid for end-to-end test."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'midi_5'))

import time
import numpy as np


def test_midi_parsing():
    """测试 MIDI 解析"""
    print("=" * 60)
    print("Test 1: MIDI Parsing")
    print("=" * 60)
    
    try:
        from core.target_processor import TargetProcessor
        
        midi_path = "/data/home/sim6g/hajimi/midi_5/midi_processing/test_midis/Blinding_Lights.mid"
        
        config = {
            'f0_interpolation': 'smooth',
            'vibrato_detection': True,
            'context_window': 2
        }
        
        processor = TargetProcessor(config)
        
        # 解析 MIDI
        print(f"Parsing: {midi_path}")
        targets = processor.process_midi(midi_path, track_name='Lead')
        
        print(f"✓ Parsed MIDI successfully")
        print(f"✓ Generated {len(targets)} target units")
        
        if targets:
            print(f"✓ Duration: {targets[-1].end_time:.2f}s")
            print(f"✓ F0 range: {min(t.f0 for t in targets if t.f0 > 0):.1f} - {max(t.f0 for t in targets):.1f} Hz")
            print(f"✓ First 3 targets:")
            for i, target in enumerate(targets[:3]):
                print(f"  {i}. F0={target.f0:.1f}Hz, dur={target.duration:.3f}s, time={target.start_time:.2f}s")
        
        print("✓ MIDI parsing test passed\n")
        return True, targets
        
    except Exception as e:
        print(f"✗ MIDI parsing test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False, []


def test_candidate_retrieval(targets):
    """测试候选检索"""
    print("=" * 60)
    print("Test 2: Candidate Retrieval")
    print("=" * 60)
    
    if not targets:
        print("✗ No targets available, skipping\n")
        return False, []
    
    try:
        import sqlite3
        from core.unit_selector import UnitSelector
        
        # 使用简化的数据库接口
        sys.path.insert(0, str(Path(__file__).parent))
        from test_integration import SimpleDBInterface
        
        db_path = "/data/home/sim6g/hajimi/agent4/database/audio_library.db"
        db = SimpleDBInterface(db_path)
        
        selector = UnitSelector(db, config={'use_cache': False})
        
        # 只处理前20个目标（加速测试）
        test_targets = targets[:20]
        
        print(f"Retrieving candidates for {len(test_targets)} targets...")
        start_time = time.time()
        
        candidates = selector.batch_select(test_targets, top_k=30)
        
        elapsed = time.time() - start_time
        
        total_candidates = sum(len(c) for c in candidates)
        print(f"✓ Retrieved {total_candidates} candidates in {elapsed:.2f}s")
        print(f"✓ Avg candidates per target: {total_candidates / len(test_targets):.1f}")
        
        db.close()
        print("✓ Candidate retrieval test passed\n")
        return True, candidates
        
    except Exception as e:
        print(f"✗ Candidate retrieval test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False, []


def test_viterbi_search(targets, candidates):
    """测试 Viterbi 搜索"""
    print("=" * 60)
    print("Test 3: Viterbi Search")
    print("=" * 60)
    
    if not targets or not candidates:
        print("✗ No targets/candidates available, skipping\n")
        return False, []
    
    try:
        from core.cost_function import CostFunction
        from core.viterbi_search import ViterbiSearch
        
        # 使用前20个目标
        test_targets = targets[:20]
        test_candidates = candidates[:20]
        
        weights = {
            'f0': 1.0,
            'duration': 0.8,
            'phoneme': 2.0,
            'concat_f0': 0.8,
            'concat_energy': 0.6
        }
        
        cost_fn = CostFunction(weights)
        viterbi = ViterbiSearch(cost_fn, config={'beam_width': 10})
        
        print(f"Running Viterbi search on {len(test_targets)} targets...")
        start_time = time.time()
        
        optimal = viterbi.search(test_targets, test_candidates)
        
        elapsed = time.time() - start_time
        
        print(f"✓ Found optimal path in {elapsed:.2f}s")
        print(f"✓ Path length: {len(optimal)}")
        
        path_cost = viterbi.get_path_cost(test_targets, optimal)
        print(f"✓ Path cost: {path_cost:.4f}")
        
        print(f"✓ Selected units (first 5):")
        for i, unit in enumerate(optimal[:5]):
            target = test_targets[i]
            print(f"  {i}. Target: F0={target.f0:.1f}Hz → Selected: {unit.unit_id}, F0={unit.f0_mean:.1f}Hz")
        
        print("✓ Viterbi search test passed\n")
        return True, optimal
        
    except Exception as e:
        print(f"✗ Viterbi search test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False, []


def test_waveform_synthesis(targets, units):
    """测试波形合成（简化版）"""
    print("=" * 60)
    print("Test 4: Waveform Synthesis (Simplified)")
    print("=" * 60)
    
    if not targets or not units:
        print("✗ No targets/units available, skipping\n")
        return False
    
    try:
        # 只测试能否加载音频文件
        import soundfile as sf
        
        test_targets = targets[:5]
        test_units = units[:5]
        
        print(f"Testing audio loading for {len(test_units)} units...")
        
        loaded = 0
        for i, unit in enumerate(test_units):
            try:
                audio, sr = sf.read(unit.audio_path)
                loaded += 1
                if i == 0:
                    print(f"✓ Sample audio: {len(audio)} samples @ {sr}Hz")
            except Exception as e:
                print(f"  ! Failed to load {unit.audio_path}: {e}")
        
        print(f"✓ Successfully loaded {loaded}/{len(test_units)} audio files")
        
        if loaded > 0:
            print("✓ Waveform synthesis test passed (audio loading verified)\n")
            return True
        else:
            print("✗ No audio files could be loaded\n")
            return False
        
    except Exception as e:
        print(f"✗ Waveform synthesis test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False


def test_full_synthesis_pipeline():
    """测试完整合成流程（实际生成音频）"""
    print("=" * 60)
    print("Test 5: Full Synthesis Pipeline")
    print("=" * 60)
    
    try:
        import soundfile as sf
        from core.waveform_synthesizer import WaveformSynthesizer
        
        # 创建测试数据
        from core.data_structures import TargetUnit, CandidateUnit
        
        # 简单测试：3个单元
        targets = [
            TargetUnit(index=i, f0=440.0+i*10, duration=0.3, start_time=i*0.3, end_time=(i+1)*0.3)
            for i in range(3)
        ]
        
        # 查找可用的音频文件
        import sqlite3
        # 使用实际存在的音频文件
        test_files = [
            ('/data/home/sim6g/hajimi/agent3/cleaned_dataset/wavs/morph_00000.wav', 'morph_00000'),
            ('/data/home/sim6g/hajimi/agent3/cleaned_dataset/wavs/morph_00001.wav', 'morph_00001'),
            ('/data/home/sim6g/hajimi/agent3/cleaned_dataset/wavs/morph_00002.wav', 'morph_00002'),
        ]
        
        units = []
        for file_path, unit_id in test_files:
            # 获取实际音频duration
            try:
                info = sf.info(file_path)
                actual_dur = info.duration
            except:
                actual_dur = 0.3
            
            unit = CandidateUnit(
                unit_id=unit_id,
                audio_path=file_path,
                duration=actual_dur,
                f0_mean=440.0,
                energy_mean=0.8
            )
            units.append(unit)
        
        print(f"✓ Prepared {len(units)} units for synthesis")
        
        # 配置合成器
        config = {
            'sample_rate': 16000,
            'pitch_shift_method': 'psola',
            'time_stretch_method': 'wsola',
            'crossfade_duration': 0.01,
            'post_processing': {
                'enable': True,
                'normalize': True,
                'highpass': True,
                'remove_dc': True,
                'limit': True
            }
        }
        
        synthesizer = WaveformSynthesizer(config)
        
        print("Synthesizing waveform...")
        start_time = time.time()
        
        waveform = synthesizer.synthesize(units, targets)
        
        elapsed = time.time() - start_time
        
        print(f"✓ Synthesized {len(waveform)} samples in {elapsed:.2f}s")
        print(f"✓ Duration: {len(waveform) / 16000:.2f}s")
        print(f"✓ Peak amplitude: {np.max(np.abs(waveform)):.3f}")
        
        # 保存测试音频
        output_path = "/data/home/sim6g/hajimi/agent7/tests/test_synthesis_output.wav"
        sf.write(output_path, waveform, 16000)
        print(f"✓ Saved to: {output_path}")
        
        print("✓ Full synthesis pipeline test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ Full synthesis pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Agent7 MIDI Synthesis Test: Blinding_Lights.mid")
    print("=" * 60 + "\n")
    
    results = []
    
    # Test 1: MIDI Parsing
    passed, targets = test_midi_parsing()
    results.append(("MIDI Parsing", passed))
    
    # Test 2: Candidate Retrieval
    passed, candidates = test_candidate_retrieval(targets)
    results.append(("Candidate Retrieval", passed))
    
    # Test 3: Viterbi Search
    passed, units = test_viterbi_search(targets, candidates)
    results.append(("Viterbi Search", passed))
    
    # Test 4: Waveform Synthesis
    passed = test_waveform_synthesis(targets, units)
    results.append(("Waveform Synthesis", passed))
    
    # Test 5: Full Pipeline
    passed = test_full_synthesis_pipeline()
    results.append(("Full Synthesis Pipeline", passed))
    
    print("=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{status}: {name}")
    
    total = len(results)
    passed_count = sum(1 for _, p in results if p)
    
    print(f"\nTotal: {passed_count}/{total} tests passed")
    print("=" * 60)
    
    sys.exit(0 if passed_count == total else 1)
