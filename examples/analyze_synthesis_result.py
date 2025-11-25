#!/usr/bin/env python3
"""分析合成结果，统计回退使用情况"""

import sys
sys.path.insert(0, '/data/home/sim6g/hajimi/agent7')

from core.synthesis_engine import SynthesisEngine
from core.data_structures import TargetUnit
import mido

def parse_midi_simple(midi_path, track_index=0):
    """解析 MIDI 文件"""
    mid = mido.MidiFile(midi_path)
    notes = []
    time = 0.0
    
    for msg in mid.tracks[track_index]:
        time += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            f0_hz = 440.0 * (2.0 ** ((msg.note - 69) / 12.0))
            notes.append({
                'time': time,
                'note': msg.note,
                'f0': f0_hz,
                'velocity': msg.velocity
            })
    
    return notes

def notes_to_targets(notes, min_duration=0.1):
    """将音符转换为目标单元"""
    targets = []
    for i, note in enumerate(notes):
        if i < len(notes) - 1:
            duration = max(notes[i+1]['time'] - note['time'], min_duration)
        else:
            duration = min_duration
        
        target = TargetUnit(
            index=i,
            f0=note['f0'],
            duration=min(duration, 0.5),
            start_time=note['time'],
            end_time=note['time'] + duration,
            energy=note['velocity'] / 127.0
        )
        targets.append(target)
    
    return targets

def analyze_candidates(engine, targets):
    """分析候选单元选择，统计回退使用"""
    from collections import Counter
    
    print("\n分析候选单元选择...")
    
    # 获取 selector 和 QA
    selector = engine.unit_selector
    qa = engine.quality_assurance
    
    level_counts = Counter()
    pitch_shift_count = 0
    
    for i, target in enumerate(targets[:100]):  # 先分析前100个
        if i % 20 == 0:
            print(f"  Processing target {i}/{len(targets)}...")
        
        # 获取候选
        candidates = selector.select_candidates(target, top_k=30)
        
        # 检查是否需要回退
        if len(candidates) < 5:
            level_counts['Level 1 (relaxed)'] += 1
            candidates = qa._fallback_level1(target, selector)
        
        if len(candidates) < 5:
            level_counts['Level 2 (generic)'] += 1
            candidates = qa._fallback_level2(target, selector)
        
        if len(candidates) == 0:
            level_counts['Level 3 (silence)'] += 1
        else:
            level_counts['Level 0 (normal)'] += 1
        
        # 检查是否有 pitch shift
        for c in candidates:
            if hasattr(c, 'pitch_shift_ratio') and c.pitch_shift_ratio != 1.0:
                pitch_shift_count += 1
                break
    
    print("\n回退统计（前100个目标）:")
    for level, count in sorted(level_counts.items()):
        print(f"  {level}: {count} ({count*100/100:.1f}%)")
    
    print(f"\n使用变调的目标: {pitch_shift_count} ({pitch_shift_count*100/100:.1f}%)")

def main():
    midi_path = '/data/home/sim6g/hajimi/HotelCalifornia.mid'
    
    print("=" * 60)
    print("Hotel California 合成结果分析")
    print("=" * 60)
    
    # 解析 MIDI
    notes = parse_midi_simple(midi_path, track_index=1)
    targets = notes_to_targets(notes)
    
    print(f"\n目标统计:")
    print(f"  总数: {len(targets)}")
    print(f"  F0范围: {min(t.f0 for t in targets):.1f} - {max(t.f0 for t in targets):.1f} Hz")
    
    # F0分布
    low_f0 = sum(1 for t in targets if t.f0 < 200)
    mid_f0 = sum(1 for t in targets if 200 <= t.f0 < 400)
    high_f0 = sum(1 for t in targets if t.f0 >= 400)
    
    print(f"\n  F0分布:")
    print(f"    < 200Hz: {low_f0} ({low_f0*100/len(targets):.1f}%)")
    print(f"    200-400Hz: {mid_f0} ({mid_f0*100/len(targets):.1f}%)")
    print(f"    >= 400Hz: {high_f0} ({high_f0*100/len(targets):.1f}%)")
    
    # 初始化引擎
    print("\n初始化合成引擎...")
    engine = SynthesisEngine(config_path='config/default.yaml')
    
    # 分析候选选择
    analyze_candidates(engine, targets)

if __name__ == '__main__':
    main()
