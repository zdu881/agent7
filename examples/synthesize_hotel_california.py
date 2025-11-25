"""直接合成 Hotel California"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import mido
import numpy as np
from core.data_structures import TargetUnit
from core.synthesis_engine import SynthesisEngine

def midi_note_to_hz(note):
    """MIDI 音符号转频率"""
    return 440.0 * (2.0 ** ((note - 69) / 12.0))

def parse_midi_simple(midi_path, track_index=1):
    """简单解析 MIDI 文件"""
    midi = mido.MidiFile(midi_path)
    
    # 选择轨道
    track = midi.tracks[track_index]
    
    # 提取音符
    notes = []
    current_time = 0
    tempo = 500000  # 默认 120 BPM
    
    for msg in track:
        current_time += msg.time
        
        if msg.type == 'set_tempo':
            tempo = msg.tempo
        elif msg.type == 'note_on' and msg.velocity > 0:
            # 计算实际时间（秒）
            time_sec = mido.tick2second(current_time, midi.ticks_per_beat, tempo)
            f0_hz = midi_note_to_hz(msg.note)
            
            notes.append({
                'time': time_sec,
                'note': msg.note,
                'f0': f0_hz,
                'velocity': msg.velocity
            })
    
    print(f"Extracted {len(notes)} notes from track {track_index}")
    return notes

def notes_to_targets(notes, min_duration=0.1):
    """将音符转换为目标单元"""
    targets = []
    
    for i, note in enumerate(notes):
        # 计算时长（到下一个音符的时间，或默认时长）
        if i < len(notes) - 1:
            duration = max(notes[i+1]['time'] - note['time'], min_duration)
        else:
            duration = min_duration
        
        target = TargetUnit(
            index=i,
            f0=note['f0'],
            duration=min(duration, 0.5),  # 限制最大时长
            start_time=note['time'],
            end_time=note['time'] + duration,
            energy=note['velocity'] / 127.0
        )
        targets.append(target)
    
    return targets

def main():
    midi_path = '/data/home/sim6g/hajimi/HotelCalifornia.mid'
    output_path = '/data/home/sim6g/hajimi/agent7/test_output/hotel_california_phase2.5.wav'
    
    print("=" * 60)
    print("Hotel California Synthesis (Phase 2.5)")
    print("=" * 60)
    
    # 解析 MIDI
    print("\nStep 1: Parsing MIDI...")
    notes = parse_midi_simple(midi_path, track_index=1)  # Track 1 has 4954 notes
    
    if not notes:
        print("ERROR: No notes found!")
        return
    
    # 只取前 100 个音符测试
    notes = notes[:100]
    print(f"Using first {len(notes)} notes for synthesis")
    
    # 转换为目标
    print("\nStep 2: Converting to targets...")
    targets = notes_to_targets(notes)
    print(f"Generated {len(targets)} target units")
    print(f"  F0 range: {min(t.f0 for t in targets):.1f} - {max(t.f0 for t in targets):.1f} Hz")
    print(f"  Total duration: {targets[-1].end_time:.2f}s")
    
    # 初始化引擎
    print("\nStep 3: Initializing synthesis engine...")
    engine = SynthesisEngine(config_path='config/default.yaml')
    
    # 合成
    print("\nStep 4: Synthesizing...")
    result = engine.synthesize_from_targets(targets, output_path)
    
    print(f"\n✓ Synthesis complete!")
    print(f"  Output: {output_path}")
    print(f"  Duration: {result.statistics['duration']:.2f}s")
    print(f"  RTF: {result.statistics.get('rtf', 0):.3f}x")

if __name__ == '__main__':
    main()
