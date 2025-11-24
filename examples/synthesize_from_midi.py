"""Example: Synthesize from MIDI using Agent7."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
from core.synthesis_engine import SynthesisEngine


def main():
    parser = argparse.ArgumentParser(description='Agent7: MIDI to Audio Synthesis')
    parser.add_argument('midi_file', help='Input MIDI file path')
    parser.add_argument('output_file', help='Output audio file path')
    parser.add_argument('--config', help='Config file path (YAML)')
    parser.add_argument('--track', help='Track name to synthesize')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Agent7: Unit Selection Synthesis Engine")
    print("=" * 60)
    print(f"MIDI: {args.midi_file}")
    print(f"Output: {args.output_file}")
    if args.track:
        print(f"Track: {args.track}")
    print("=" * 60 + "\n")
    
    # 初始化引擎
    engine = SynthesisEngine(config_path=args.config)
    
    # 合成
    try:
        result = engine.synthesize_from_midi(
            midi_path=args.midi_file,
            output_path=args.output_file,
            track_name=args.track
        )
        
        # 打印结果
        print("\n" + "=" * 60)
        print("Synthesis Complete!")
        print("=" * 60)
        print(f"Duration: {result.statistics['duration']:.2f}s")
        print(f"Units used: {result.statistics['num_units']}")
        print(f"Targets: {result.statistics['num_targets']}")
        print(f"Processing time: {result.statistics['total_time']:.2f}s")
        print(f"Real-time factor: {result.statistics['rtf']:.3f}x")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Synthesis failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
