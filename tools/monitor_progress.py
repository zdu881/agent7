"""监控特征提取进度"""
import sqlite3
import sys
import time
from pathlib import Path


def show_progress(db_path: str):
    """显示特征提取进度"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 总数
    total = cursor.execute("SELECT COUNT(*) FROM audio_morphemes").fetchone()[0]
    
    # 已提取
    extracted = cursor.execute("""
        SELECT COUNT(*) FROM audio_features WHERE f0_mean IS NOT NULL
    """).fetchone()[0]
    
    # 最近提取的
    recent = cursor.execute("""
        SELECT morpheme_id, extracted_at, f0_mean, quality_score
        FROM audio_features 
        ORDER BY extracted_at DESC 
        LIMIT 5
    """).fetchall()
    
    conn.close()
    
    # 显示进度
    percentage = (extracted / total * 100) if total > 0 else 0
    remaining = total - extracted
    
    print(f"{'='*60}")
    print(f"Feature Extraction Progress")
    print(f"{'='*60}")
    print(f"Total morphemes:     {total:,}")
    print(f"Extracted:           {extracted:,} ({percentage:.1f}%)")
    print(f"Remaining:           {remaining:,}")
    print(f"\nProgress bar:")
    bar_length = 40
    filled = int(bar_length * extracted / total)
    bar = '█' * filled + '░' * (bar_length - filled)
    print(f"[{bar}] {percentage:.1f}%")
    
    if recent:
        print(f"\nRecent extractions:")
        for mid, ts, f0, quality in recent:
            print(f"  {mid}: F0={f0:.1f}Hz, Quality={quality:.2f}, {ts}")
    
    if remaining > 0 and extracted > 0:
        # 估算剩余时间（基于当前速度）
        print(f"\nEstimated remaining time: calculating...")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python monitor_progress.py <db_path>")
        sys.exit(1)
    
    db_path = sys.argv[1]
    if not Path(db_path).exists():
        print(f"✗ Database not found: {db_path}")
        sys.exit(1)
    
    try:
        while True:
            show_progress(db_path)
            print(f"\nRefreshing in 10 seconds... (Ctrl+C to stop)")
            time.sleep(10)
            print("\033[H\033[J")  # Clear screen
    except KeyboardInterrupt:
        print("\n\n✓ Monitoring stopped")
