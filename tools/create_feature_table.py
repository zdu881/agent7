"""Create audio_features table in Agent4 database."""
import sqlite3
import sys
from pathlib import Path


def create_feature_table(db_path: str, drop_existing: bool = False):
    """创建 audio_features 表
    
    Args:
        db_path: 数据库路径
        drop_existing: 是否删除已存在的表
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 检查表是否存在
    cursor.execute("""
        SELECT name FROM sqlite_master 
        WHERE type='table' AND name='audio_features'
    """)
    exists = cursor.fetchone() is not None
    
    if exists:
        if drop_existing:
            print("⚠️  Dropping existing audio_features table...")
            cursor.execute("DROP TABLE audio_features")
            cursor.execute("DROP INDEX IF EXISTS idx_f0_mean")
            cursor.execute("DROP INDEX IF EXISTS idx_duration")
            cursor.execute("DROP INDEX IF EXISTS idx_quality")
        else:
            print("✓ audio_features table already exists")
            conn.close()
            return
    
    # 创建表
    print("Creating audio_features table...")
    cursor.execute("""
        CREATE TABLE audio_features (
            morpheme_id TEXT PRIMARY KEY,
            
            -- 基础声学特征
            f0_mean REAL NOT NULL,
            f0_std REAL NOT NULL,
            f0_min REAL,
            f0_max REAL,
            duration REAL NOT NULL,
            
            -- 频谱特征
            spectral_centroid REAL,
            spectral_rolloff REAL,
            spectral_bandwidth REAL,
            zero_crossing_rate REAL,
            
            -- MFCC 特征（13维，存储为 BLOB）
            mfcc BLOB,
            
            -- 深度嵌入特征（128维，存储为 BLOB）
            embedding BLOB,
            
            -- 质量与元数据
            quality_score REAL DEFAULT 0.8,
            snr REAL,
            rms_energy REAL,
            
            -- 时间戳
            extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            
            FOREIGN KEY (morpheme_id) REFERENCES audio_morphemes(id)
        )
    """)
    
    # 创建索引
    print("Creating indexes...")
    cursor.execute("CREATE INDEX idx_f0_mean ON audio_features(f0_mean)")
    cursor.execute("CREATE INDEX idx_duration ON audio_features(duration)")
    cursor.execute("CREATE INDEX idx_quality ON audio_features(quality_score)")
    
    conn.commit()
    conn.close()
    
    print("✓ audio_features table created successfully")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python create_feature_table.py <db_path> [--drop]")
        print("Example: python create_feature_table.py ../agent4/database/audio_library.db")
        sys.exit(1)
    
    db_path = sys.argv[1]
    drop_existing = '--drop' in sys.argv
    
    if not Path(db_path).exists():
        print(f"✗ Database not found: {db_path}")
        sys.exit(1)
    
    print(f"Database: {db_path}")
    create_feature_table(db_path, drop_existing)
    print("\n✓ Done!")
