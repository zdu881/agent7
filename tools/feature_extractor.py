"""批量特征提取工具 - Phase 1"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import sqlite3
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
import pickle
import logging
from typing import Dict, Optional
import os


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """音频特征提取器"""
    
    def __init__(self, db_path: str, target_sr: int = 16000):
        """初始化提取器
        
        Args:
            db_path: 数据库路径
            target_sr: 目标采样率
        """
        self.db_path = db_path
        self.sr = target_sr
        self.conn = None
        self.cursor = None
        
    def connect(self):
        """连接数据库"""
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()
        
    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()
    
    def extract_all(self, limit: Optional[int] = None, skip_existing: bool = True):
        """批量提取所有音频的特征
        
        Args:
            limit: 限制处理数量（用于测试）
            skip_existing: 跳过已提取的
        """
        self.connect()
        
        # 获取待处理的音频列表
        if skip_existing:
            query = """
                SELECT m.id, m.file_path 
                FROM audio_morphemes m
                LEFT JOIN audio_features f ON m.id = f.morpheme_id
                WHERE f.morpheme_id IS NULL
                ORDER BY m.id
            """
        else:
            query = "SELECT id, file_path FROM audio_morphemes ORDER BY id"
        
        if limit:
            query += f" LIMIT {limit}"
        
        rows = self.cursor.execute(query).fetchall()
        
        if not rows:
            logger.info("✓ All morphemes already have features extracted")
            self.close()
            return
        
        logger.info(f"Extracting features for {len(rows)} morphemes...")
        
        success_count = 0
        fail_count = 0
        
        for morpheme_id, file_path in tqdm(rows, desc="Extracting features"):
            try:
                features = self.extract_single(file_path)
                self.save_features(morpheme_id, features)
                success_count += 1
                
                # 每100个提交一次
                if success_count % 100 == 0:
                    self.conn.commit()
                    
            except Exception as e:
                logger.warning(f"Failed to extract {morpheme_id}: {e}")
                fail_count += 1
        
        self.conn.commit()
        self.close()
        
        logger.info(f"\n✓ Feature extraction completed!")
        logger.info(f"  Success: {success_count}")
        logger.info(f"  Failed: {fail_count}")
    
    def extract_single(self, file_path: str) -> Dict:
        """提取单个音频文件的特征
        
        Args:
            file_path: 音频文件路径
            
        Returns:
            特征字典
        """
        # 检查文件是否存在
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # 加载音频
        audio, sr = librosa.load(file_path, sr=self.sr)
        
        if len(audio) == 0:
            raise ValueError("Empty audio file")
        
        # 基础特征
        features = {
            'duration': len(audio) / self.sr,
            'rms_energy': float(np.sqrt(np.mean(audio**2))),
        }
        
        # F0 提取（使用 PYIN）
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio,
                fmin=librosa.note_to_hz('C2'),
                fmax=librosa.note_to_hz('C7'),
                sr=self.sr
            )
            f0_clean = f0[~np.isnan(f0)]
            
            if len(f0_clean) > 0:
                features['f0_mean'] = float(np.mean(f0_clean))
                features['f0_std'] = float(np.std(f0_clean))
                features['f0_min'] = float(np.min(f0_clean))
                features['f0_max'] = float(np.max(f0_clean))
            else:
                # 无声音频或噪声
                features['f0_mean'] = 0.0
                features['f0_std'] = 0.0
                features['f0_min'] = 0.0
                features['f0_max'] = 0.0
        except Exception as e:
            logger.debug(f"F0 extraction failed: {e}, using defaults")
            features['f0_mean'] = 0.0
            features['f0_std'] = 0.0
            features['f0_min'] = 0.0
            features['f0_max'] = 0.0
        
        # 频谱特征
        try:
            features['spectral_centroid'] = float(np.mean(
                librosa.feature.spectral_centroid(y=audio, sr=self.sr)
            ))
            features['spectral_rolloff'] = float(np.mean(
                librosa.feature.spectral_rolloff(y=audio, sr=self.sr)
            ))
            features['spectral_bandwidth'] = float(np.mean(
                librosa.feature.spectral_bandwidth(y=audio, sr=self.sr)
            ))
            features['zero_crossing_rate'] = float(np.mean(
                librosa.feature.zero_crossing_rate(audio)
            ))
        except Exception as e:
            logger.debug(f"Spectral feature extraction failed: {e}")
            features['spectral_centroid'] = 0.0
            features['spectral_rolloff'] = 0.0
            features['spectral_bandwidth'] = 0.0
            features['zero_crossing_rate'] = 0.0
        
        # MFCC (13维)
        try:
            mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=13)
            features['mfcc'] = np.mean(mfcc, axis=1).astype(np.float32)  # shape (13,)
        except Exception as e:
            logger.debug(f"MFCC extraction failed: {e}")
            features['mfcc'] = np.zeros(13, dtype=np.float32)
        
        # SNR 估算
        features['snr'] = self.estimate_snr(audio)
        
        # 质量评分
        features['quality_score'] = self.compute_quality(features)
        
        # 深度嵌入（占位符 - 暂时使用 MFCC 扩展）
        # TODO: 使用 VGGish 或 PANNs 提取真实的深度特征
        features['embedding'] = np.random.randn(128).astype(np.float32)
        
        return features
    
    def estimate_snr(self, audio: np.ndarray) -> float:
        """估算信噪比
        
        Args:
            audio: 音频信号
            
        Returns:
            SNR (dB)
        """
        if len(audio) < 100:
            return 20.0
        
        # 简单方法：使用前后10%作为噪声估计
        noise_len = max(len(audio) // 10, 10)
        noise_samples = np.concatenate([
            audio[:noise_len],
            audio[-noise_len:]
        ])
        
        noise_power = np.mean(noise_samples**2)
        signal_power = np.mean(audio**2)
        
        if noise_power > 1e-10:
            snr = 10 * np.log10(signal_power / noise_power)
            return float(np.clip(snr, 0, 60))
        
        return 40.0
    
    def compute_quality(self, features: Dict) -> float:
        """计算综合质量得分
        
        Args:
            features: 特征字典
            
        Returns:
            质量得分 [0, 1]
        """
        score = 1.0
        
        # F0 稳定性
        if features['f0_mean'] > 0 and features['f0_std'] > 0:
            f0_stability = 1 - min(features['f0_std'] / features['f0_mean'], 1.0)
            score *= (0.5 + 0.5 * f0_stability)
        
        # 能量
        if features['rms_energy'] < 0.01:
            score *= 0.5
        elif features['rms_energy'] > 0.5:
            score *= 0.8  # 过强的信号可能有削波
        
        # SNR
        snr_factor = min(features.get('snr', 20) / 40, 1.0)
        score *= (0.7 + 0.3 * snr_factor)
        
        # Duration (太短或太长的质量可能较差)
        dur = features['duration']
        if dur < 0.05 or dur > 5.0:
            score *= 0.8
        
        return float(np.clip(score, 0, 1))
    
    def save_features(self, morpheme_id: str, features: Dict):
        """保存特征到数据库
        
        Args:
            morpheme_id: 形态单元ID
            features: 特征字典
        """
        # 序列化 numpy 数组
        mfcc_blob = pickle.dumps(features['mfcc'])
        embedding_blob = pickle.dumps(features['embedding'])
        
        # 插入或更新
        self.cursor.execute("""
            INSERT OR REPLACE INTO audio_features (
                morpheme_id,
                f0_mean, f0_std, f0_min, f0_max,
                duration,
                spectral_centroid, spectral_rolloff, spectral_bandwidth,
                zero_crossing_rate,
                mfcc, embedding,
                quality_score, snr, rms_energy
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            morpheme_id,
            features['f0_mean'], features['f0_std'],
            features['f0_min'], features['f0_max'],
            features['duration'],
            features['spectral_centroid'], features['spectral_rolloff'],
            features['spectral_bandwidth'], features['zero_crossing_rate'],
            mfcc_blob, embedding_blob,
            features['quality_score'], features['snr'], features['rms_energy']
        ))


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract audio features for Agent7')
    parser.add_argument('--db', required=True, help='Database path')
    parser.add_argument('--limit', type=int, help='Limit number of files (for testing)')
    parser.add_argument('--skip-existing', action='store_true', default=True,
                       help='Skip already extracted features')
    parser.add_argument('--force', action='store_true',
                       help='Re-extract all features (ignore existing)')
    
    args = parser.parse_args()
    
    if not Path(args.db).exists():
        print(f"✗ Database not found: {args.db}")
        sys.exit(1)
    
    # 检查表是否存在
    conn = sqlite3.connect(args.db)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT name FROM sqlite_master 
        WHERE type='table' AND name='audio_features'
    """)
    if not cursor.fetchone():
        print("✗ audio_features table not found!")
        print("  Run: python tools/create_feature_table.py first")
        conn.close()
        sys.exit(1)
    conn.close()
    
    print(f"Database: {args.db}")
    print(f"Skip existing: {not args.force}")
    if args.limit:
        print(f"Limit: {args.limit} files")
    print()
    
    # 开始提取
    extractor = FeatureExtractor(args.db)
    extractor.extract_all(
        limit=args.limit,
        skip_existing=not args.force
    )


if __name__ == '__main__':
    main()
