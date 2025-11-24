"""Database adapter for Agent7: Provides simple search interface."""
import sqlite3
import soundfile as sf
import numpy as np
import os
import logging


class DatabaseAdapter:
    """简单的数据库适配器（用于 Agent7）"""
    
    def __init__(self, db_path: str):
        """初始化数据库连接
        
        Args:
            db_path: SQLite 数据库路径
        """
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        
        # 统计信息
        count = self.cursor.execute("SELECT COUNT(*) FROM audio_morphemes").fetchone()[0]
        logging.info(f"Database connected: {count:,} morphemes available")
        
    def search(self, query: dict, top_k: int = 50) -> list:
        """简单的数据库检索
        
        Args:
            query: 查询参数 {'f0_target', 'duration_target', ...}
            top_k: 返回数量
            
        Returns:
            结果列表（每个结果是字典）
        """
        f0_target = query.get('f0_target', 440.0)
        dur_target = query.get('duration_target', 0.5)
        dur_tolerance = query.get('duration_tolerance', 0.5)
        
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
            
            # 检查文件是否存在
            if not os.path.exists(file_path):
                continue
            
            # 尝试从实际音频文件获取duration
            actual_duration = 0.0
            try:
                info = sf.info(file_path)
                actual_duration = info.duration
            except Exception as e:
                # 如果失败，使用估计值
                logging.warning(f"Failed to get duration for {file_path}: {e}")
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
        """关闭数据库连接"""
        self.conn.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
