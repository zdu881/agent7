"""序列感知的单元选择器扩展"""
import sqlite3
from typing import List, Optional
import logging
from core.data_structures import TargetUnit, CandidateUnit

logger = logging.getLogger(__name__)


class SequenceAwareSelector:
    """序列感知选择器：优先返回连续序列的候选单元"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.cursor = self.conn.cursor()
    
    def extend_with_sequences(
        self,
        candidates: List[CandidateUnit],
        target_length: int = 3,
        top_k: int = 50
    ) -> List[CandidateUnit]:
        """扩展候选列表，添加连续序列单元
        
        Args:
            candidates: 原始候选列表
            target_length: 目标序列长度
            top_k: 最大返回数量
            
        Returns:
            扩展后的候选列表（包含序列单元）
        """
        extended = list(candidates)
        
        for candidate in candidates[:10]:  # 只处理前10个最佳候选
            # 获取该候选的后续单元
            following_units = self._get_following_units(
                candidate, 
                max_length=target_length
            )
            
            if len(following_units) >= 2:  # 至少有2个连续单元
                logger.info(
                    f"Found {len(following_units)} consecutive units "
                    f"after {candidate.unit_id} from {candidate.source_file}"
                )
                extended.extend(following_units)
        
        # 去重并限制数量
        seen = set()
        unique = []
        for c in extended:
            if c.unit_id not in seen:
                seen.add(c.unit_id)
                unique.append(c)
                if len(unique) >= top_k:
                    break
        
        return unique
    
    def _get_following_units(
        self,
        unit: CandidateUnit,
        max_length: int = 5
    ) -> List[CandidateUnit]:
        """获取某个单元之后的连续单元序列
        
        Args:
            unit: 起始单元
            max_length: 最大序列长度
            
        Returns:
            连续单元列表
        """
        if not unit.next_morph_id:
            return []
        
        following = []
        current_id = unit.next_morph_id
        
        for _ in range(max_length):
            if not current_id:
                break
            
            # 查询下一个单元
            query = """
                SELECT 
                    m.id, m.file_path, m.category,
                    m.source_file, m.sequence_index, m.prev_morph_id, m.next_morph_id,
                    f.f0_mean, f.f0_std, f.f0_min, f.f0_max,
                    f.duration, f.rms_energy, f.quality_score,
                    f.mfcc, f.embedding
                FROM audio_morphemes m
                INNER JOIN audio_features f ON m.id = f.morpheme_id
                WHERE m.id = ?
            """
            
            row = self.cursor.execute(query, (current_id,)).fetchone()
            if not row:
                break
            
            # 转换为 CandidateUnit
            next_unit = self._row_to_candidate(row)
            following.append(next_unit)
            
            # 继续下一个
            current_id = row['next_morph_id']
        
        return following
    
    def find_longest_sequence(
        self,
        source_file: str,
        min_quality: float = 0.5
    ) -> List[CandidateUnit]:
        """查找某个源文件中质量最好的连续序列
        
        Args:
            source_file: 源文件名
            min_quality: 最小质量阈值
            
        Returns:
            连续序列单元列表
        """
        query = """
            SELECT 
                m.id, m.file_path, m.category,
                m.source_file, m.sequence_index, m.prev_morph_id, m.next_morph_id,
                f.f0_mean, f.f0_std, f.f0_min, f.f0_max,
                f.duration, f.rms_energy, f.quality_score,
                f.mfcc, f.embedding
            FROM audio_morphemes m
            INNER JOIN audio_features f ON m.id = f.morpheme_id
            WHERE m.source_file = ? AND f.quality_score >= ?
            ORDER BY m.sequence_index
        """
        
        rows = self.cursor.execute(query, (source_file, min_quality)).fetchall()
        
        if not rows:
            return []
        
        # 转换为 CandidateUnit
        units = [self._row_to_candidate(row) for row in rows]
        
        logger.info(
            f"Found {len(units)} high-quality units from {source_file}"
        )
        
        return units
    
    def _row_to_candidate(self, row: sqlite3.Row) -> CandidateUnit:
        """将数据库行转换为 CandidateUnit"""
        import numpy as np
        import pickle
        
        # 解码 embedding
        embedding = None
        if row['embedding']:
            try:
                embedding = pickle.loads(row['embedding'])
                if isinstance(embedding, np.ndarray):
                    embedding = embedding.astype(np.float32)
            except:
                pass
        
        return CandidateUnit(
            unit_id=row['id'],
            audio_path=row['file_path'],
            start_sample=0,
            end_sample=0,
            phoneme=row['category'],
            f0_mean=row['f0_mean'],
            f0_std=row['f0_std'],
            duration=row['duration'],
            energy_mean=row['rms_energy'],
            speaker_id=None,
            quality_score=row['quality_score'],
            features=embedding,
            # 序列信息
            source_file=row['source_file'],
            sequence_index=row['sequence_index'],
            prev_morph_id=row['prev_morph_id'],
            next_morph_id=row['next_morph_id']
        )
    
    def __del__(self):
        """关闭数据库连接"""
        if hasattr(self, 'conn'):
            self.conn.close()
