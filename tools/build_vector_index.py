"""构建 FAISS 向量索引 - Phase 1"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import sqlite3
import numpy as np
import pickle
from tqdm import tqdm
import logging

try:
    import faiss
except ImportError:
    print("✗ FAISS not installed!")
    print("  Install with: pip install faiss-cpu")
    sys.exit(1)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorIndexBuilder:
    """FAISS 向量索引构建器"""
    
    def __init__(self, db_path: str, dimension: int = 128):
        """初始化构建器
        
        Args:
            db_path: 数据库路径
            dimension: 向量维度
        """
        self.db_path = db_path
        self.dimension = dimension
        self.index = None
        self.id_map = []
    
    def build_from_database(self, index_type: str = 'IVFFlat'):
        """从数据库构建索引
        
        Args:
            index_type: 索引类型 ('Flat', 'IVFFlat', 'IVFPQ')
        """
        logger.info("Loading embeddings from database...")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 检查特征数量
        count = cursor.execute("""
            SELECT COUNT(*) FROM audio_features 
            WHERE embedding IS NOT NULL
        """).fetchone()[0]
        
        if count == 0:
            logger.error("✗ No embeddings found in database!")
            logger.error("  Run: python tools/feature_extractor.py first")
            conn.close()
            sys.exit(1)
        
        logger.info(f"Found {count:,} embeddings")
        
        # 加载所有 embeddings
        rows = cursor.execute("""
            SELECT morpheme_id, embedding 
            FROM audio_features 
            WHERE embedding IS NOT NULL
            ORDER BY morpheme_id
        """).fetchall()
        
        embeddings = []
        ids = []
        
        for morpheme_id, embedding_blob in tqdm(rows, desc="Loading embeddings"):
            embedding = pickle.loads(embedding_blob)
            embeddings.append(embedding)
            ids.append(morpheme_id)
        
        conn.close()
        
        embeddings = np.array(embeddings, dtype=np.float32)
        self.id_map = ids
        
        logger.info(f"Embeddings shape: {embeddings.shape}")
        
        # 构建索引
        logger.info(f"Building {index_type} index...")
        self.build_index(embeddings, index_type)
        
        logger.info("✓ Index built successfully!")
    
    def build_index(self, embeddings: np.ndarray, index_type: str = 'IVFFlat'):
        """构建 FAISS 索引
        
        Args:
            embeddings: 特征向量 (N, D)
            index_type: 索引类型
        """
        n, d = embeddings.shape
        
        if index_type == 'Flat':
            # 暴力搜索（精确但慢）
            self.index = faiss.IndexFlatL2(d)
            self.index.add(embeddings)
            logger.info(f"  Built Flat index with {n} vectors")
            
        elif index_type == 'IVFFlat':
            # IVF 索引（快速近似搜索）
            nlist = min(int(np.sqrt(n)), 100)  # 聚类数
            quantizer = faiss.IndexFlatL2(d)
            self.index = faiss.IndexIVFFlat(quantizer, d, nlist)
            
            # 训练
            logger.info(f"  Training with {nlist} clusters...")
            self.index.train(embeddings)
            
            # 添加向量
            self.index.add(embeddings)
            logger.info(f"  Built IVFFlat index with {n} vectors, {nlist} clusters")
            
        elif index_type == 'IVFPQ':
            # IVF + PQ 索引（最快，轻微精度损失）
            nlist = min(int(np.sqrt(n)), 100)
            m = 8  # PQ 子空间数
            
            quantizer = faiss.IndexFlatL2(d)
            self.index = faiss.IndexIVFPQ(quantizer, d, nlist, m, 8)
            
            # 训练
            logger.info(f"  Training IVF+PQ with {nlist} clusters, {m} subspaces...")
            self.index.train(embeddings)
            
            # 添加向量
            self.index.add(embeddings)
            logger.info(f"  Built IVFPQ index with {n} vectors")
        
        else:
            raise ValueError(f"Unknown index type: {index_type}")
    
    def search(self, query: np.ndarray, k: int = 50):
        """搜索最近邻
        
        Args:
            query: 查询向量 (D,) or (1, D)
            k: 返回数量
            
        Returns:
            (ids, distances)
        """
        if self.index is None:
            raise RuntimeError("Index not built yet")
        
        if query.ndim == 1:
            query = query.reshape(1, -1)
        
        query = query.astype(np.float32)
        
        distances, indices = self.index.search(query, k)
        
        # 转换索引为 morpheme_id
        result_ids = [self.id_map[i] for i in indices[0] if i >= 0]
        
        return result_ids, distances[0]
    
    def save(self, output_path: str):
        """保存索引
        
        Args:
            output_path: 输出路径（不含扩展名）
        """
        if self.index is None:
            raise RuntimeError("Index not built yet")
        
        # 保存 FAISS 索引
        index_file = output_path + '.index'
        faiss.write_index(self.index, index_file)
        logger.info(f"✓ Saved index to {index_file}")
        
        # 保存 ID 映射
        id_map_file = output_path + '.ids'
        with open(id_map_file, 'wb') as f:
            pickle.dump(self.id_map, f)
        logger.info(f"✓ Saved ID map to {id_map_file}")
    
    def load(self, index_path: str):
        """加载索引
        
        Args:
            index_path: 索引路径（不含扩展名）
        """
        # 加载 FAISS 索引
        index_file = index_path + '.index'
        self.index = faiss.read_index(index_file)
        logger.info(f"✓ Loaded index from {index_file}")
        
        # 加载 ID 映射
        id_map_file = index_path + '.ids'
        with open(id_map_file, 'rb') as f:
            self.id_map = pickle.load(f)
        logger.info(f"✓ Loaded ID map from {id_map_file}")
    
    def test_search(self, n_queries: int = 5, k: int = 10):
        """测试搜索功能
        
        Args:
            n_queries: 测试查询数
            k: 每次返回数量
        """
        if self.index is None:
            raise RuntimeError("Index not built yet")
        
        logger.info(f"\nTesting search with {n_queries} random queries...")
        
        for i in range(n_queries):
            # 随机查询
            query = np.random.randn(self.dimension).astype(np.float32)
            
            import time
            start = time.time()
            ids, distances = self.search(query, k=k)
            elapsed = (time.time() - start) * 1000
            
            logger.info(f"\nQuery {i+1}:")
            logger.info(f"  Time: {elapsed:.2f}ms")
            logger.info(f"  Top 5 results:")
            for j, (mid, dist) in enumerate(zip(ids[:5], distances[:5])):
                logger.info(f"    {j+1}. {mid} (distance: {dist:.4f})")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Build FAISS vector index for Agent7')
    parser.add_argument('--db', required=True, help='Database path')
    parser.add_argument('--output', required=True, help='Output index path (without extension)')
    parser.add_argument('--type', default='IVFFlat', 
                       choices=['Flat', 'IVFFlat', 'IVFPQ'],
                       help='Index type')
    parser.add_argument('--test', action='store_true', help='Run test searches')
    
    args = parser.parse_args()
    
    if not Path(args.db).exists():
        print(f"✗ Database not found: {args.db}")
        sys.exit(1)
    
    print(f"Database: {args.db}")
    print(f"Index type: {args.type}")
    print(f"Output: {args.output}.{{index,ids}}")
    print()
    
    # 构建索引
    builder = VectorIndexBuilder(args.db, dimension=128)
    builder.build_from_database(index_type=args.type)
    
    # 保存
    builder.save(args.output)
    
    # 测试
    if args.test:
        builder.test_search(n_queries=5, k=10)
    
    print("\n✓ Done!")


if __name__ == '__main__':
    main()
