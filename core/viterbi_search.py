"""Viterbi search: Find optimal unit sequence using dynamic programming."""
import numpy as np
from typing import List, Optional, Tuple
from core.data_structures import TargetUnit, CandidateUnit
from core.cost_function import CostFunction


class ViterbiSearch:
    """Viterbi 算法搜索最优单元序列"""
    
    def __init__(self, cost_function: CostFunction, config: dict = None):
        """初始化
        
        Args:
            cost_function: 代价函数
            config: 配置字典
        """
        self.cost_fn = cost_function
        self.config = config or {}
        self.beam_width = self.config.get('beam_width', None)
        self.pruning_threshold = self.config.get('pruning_threshold', 100.0)
        
    def search(
        self,
        targets: List[TargetUnit],
        candidates: List[List[CandidateUnit]]
    ) -> List[CandidateUnit]:
        """Viterbi 搜索最优路径
        
        Args:
            targets: 目标单元序列
            candidates: 每个目标的候选列表（二维列表）
            
        Returns:
            最优候选单元序列
        """
        if not targets or not candidates:
            return []
        
        N = len(targets)
        
        # 如果使用 beam search
        if self.beam_width:
            return self._beam_search(targets, candidates)
        else:
            return self._full_viterbi(targets, candidates)
    
    def _full_viterbi(
        self,
        targets: List[TargetUnit],
        candidates: List[List[CandidateUnit]]
    ) -> List[CandidateUnit]:
        """完整 Viterbi 搜索（无剪枝）"""
        N = len(targets)
        K_list = [len(cands) for cands in candidates]
        
        # 初始化 delta 和 psi
        # delta[t][k] = 到时刻 t 选择候选 k 的最小累积代价
        # psi[t][k] = 到时刻 t 选择候选 k 的最优前驱索引
        delta = [{} for _ in range(N)]
        psi = [{} for _ in range(N)]
        
        # 1. 初始化（t=0）
        for k in range(K_list[0]):
            delta[0][k] = self.cost_fn.target_cost(targets[0], candidates[0][k])
            psi[0][k] = -1  # 没有前驱
        
        # 2. 前向传播（t=1 to N-1）
        for t in range(1, N):
            for k in range(K_list[t]):
                target_cost = self.cost_fn.target_cost(targets[t], candidates[t][k])
                
                # 找到最优前驱
                min_cost = float('inf')
                best_prev = -1
                
                for j in range(K_list[t-1]):
                    concat_cost = self.cost_fn.concatenation_cost(
                        candidates[t-1][j],
                        candidates[t][k]
                    )
                    
                    total_cost = delta[t-1][j] + concat_cost + target_cost
                    
                    if total_cost < min_cost:
                        min_cost = total_cost
                        best_prev = j
                
                delta[t][k] = min_cost
                psi[t][k] = best_prev
        
        # 3. 回溯找到最优路径
        path = self._backtrack(delta, psi, N, K_list)
        
        # 4. 返回对应的候选单元
        optimal_units = []
        for t, k in enumerate(path):
            if k < len(candidates[t]):
                optimal_units.append(candidates[t][k])
        
        return optimal_units
    
    def _beam_search(
        self,
        targets: List[TargetUnit],
        candidates: List[List[CandidateUnit]]
    ) -> List[CandidateUnit]:
        """Beam search（剪枝优化）"""
        N = len(targets)
        beam_width = self.beam_width
        
        # 当前 beam：{候选索引: (累积代价, 路径)}
        current_beam = {}
        
        # 初始化
        for k in range(min(len(candidates[0]), beam_width)):
            cost = self.cost_fn.target_cost(targets[0], candidates[0][k])
            current_beam[k] = (cost, [k])
        
        # 逐步扩展
        for t in range(1, N):
            next_beam = {}
            
            # 对当前 beam 中的每个状态扩展
            for prev_k, (prev_cost, prev_path) in current_beam.items():
                # 尝试所有后续候选
                for k in range(len(candidates[t])):
                    target_cost = self.cost_fn.target_cost(targets[t], candidates[t][k])
                    concat_cost = self.cost_fn.concatenation_cost(
                        candidates[t-1][prev_k],
                        candidates[t][k]
                    )
                    
                    total_cost = prev_cost + concat_cost + target_cost
                    new_path = prev_path + [k]
                    
                    # 如果这个候选更好，或者 beam 还没满
                    if k not in next_beam or total_cost < next_beam[k][0]:
                        next_beam[k] = (total_cost, new_path)
            
            # Beam 剪枝：只保留最好的 beam_width 个
            if len(next_beam) > beam_width:
                sorted_beam = sorted(next_beam.items(), key=lambda x: x[1][0])
                next_beam = dict(sorted_beam[:beam_width])
            
            current_beam = next_beam
        
        # 找到最优路径
        if not current_beam:
            return []
        
        best_k = min(current_beam.keys(), key=lambda k: current_beam[k][0])
        best_path = current_beam[best_k][1]
        
        # 返回对应的候选单元
        optimal_units = []
        for t, k in enumerate(best_path):
            if k < len(candidates[t]):
                optimal_units.append(candidates[t][k])
        
        return optimal_units
    
    def _backtrack(
        self,
        delta: List[dict],
        psi: List[dict],
        N: int,
        K_list: List[int]
    ) -> List[int]:
        """回溯找到最优路径
        
        Returns:
            路径：每个时刻选择的候选索引
        """
        # 找到最后一个时刻的最优候选
        best_k = min(delta[N-1].keys(), key=lambda k: delta[N-1][k])
        
        # 回溯
        path = [0] * N
        path[N-1] = best_k
        
        for t in range(N-2, -1, -1):
            path[t] = psi[t+1][path[t+1]]
        
        return path
    
    def get_path_cost(
        self,
        targets: List[TargetUnit],
        unit_sequence: List[CandidateUnit]
    ) -> float:
        """计算给定路径的总代价（用于评估）"""
        if len(targets) != len(unit_sequence):
            raise ValueError("Target and unit sequence length mismatch")
        
        total_cost = 0.0
        
        # 目标代价
        for target, unit in zip(targets, unit_sequence):
            total_cost += self.cost_fn.target_cost(target, unit)
        
        # 拼接代价
        for i in range(len(unit_sequence) - 1):
            total_cost += self.cost_fn.concatenation_cost(
                unit_sequence[i],
                unit_sequence[i + 1]
            )
        
        return total_cost
