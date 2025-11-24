"""Agent7 Core: Unit Selection Synthesis Engine

This package implements the core synthesis engine for Hajimi-Synth,
performing unit selection, Viterbi search, and waveform generation.
"""

__version__ = "0.1.0"

from .data_structures import TargetUnit, CandidateUnit, SynthesisResult
from .synthesis_engine import SynthesisEngine

__all__ = [
    'TargetUnit',
    'CandidateUnit', 
    'SynthesisResult',
    'SynthesisEngine',
]
