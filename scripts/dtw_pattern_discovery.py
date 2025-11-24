"""DTW Pattern Discovery Module for Agent2

Dynamic Time Warping based pattern discovery to enhance morpheme segmentation.
"""
import numpy as np
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw
import librosa
from typing import List, Tuple, Dict, Optional
import pickle
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DTWPatternDiscovery:
    """DTW 模式发现器"""
    
    def __init__(self, 
                 similarity_threshold: float = 0.7,
                 min_pattern_length_ms: int = 100,
                 max_pattern_length_ms: int = 500,
                 sr: int = 16000):
        """初始化
        
        Args:
            similarity_threshold: 相似度阈值 [0, 1]
            min_pattern_length_ms: 最小模式长度（毫秒）
            max_pattern_length_ms: 最大模式长度（毫秒）
            sr: 采样率
        """
        self.similarity_threshold = similarity_threshold
        self.min_pattern_length = int(min_pattern_length_ms * sr / 1000)
        self.max_pattern_length = int(max_pattern_length_ms * sr / 1000)
        self.sr = sr
        
        # 模式库
        self.pattern_templates: List[Dict] = []
        
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """提取 MFCC 特征"""
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=13)
        # 时间维度标准化
        mfcc = (mfcc - np.mean(mfcc, axis=1, keepdims=True)) / (np.std(mfcc, axis=1, keepdims=True) + 1e-8)
        return mfcc.T  # (time, features)
    
    def compute_dtw_distance(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """计算 DTW 距离"""
        distance, _ = fastdtw(feat1, feat2, dist=euclidean)
        # 归一化到 [0, 1]
        normalized_dist = distance / (len(feat1) + len(feat2))
        return normalized_dist
    
    def sliding_window_search(self, 
                              audio: np.ndarray,
                              window_size: int,
                              step_size: int) -> List[Dict]:
        """滑动窗口搜索相似片段
        
        Args:
            audio: 音频信号
            window_size: 窗口大小（采样点）
            step_size: 步长
            
        Returns:
            相似片段列表
        """
        features = self.extract_mfcc(audio)
        candidates = []
        
        # 滑动窗口提取候选
        for i in range(0, len(audio) - window_size, step_size):
            window_audio = audio[i:i+window_size]
            start_frame = int(i / len(audio) * len(features))
            end_frame = int((i + window_size) / len(audio) * len(features))
            window_feat = features[start_frame:end_frame]
            
            candidates.append({
                'start_sample': i,
                'end_sample': i + window_size,
                'audio': window_audio,
                'features': window_feat,
            })
        
        return candidates
    
    def find_repeated_patterns(self, 
                               audio: np.ndarray,
                               min_occurrences: int = 3) -> List[Dict]:
        """发现重复模式
        
        Args:
            audio: 音频信号
            min_occurrences: 最小出现次数
            
        Returns:
            重复模式列表
        """
        patterns = []
        
        # 多尺度搜索
        for window_size in [self.min_pattern_length, 
                           (self.min_pattern_length + self.max_pattern_length) // 2,
                           self.max_pattern_length]:
            
            step_size = window_size // 4  # 25% overlap
            candidates = self.sliding_window_search(audio, window_size, step_size)
            
            if len(candidates) < min_occurrences:
                continue
            
            # 计算候选间的相似度矩阵
            n = len(candidates)
            similarity_matrix = np.zeros((n, n))
            
            for i in range(n):
                for j in range(i+1, n):
                    dist = self.compute_dtw_distance(
                        candidates[i]['features'],
                        candidates[j]['features']
                    )
                    similarity = 1.0 - min(dist, 1.0)
                    similarity_matrix[i, j] = similarity
                    similarity_matrix[j, i] = similarity
            
            # 聚类：找到相似的候选组
            visited = set()
            for i in range(n):
                if i in visited:
                    continue
                
                # 找到与 i 相似的所有候选
                similar_indices = np.where(similarity_matrix[i] >= self.similarity_threshold)[0]
                
                if len(similar_indices) >= min_occurrences:
                    # 发现模式
                    pattern_instances = [candidates[idx] for idx in similar_indices]
                    
                    # 使用第一个实例作为模板
                    template = pattern_instances[0]
                    
                    patterns.append({
                        'template_audio': template['audio'],
                        'template_features': template['features'],
                        'occurrences': len(similar_indices),
                        'instances': pattern_instances,
                        'avg_similarity': np.mean(similarity_matrix[i, similar_indices]),
                        'window_size_ms': window_size / self.sr * 1000,
                    })
                    
                    visited.update(similar_indices)
        
        # 按出现次数排序
        patterns.sort(key=lambda x: x['occurrences'], reverse=True)
        
        return patterns
    
    def segment_by_dtw_patterns(self, 
                                audio: np.ndarray,
                                patterns: List[Dict]) -> List[Tuple[int, int, int]]:
        """使用 DTW 模式切割音频
        
        Args:
            audio: 音频信号
            patterns: 模式列表
            
        Returns:
            切割点列表 [(start, end, pattern_id), ...]
        """
        if not patterns:
            return []
        
        features = self.extract_mfcc(audio)
        segments = []
        used_regions = set()
        
        # 对每个模式，在音频中查找匹配
        for pattern_id, pattern in enumerate(patterns):
            template_feat = pattern['template_features']
            template_len = len(pattern['template_audio'])
            
            # 滑动窗口匹配
            step_size = template_len // 4
            for i in range(0, len(audio) - template_len, step_size):
                # 检查是否已被使用
                if any(s <= i < e for s, e in used_regions):
                    continue
                
                start_frame = int(i / len(audio) * len(features))
                end_frame = int((i + template_len) / len(audio) * len(features))
                window_feat = features[start_frame:end_frame]
                
                # 计算相似度
                dist = self.compute_dtw_distance(template_feat, window_feat)
                similarity = 1.0 - min(dist, 1.0)
                
                if similarity >= self.similarity_threshold:
                    segments.append((i, i + template_len, pattern_id))
                    used_regions.add((i, i + template_len))
        
        # 按起始位置排序
        segments.sort(key=lambda x: x[0])
        
        return segments
    
    def save_patterns(self, output_path: str):
        """保存模式库"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # 只保存必要信息（音频太大，不保存）
        save_data = []
        for pattern in self.pattern_templates:
            save_data.append({
                'template_features': pattern['template_features'],
                'occurrences': pattern['occurrences'],
                'avg_similarity': pattern['avg_similarity'],
                'window_size_ms': pattern['window_size_ms'],
            })
        
        with open(output_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        logger.info(f"✓ Saved {len(save_data)} patterns to {output_path}")
    
    def load_patterns(self, input_path: str):
        """加载模式库"""
        with open(input_path, 'rb') as f:
            self.pattern_templates = pickle.load(f)
        
        logger.info(f"✓ Loaded {len(self.pattern_templates)} patterns from {input_path}")


def discover_patterns_from_audio(audio_path: str, 
                                 output_dir: str,
                                 min_occurrences: int = 3) -> List[Dict]:
    """从音频文件发现模式
    
    Args:
        audio_path: 音频文件路径
        output_dir: 输出目录
        min_occurrences: 最小出现次数
        
    Returns:
        发现的模式列表
    """
    # 加载音频
    audio, sr = librosa.load(audio_path, sr=16000)
    
    # 初始化发现器
    discoverer = DTWPatternDiscovery(
        similarity_threshold=0.7,
        min_pattern_length_ms=100,
        max_pattern_length_ms=500,
        sr=sr
    )
    
    # 发现模式
    logger.info(f"Discovering patterns in {audio_path}...")
    patterns = discoverer.find_repeated_patterns(audio, min_occurrences=min_occurrences)
    
    logger.info(f"Found {len(patterns)} patterns")
    
    # 保存模式
    if patterns:
        output_path = Path(output_dir) / f"{Path(audio_path).stem}_patterns.pkl"
        discoverer.pattern_templates = patterns
        discoverer.save_patterns(str(output_path))
    
    return patterns


if __name__ == '__main__':
    # 测试
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python dtw_pattern_discovery.py <audio_file>")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    output_dir = "/data/home/sim6g/hajimi/agent2/dtw_patterns"
    
    patterns = discover_patterns_from_audio(audio_file, output_dir, min_occurrences=3)
    
    print(f"\n✓ Discovered {len(patterns)} patterns")
    for i, p in enumerate(patterns[:5]):
        print(f"  Pattern {i+1}: {p['occurrences']} occurrences, "
              f"{p['window_size_ms']:.0f}ms, "
              f"similarity={p['avg_similarity']:.2f}")
