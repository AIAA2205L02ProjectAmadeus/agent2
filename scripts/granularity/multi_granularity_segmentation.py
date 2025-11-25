"""Multi-Granularity Segmentation for Agent2

支持三个层级的语素切割：
- Micro (50-100ms): Onset 基础切割
- Meso (200-500ms): 静音切割（主库，现有方案）
- Macro (1s+): 乐句/短句切割
"""
import os
import numpy as np
import librosa
import soundfile as sf
from typing import List, Tuple, Dict
from pathlib import Path
import json
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


class MultiGranularitySegmenter:
    """多级颗粒度切割器"""
    
    # 颗粒度定义
    GRANULARITY_MICRO = 'micro'   # 50-100ms
    GRANULARITY_MESO = 'meso'     # 200-500ms
    GRANULARITY_MACRO = 'macro'   # 1s+
    
    def __init__(self, sr: int = 16000):
        """初始化
        
        Args:
            sr: 采样率
        """
        self.sr = sr
        
    def segment_micro(self, 
                     audio: np.ndarray,
                     min_len_ms: int = 50,
                     max_len_ms: int = 100) -> List[Tuple[int, int]]:
        """Micro 级切割：基于 Onset 检测
        
        Args:
            audio: 音频信号
            min_len_ms: 最小长度（毫秒）
            max_len_ms: 最大长度（毫秒）
            
        Returns:
            切割区间列表 [(start, end), ...]
        """
        # Onset 检测
        onset_frames = librosa.onset.onset_detect(
            y=audio, 
            sr=self.sr,
            units='samples',
            backtrack=True
        )
        
        if len(onset_frames) == 0:
            return []
        
        segments = []
        min_len = int(min_len_ms * self.sr / 1000)
        max_len = int(max_len_ms * self.sr / 1000)
        
        for i in range(len(onset_frames) - 1):
            start = onset_frames[i]
            end = onset_frames[i + 1]
            
            # 长度约束
            if end - start < min_len:
                continue
            
            if end - start > max_len:
                # 切成多段
                num_segments = (end - start) // max_len + 1
                segment_len = (end - start) // num_segments
                
                for j in range(num_segments):
                    seg_start = start + j * segment_len
                    seg_end = start + (j + 1) * segment_len if j < num_segments - 1 else end
                    
                    if seg_end - seg_start >= min_len:
                        segments.append((seg_start, seg_end))
            else:
                segments.append((start, end))
        
        return segments
    
    def segment_meso(self,
                    audio: np.ndarray,
                    top_db: int = 30,
                    min_len_ms: int = 300,
                    max_len_ms: int = 2000) -> List[Tuple[int, int]]:
        """Meso 级切割：静音切割（主库，现有方案）
        
        Args:
            audio: 音频信号
            top_db: 静音阈值
            min_len_ms: 最小长度 (默认 300ms)
            max_len_ms: 最大长度 (默认 2000ms)
            
        Returns:
            切割区间列表
        """
        # 静音检测
        intervals = librosa.effects.split(audio, top_db=top_db)
        
        segments = []
        min_len = int(min_len_ms * self.sr / 1000)
        max_len = int(max_len_ms * self.sr / 1000)
        
        for start, end in intervals:
            duration = end - start
            
            if duration < min_len:
                continue
            
            if duration > max_len:
                # 只有当片段非常长时才尝试进一步分割，而不是强制切碎
                # 使用更严格的静音阈值尝试寻找内部断点
                sub_audio = audio[start:end]
                # 只有在确实能找到断点时才分割，否则保留原样（如果它不是太长的话）
                # 这里我们放宽策略：如果找不到断点，且长度不超过 2 * max_len，就保留
                try:
                    sub_intervals = librosa.effects.split(sub_audio, top_db=top_db + 10)
                    
                    if len(sub_intervals) > 1:
                        for sub_start, sub_end in sub_intervals:
                            seg_start = start + sub_start
                            seg_end = start + sub_end
                            if seg_end - seg_start >= min_len:
                                segments.append((seg_start, seg_end))
                    else:
                        # 无法进一步分割，保留原片段
                        segments.append((start, end))
                except:
                    segments.append((start, end))
            else:
                segments.append((start, end))
        
        return segments
    
    def segment_macro(self,
                     audio: np.ndarray,
                     min_len_ms: int = 1000,
                     max_len_ms: int = 5000) -> List[Tuple[int, int]]:
        """Macro 级切割：乐句/短句级别
        
        使用能量包络和长时静音检测
        
        Args:
            audio: 音频信号
            min_len_ms: 最小长度
            max_len_ms: 最大长度
            
        Returns:
            切割区间列表
        """
        # 计算能量包络
        hop_length = 512
        rms = librosa.feature.rms(y=audio, hop_length=hop_length)[0]
        
        # 平滑
        from scipy.ndimage import gaussian_filter1d
        rms_smooth = gaussian_filter1d(rms, sigma=5)
        
        # 阈值检测（更低的阈值用于长段落）
        threshold = np.mean(rms_smooth) * 0.3
        
        # 找到静音段
        silence_frames = rms_smooth < threshold
        
        # 转换为采样点
        frame_to_sample = lambda f: int(f * hop_length)
        
        segments = []
        in_segment = False
        segment_start = 0
        
        min_len = int(min_len_ms * self.sr / 1000)
        max_len = int(max_len_ms * self.sr / 1000)
        
        for i, is_silence in enumerate(silence_frames):
            if not is_silence and not in_segment:
                # 段落开始
                segment_start = frame_to_sample(i)
                in_segment = True
            elif is_silence and in_segment:
                # 段落结束
                segment_end = frame_to_sample(i)
                
                if segment_end - segment_start >= min_len:
                    # 如果太长，分段
                    if segment_end - segment_start > max_len:
                        num_parts = (segment_end - segment_start) // max_len + 1
                        part_len = (segment_end - segment_start) // num_parts
                        
                        for j in range(num_parts):
                            part_start = segment_start + j * part_len
                            part_end = segment_start + (j + 1) * part_len if j < num_parts - 1 else segment_end
                            segments.append((part_start, part_end))
                    else:
                        segments.append((segment_start, segment_end))
                
                in_segment = False
        
        # 处理最后一个段落
        if in_segment:
            segment_end = len(audio)
            if segment_end - segment_start >= min_len:
                segments.append((segment_start, segment_end))
        
        return segments
    
    def segment_all_granularities(self, audio: np.ndarray) -> Dict[str, List[Tuple[int, int]]]:
        """对音频进行三个层级的切割
        
        Returns:
            字典：{'micro': [...], 'meso': [...], 'macro': [...]}
        """
        return {
            self.GRANULARITY_MICRO: self.segment_micro(audio),
            self.GRANULARITY_MESO: self.segment_meso(audio),
            self.GRANULARITY_MACRO: self.segment_macro(audio),
        }


def process_audio_file_multi_granularity(
    audio_path: str,
    output_base_dir: str,
    save_audio: bool = True
) -> Dict:
    """处理单个音频文件，生成多级颗粒度切割
    
    Args:
        audio_path: 音频文件路径
        output_base_dir: 输出基础目录
        save_audio: 是否保存音频文件
        
    Returns:
        元数据字典
    """
    # 加载音频
    audio, sr = librosa.load(audio_path, sr=16000)
    
    # 初始化切割器
    segmenter = MultiGranularitySegmenter(sr=sr)
    
    # 执行切割
    all_segments = segmenter.segment_all_granularities(audio)
    
    # 保存结果
    filename_base = Path(audio_path).stem
    metadata = {
        'source_file': audio_path,
        'granularities': {}
    }
    
    for granularity, segments in all_segments.items():
        if not segments:
            continue
        
        # 创建输出目录
        output_dir = Path(output_base_dir) / granularity / filename_base
        output_dir.mkdir(parents=True, exist_ok=True)
        
        granularity_metadata = []
        
        for i, (start, end) in enumerate(segments):
            segment_audio = audio[start:end]
            duration_ms = len(segment_audio) / sr * 1000
            
            # 保存音频
            if save_audio:
                output_path = output_dir / f"{filename_base}_{granularity}_{i:04d}.wav"
                sf.write(output_path, segment_audio, sr)
            
            # 元数据
            granularity_metadata.append({
                'id': f"{filename_base}_{granularity}_{i:04d}",
                'granularity': granularity,
                'start_sample': int(start),
                'end_sample': int(end),
                'duration_ms': float(duration_ms),
                'file_path': str(output_path) if save_audio else None,
            })
        
        metadata['granularities'][granularity] = {
            'count': len(segments),
            'segments': granularity_metadata
        }
    
    return metadata


def batch_process_multi_granularity(
    input_dir: str,
    output_dir: str,
    db_output_path: str
):
    """批量处理音频文件
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        db_output_path: 数据库输出路径
    """
    # 查找音频文件
    audio_files = []
    for ext in ['*.wav', '*.mp3', '*.flac']:
        audio_files.extend(Path(input_dir).glob(ext))
    
    print(f"Found {len(audio_files)} audio files")
    
    # 处理
    all_metadata = []
    
    for audio_file in tqdm(audio_files, desc="Processing"):
        try:
            metadata = process_audio_file_multi_granularity(
                str(audio_file),
                output_dir,
                save_audio=True
            )
            all_metadata.append(metadata)
        except Exception as e:
            print(f"Error processing {audio_file}: {e}")
    
    # 保存数据库
    with open(db_output_path, 'w', encoding='utf-8') as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)
    
    # 统计
    stats = {
        'micro': 0,
        'meso': 0,
        'macro': 0
    }
    
    for meta in all_metadata:
        for gran, data in meta['granularities'].items():
            stats[gran] += data['count']
    
    print(f"\n✓ Processing completed!")
    print(f"  Micro segments: {stats['micro']}")
    print(f"  Meso segments: {stats['meso']}")
    print(f"  Macro segments: {stats['macro']}")
    print(f"  Total: {sum(stats.values())}")
    print(f"  Database: {db_output_path}")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python multi_granularity_segmentation.py <input_dir> <output_dir>")
        print("Example: python multi_granularity_segmentation.py /path/to/vocals /path/to/output")
        sys.exit(1)
    
    input_dir = sys.argv[1]
    output_dir = sys.argv[2]
    db_path = os.path.join(output_dir, 'morpheme_database_multi_granularity.json')
    
    batch_process_multi_granularity(input_dir, output_dir, db_path)
