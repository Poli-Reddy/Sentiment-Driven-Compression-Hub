import time
import lzma
import zstandard as zstd
from huffman import huffman_compress

# Constants
CHUNK_SIZE = 1024 * 1024  # 1 MB chunks
MAX_TEXT_SIZE = 50 * 1024 * 1024  # 50 MB limit for compression


def compress_all(text_to_compress):
    """
    Compress text using multiple algorithms and return performance metrics.
    
    Args:
        text_to_compress: String to compress
        
    Returns:
        List of dictionaries containing compression results
        
    Raises:
        ValueError: If text is empty or too large
    """
    if not text_to_compress or len(text_to_compress.strip()) == 0:
        raise ValueError("Cannot compress empty text")
    
    encoded_data = text_to_compress.encode('utf-8')
    original_size = len(encoded_data)
    
    if original_size > MAX_TEXT_SIZE:
        raise ValueError(f"Text too large for compression. Maximum size is {MAX_TEXT_SIZE // (1024*1024)} MB")
    
    results = []

    # ---------- HUFFMAN ----------
    try:
        start_time = time.time()
        compressed_huffman, huffman_tree = huffman_compress(text_to_compress)
        huffman_compress_time = time.time() - start_time
        huffman_size = len(compressed_huffman)

        results.append({
            "Algorithm": "Huffman",
            "Original Size": original_size,
            "Compressed Size": huffman_size,
            "Compression Ratio": (1 - huffman_size / original_size) * 100 if original_size > 0 else 0,
            "Compression Time (s)": huffman_compress_time,
            "File": "compressed.huff",
            "Data": compressed_huffman
        })
    except Exception as e:
        results.append({
            "Algorithm": "Huffman",
            "Original Size": original_size,
            "Compressed Size": 0,
            "Compression Ratio": 0,
            "Compression Time (s)": 0,
            "File": "compressed.huff",
            "Data": b"",
            "Error": str(e)
        })

    # ---------- LZMA ----------
    try:
        start_time = time.time()
        compressed_lzma = lzma.compress(encoded_data, preset=3)
        lzma_compress_time = time.time() - start_time
        lzma_size = len(compressed_lzma)

        results.append({
            "Algorithm": "LZMA",
            "Original Size": original_size,
            "Compressed Size": lzma_size,
            "Compression Ratio": (1 - lzma_size / original_size) * 100 if original_size > 0 else 0,
            "Compression Time (s)": lzma_compress_time,
            "File": "compressed.xz",
            "Data": compressed_lzma
        })
    except Exception as e:
        results.append({
            "Algorithm": "LZMA",
            "Original Size": original_size,
            "Compressed Size": 0,
            "Compression Ratio": 0,
            "Compression Time (s)": 0,
            "File": "compressed.xz",
            "Data": b"",
            "Error": str(e)
        })

    # ---------- ZSTANDARD ----------
    try:
        start_time = time.time()
        cctx = zstd.ZstdCompressor(level=3, threads=-1)
        compressed_zstd = cctx.compress(encoded_data)
        zstd_compress_time = time.time() - start_time
        zstd_size = len(compressed_zstd)

        results.append({
            "Algorithm": "Zstandard",
            "Original Size": original_size,
            "Compressed Size": zstd_size,
            "Compression Ratio": (1 - zstd_size / original_size) * 100 if original_size > 0 else 0,
            "Compression Time (s)": zstd_compress_time,
            "File": "compressed.zst",
            "Data": compressed_zstd
        })
    except Exception as e:
        results.append({
            "Algorithm": "Zstandard",
            "Original Size": original_size,
            "Compressed Size": 0,
            "Compression Ratio": 0,
            "Compression Time (s)": 0,
            "File": "compressed.zst",
            "Data": b"",
            "Error": str(e)
        })

    return results
