import lzma
import zstandard as zstd
from huffman import huffman_decompress
import pickle


def detect_compression_type(file_bytes):
    """
    Detect compression type from file signature/magic bytes.
    
    Returns:
        str: 'lzma', 'zstd', 'huffman', or 'unknown'
    """
    if len(file_bytes) < 4:
        return 'unknown'
    
    # LZMA/XZ magic bytes: FD 37 7A 58 5A 00
    if file_bytes[:6] == b'\xFD\x37\x7A\x58\x5A\x00':
        return 'lzma'
    
    # Zstandard magic bytes: 28 B5 2F FD
    if file_bytes[:4] == b'\x28\xB5\x2F\xFD':
        return 'zstd'
    
    # Huffman (custom format - check if it's pickled or raw bytes)
    try:
        # Try to detect if it's our huffman format
        if b'huffman' in file_bytes[:100].lower():
            return 'huffman'
    except:
        pass
    
    return 'unknown'


def decompress_file(file_bytes, compression_type=None):
    """
    Decompress file based on compression type.
    
    Args:
        file_bytes: Compressed file bytes
        compression_type: Optional type hint ('lzma', 'zstd', 'huffman')
        
    Returns:
        tuple: (decompressed_text, compression_type, success, error_message)
    """
    if compression_type is None:
        compression_type = detect_compression_type(file_bytes)
    
    try:
        if compression_type == 'lzma':
            decompressed = lzma.decompress(file_bytes)
            return decompressed.decode('utf-8'), 'LZMA', True, None
            
        elif compression_type == 'zstd':
            dctx = zstd.ZstdDecompressor()
            decompressed = dctx.decompress(file_bytes)
            return decompressed.decode('utf-8'), 'Zstandard', True, None
            
        elif compression_type == 'huffman':
            # Huffman requires the tree - this is a limitation
            # For now, return error message
            return None, 'Huffman', False, "Huffman decompression requires the original tree structure. Please use LZMA or Zstandard for standalone decompression."
            
        else:
            return None, 'Unknown', False, f"Unknown compression format. Detected as: {compression_type}"
            
    except Exception as e:
        return None, compression_type, False, f"Decompression failed: {str(e)}"


def get_compression_info(file_bytes):
    """
    Get information about compressed file without decompressing.
    
    Returns:
        dict: Information about the compressed file
    """
    compression_type = detect_compression_type(file_bytes)
    
    info = {
        'type': compression_type,
        'compressed_size': len(file_bytes),
        'compressed_size_mb': len(file_bytes) / (1024 * 1024)
    }
    
    return info
