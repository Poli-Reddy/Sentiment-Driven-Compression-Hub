import heapq
import collections

class HuffmanNode:
    def __init__(self, char, freq):
        self.char = char
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq


def make_frequency_dict(text):
    return collections.Counter(text)


def make_heap(frequency_dict):
    heap = []
    for char, freq in frequency_dict.items():
        heapq.heappush(heap, HuffmanNode(char, freq))
    return heap


def build_huffman_tree(heap):
    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        merged = HuffmanNode(None, node1.freq + node2.freq)
        merged.left = node1
        merged.right = node2
        heapq.heappush(heap, merged)
    return heap[0]


def make_codes_helper(root, current_code, codes):
    if root is None:
        return
    if root.char is not None:
        codes[root.char] = current_code
        return
    make_codes_helper(root.left, current_code + "0", codes)
    make_codes_helper(root.right, current_code + "1", codes)


def make_codes(root):
    codes = {}
    make_codes_helper(root, "", codes)
    return codes


def get_encoded_text(text, codes):
    return "".join(codes[char] for char in text)


def pad_encoded_text(encoded_text):
    extra_padding = 8 - len(encoded_text) % 8
    encoded_text += "0" * extra_padding
    padded_info = "{0:08b}".format(extra_padding)
    return padded_info + encoded_text


def get_byte_array(padded_encoded_text):
    if len(padded_encoded_text) % 8 != 0:
        raise ValueError("Encoded text not padded properly.")
    return bytearray(int(padded_encoded_text[i:i + 8], 2)
                     for i in range(0, len(padded_encoded_text), 8))


_huffman_cache = {}

def huffman_compress(text):
    """Compress text using Huffman coding (optimized for reuse)."""
    if not text:
        return b"", None

    freq = tuple(sorted(collections.Counter(text).items()))
    if freq in _huffman_cache:
        codes, root = _huffman_cache[freq]
    else:
        heap = make_heap(dict(freq))
        root = build_huffman_tree(heap)
        codes = make_codes(root)
        _huffman_cache[freq] = (codes, root)

    encoded_text = get_encoded_text(text, codes)
    padded_encoded_text = pad_encoded_text(encoded_text)
    byte_array = get_byte_array(padded_encoded_text)
    return bytes(byte_array), root


def remove_padding(padded_encoded_text):
    padded_info = padded_encoded_text[:8]
    extra_padding = int(padded_info, 2)
    encoded_text = padded_encoded_text[8:-extra_padding or None]
    return encoded_text


def decode_text(encoded_text, root):
    decoded_text = []
    current_node = root
    for bit in encoded_text:
        current_node = current_node.left if bit == '0' else current_node.right
        if current_node.char is not None:
            decoded_text.append(current_node.char)
            current_node = root
    return "".join(decoded_text)


def huffman_decompress(byte_array, root):
    encoded_text = "".join(bin(byte)[2:].rjust(8, "0") for byte in byte_array)
    encoded_text = remove_padding(encoded_text)
    return decode_text(encoded_text, root)
