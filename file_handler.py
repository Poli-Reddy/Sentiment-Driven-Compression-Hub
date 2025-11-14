import pandas as pd
import chardet

MAX_FILE_SIZE = 200 * 1024 * 1024  # 200 MB limit


def detect_encoding(file_bytes):
    """Detect file encoding using chardet."""
    result = chardet.detect(file_bytes)
    return result['encoding'] if result['encoding'] else 'utf-8'


def read_uploaded_file(uploaded_file):
    """
    Read uploaded file and return data with file type.
    
    Returns:
        tuple: (data, file_type)
            - For txt: (text_content, "txt")
            - For csv: (dataframe_iterator, "csv_stream")
    """
    if uploaded_file is None:
        raise ValueError("No file uploaded")
    
    # Check file size
    file_size = uploaded_file.size
    if file_size > MAX_FILE_SIZE:
        raise ValueError(f"File too large. Maximum size is {MAX_FILE_SIZE // (1024*1024)} MB")
    
    if file_size == 0:
        raise ValueError("File is empty")
    
    file_extension = uploaded_file.name.split('.')[-1].lower()
    
    if file_extension == 'txt':
        # Read text file with encoding detection
        file_bytes = uploaded_file.read()
        encoding = detect_encoding(file_bytes)
        
        try:
            text_content = file_bytes.decode(encoding)
        except UnicodeDecodeError:
            # Fallback to utf-8 with error handling
            text_content = file_bytes.decode('utf-8', errors='ignore')
        
        if not text_content.strip():
            raise ValueError("Text file is empty or contains no readable content")
        
        return text_content, "txt"
    
    elif file_extension == 'csv':
        # Read CSV in chunks for memory efficiency
        try:
            # Try to read with default encoding first
            uploaded_file.seek(0)
            df_iterator = pd.read_csv(uploaded_file, chunksize=10000, encoding='utf-8')
            return df_iterator, "csv_stream"
        except UnicodeDecodeError:
            # Fallback to encoding detection
            uploaded_file.seek(0)
            file_bytes = uploaded_file.read()
            encoding = detect_encoding(file_bytes)
            uploaded_file.seek(0)
            df_iterator = pd.read_csv(uploaded_file, chunksize=10000, encoding=encoding)
            return df_iterator, "csv_stream"
        except pd.errors.EmptyDataError:
            raise ValueError("CSV file is empty")
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {str(e)}")
    
    else:
        raise ValueError(f"Unsupported file type: .{file_extension}. Please upload .txt or .csv files.")
