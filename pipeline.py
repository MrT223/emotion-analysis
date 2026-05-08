"""
=============================================================
Data Preprocessing Pipeline - Sentiment Analysis
Môn: Text Mining
=============================================================
Pipeline: Raw Text -> Clean -> Tokenize -> Encode -> Model-ready
=============================================================
"""
import pandas as pd
import re
import os
import sys
import io
import numpy as np
import pickle
from collections import Counter

# Fix Windows terminal encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUTPUT_DIR = 'pipeline_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ====== STEP 1: LOAD DATA ======
print("=" * 60)
print("STEP 1: Load Data")
print("=" * 60)
df = pd.read_csv('full_train_1.csv')
df = df.dropna(subset=['Comment', 'Rating'])
df = df[df['Comment'].str.strip() != '']
df['Rating'] = df['Rating'].astype(float).astype(int)
print(f"Loaded {len(df)} samples")

# ====== STEP 2: TEXT CLEANING ======
print("\n" + "=" * 60)
print("STEP 2: Text Cleaning")
print("=" * 60)

def clean_text(text):
    """
    Cleaning pipeline:
    1. Lowercase
    2. Remove URLs
    3. Remove emails
    4. Remove emojis
    5. Remove special characters (keep Vietnamese diacritics)
    6. Remove extra whitespace
    7. Remove repeated characters (e.g., 'ngonnnn' -> 'ngon')
    """
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    
    # Remove emails
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove emojis and special unicode
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"
        u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF"
        u"\U0001F1E0-\U0001F1FF"
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        u"\U0001f926-\U0001f937"
        u"\U00010000-\U0010ffff"
        "]+", flags=re.UNICODE)
    text = emoji_pattern.sub('', text)
    
    # Keep Vietnamese characters, digits, spaces
    text = re.sub(r'[^\w\sàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]', ' ', text)
    
    # Remove repeated characters (3+ same char -> 2)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Vietnamese teen-code / abbreviation mapping
TEENCODE_MAP = {
    'ko': 'không', 'k': 'không', 'kg': 'không', 'khong': 'không',
    'dc': 'được', 'đc': 'được', 'dk': 'được', 'đk': 'được',
    'vs': 'với', 'v': 'với',
    'ng': 'người', 'ngta': 'người ta',
    'mk': 'mình', 'mn': 'mọi người', 'mng': 'mọi người',
    'ntn': 'như thế nào', 'nv': 'nhân viên',
    'cx': 'cũng', 'cg': 'cũng',
    'bnao': 'bao giờ', 'bh': 'bao giờ',
    'trc': 'trước', 'ns': 'nói',
    'j': 'gì', 'gj': 'gì',
    'r': 'rồi', 'oy': 'rồi',
    'nc': 'nước', 'nch': 'nói chung',
    'bt': 'bình thường', 'bth': 'bình thường',
    'ks': 'khách sạn', 'nh': 'nhà hàng',
    'ok': 'được', 'okie': 'được',
    'ship': 'giao hàng',
    'order': 'đặt hàng', 'od': 'đặt hàng',
    'bro': 'bạn', 'sis': 'bạn',
    'tks': 'cảm ơn', 'thanks': 'cảm ơn',
    'review': 'đánh giá',
    'feedback': 'phản hồi',
    'checkin': 'đăng ký',
    'best': 'tốt nhất',
    'hnay': 'hôm nay', 'hqua': 'hôm qua',
    'iem': 'em', 'e': 'em',
    'a': 'anh',
    'xl': 'xin lỗi',
    'sp': 'sản phẩm',
    'cmt': 'bình luận',
    'tl': 'trả lời',
}

def replace_teencode(text):
    """Replace Vietnamese teen-code with standard words"""
    words = text.split()
    result = []
    for word in words:
        result.append(TEENCODE_MAP.get(word, word))
    return ' '.join(result)

# Apply cleaning
df['text_cleaned'] = df['Comment'].apply(clean_text)
df['text_cleaned'] = df['text_cleaned'].apply(replace_teencode)

print("Sample cleaning results:")
for i in range(3):
    print(f"\n  Original:  {df['Comment'].iloc[i][:100]}...")
    print(f"  Cleaned:   {df['text_cleaned'].iloc[i][:100]}...")

# ====== STEP 3: WORD SEGMENTATION (Vietnamese) ======
print("\n" + "=" * 60)
print("STEP 3: Word Segmentation (underthesea)")
print("=" * 60)

try:
    from underthesea import word_tokenize, pos_tag, ner
    
    def segment_text(text):
        """Vietnamese word segmentation using underthesea"""
        return word_tokenize(text, format="text")
    
    # Apply word segmentation (this takes a while)
    print("Applying word segmentation... (this may take several minutes)")
    df['text_segmented'] = df['text_cleaned'].apply(segment_text)
    
    print("\nSample segmentation results:")
    for i in range(3):
        print(f"\n  Cleaned:    {df['text_cleaned'].iloc[i][:100]}...")
        print(f"  Segmented:  {df['text_segmented'].iloc[i][:100]}...")
    
    # POS Tagging demo
    print("\n" + "=" * 60)
    print("STEP 3b: POS Tagging Demo")
    print("=" * 60)
    sample = df['text_cleaned'].iloc[0]
    pos_result = pos_tag(sample)
    print(f"Text: {sample[:80]}...")
    print(f"POS Tags: {pos_result[:10]}...")
    
    # NER demo  
    print("\n" + "=" * 60)
    print("STEP 3c: NER Demo")
    print("=" * 60)
    ner_result = ner(sample)
    print(f"NER Tags: {ner_result[:10]}...")
    
    USE_SEGMENTED = True
except Exception as e:
    print(f"Warning: underthesea segmentation failed: {e}")
    print("Using basic whitespace tokenization instead.")
    df['text_segmented'] = df['text_cleaned']
    USE_SEGMENTED = False

# ====== STEP 4: BUILD VOCABULARY ======
print("\n" + "=" * 60)
print("STEP 4: Build Vocabulary")
print("=" * 60)

# Vietnamese stopwords
STOPWORDS_VI = set([
    'và', 'là', 'của', 'có', 'cho', 'được', 'trong', 'đã', 'với', 'không',
    'này', 'các', 'để', 'một', 'những', 'từ', 'đến', 'như', 'cũng', 'nhưng',
    'hay', 'rất', 'thì', 'khi', 'ở', 'nên', 'mà', 'vì', 'còn', 'đó',
    'tôi', 'mình', 'bạn', 'anh', 'chị', 'em', 'họ', 'nó', 'thế', 'ra',
    'lại', 'rồi', 'đi', 'lên', 'về', 'nữa', 'quá', 'lắm', 'thấy', 'phải',
    'bị', 'vẫn', 'lúc', 'sau', 'trước', 'nào', 'thật', 'hơn', 'chỉ', 'vào',
    'qua', 'sẽ', 'tại', 'theo', 'trên', 'dưới', 'người', 'chưa', 'nhiều',
    'ít', 'luôn', 'đều', 'gì', 'ai', 'đâu', 'sao', 'bao', 'chứ', 'nhé',
])

text_col = 'text_segmented'

# Build word counter
word_counter = Counter()
for text in df[text_col]:
    words = str(text).split()
    words = [w for w in words if w not in STOPWORDS_VI and len(w) > 1]
    word_counter.update(words)

print(f"Total unique words: {len(word_counter)}")

# Filter by minimum frequency
MIN_FREQ = 3
vocab_words = [word for word, count in word_counter.items() if count >= MIN_FREQ]
print(f"Vocab size (min_freq={MIN_FREQ}): {len(vocab_words)}")

# Create word-to-index mapping
word2idx = {'<PAD>': 0, '<UNK>': 1}
for i, word in enumerate(vocab_words):
    word2idx[word] = i + 2

idx2word = {v: k for k, v in word2idx.items()}
VOCAB_SIZE = len(word2idx)
print(f"Final vocab size (with PAD, UNK): {VOCAB_SIZE}")

# ====== STEP 5: ENCODE SEQUENCES ======
print("\n" + "=" * 60)
print("STEP 5: Encode Sequences")
print("=" * 60)

MAX_LEN = 256  # Maximum sequence length

def encode_text(text, word2idx, max_len=MAX_LEN):
    """Convert text to sequence of indices"""
    words = str(text).split()
    indices = []
    for w in words:
        if w in word2idx:
            indices.append(word2idx[w])
        else:
            indices.append(word2idx['<UNK>'])
    
    # Pad or truncate
    if len(indices) < max_len:
        indices = indices + [word2idx['<PAD>']] * (max_len - len(indices))
    else:
        indices = indices[:max_len]
    
    return indices

# Encode all texts
X_encoded = np.array([encode_text(text, word2idx) for text in df[text_col]])
y = df['Rating'].values

print(f"X shape: {X_encoded.shape}")
print(f"y shape: {y.shape}")
print(f"Sample encoded (first 20 tokens): {X_encoded[0][:20]}")

# ====== STEP 6: TRAIN/VAL/TEST SPLIT ======
print("\n" + "=" * 60)
print("STEP 6: Train/Val/Test Split")
print("=" * 60)

from sklearn.model_selection import train_test_split

# 70% train, 15% val, 15% test (stratified)
X_train, X_temp, y_train, y_temp = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Train: {X_train.shape[0]} samples (Pos: {sum(y_train==1)}, Neg: {sum(y_train==0)})")
print(f"Val:   {X_val.shape[0]} samples (Pos: {sum(y_val==1)}, Neg: {sum(y_val==0)})")
print(f"Test:  {X_test.shape[0]} samples (Pos: {sum(y_test==1)}, Neg: {sum(y_test==0)})")

# ====== SAVE PIPELINE OUTPUTS ======
print("\n" + "=" * 60)
print("SAVING PIPELINE OUTPUTS")
print("=" * 60)

pipeline_data = {
    'X_train': X_train, 'y_train': y_train,
    'X_val': X_val, 'y_val': y_val,
    'X_test': X_test, 'y_test': y_test,
    'word2idx': word2idx, 'idx2word': idx2word,
    'vocab_size': VOCAB_SIZE, 'max_len': MAX_LEN,
}

with open(f'{OUTPUT_DIR}/pipeline_data.pkl', 'wb') as f:
    pickle.dump(pipeline_data, f)

# Save processed dataframe
df[['Comment', 'text_cleaned', text_col, 'Rating']].to_csv(
    f'{OUTPUT_DIR}/processed_data.csv', index=False, encoding='utf-8-sig'
)

print(f"[SAVED] {OUTPUT_DIR}/pipeline_data.pkl")
print(f"[SAVED] {OUTPUT_DIR}/processed_data.csv")
print(f"\nPipeline config: VOCAB_SIZE={VOCAB_SIZE}, MAX_LEN={MAX_LEN}")
print("\nPIPELINE COMPLETE!")
