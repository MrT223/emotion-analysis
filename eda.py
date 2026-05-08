"""
=============================================================
EDA (Exploratory Data Analysis) - Sentiment Analysis
Môn: Text Mining
Dataset: Vietnamese Food Reviews (full_train_1.csv)
=============================================================
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
from collections import Counter
import re
import os
import sys
import io
import numpy as np

# Fix Windows terminal encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ====== CONFIG ======
DATA_PATH = 'full_train_1.csv'
OUTPUT_DIR = 'eda_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (12, 6)

# ====== 1. LOAD DATA ======
print("=" * 60)
print("1. LOADING DATA")
print("=" * 60)
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nFirst 3 comments (preview):")
for i in range(3):
    print(f"  [{i}] {str(df['Comment'].iloc[i])[:80]}...")

# Clean: drop rows with empty Rating or Comment
df = df.dropna(subset=['Comment', 'Rating'])
df = df[df['Comment'].str.strip() != '']
df['Rating'] = df['Rating'].astype(float).astype(int)
df['label'] = df['Rating'].map({0: 'Negative', 1: 'Positive'})
print(f"\nAfter cleaning: {df.shape[0]} rows")

# ====== 2. LABEL DISTRIBUTION ======
print("\n" + "=" * 60)
print("2. LABEL DISTRIBUTION")
print("=" * 60)
label_counts = df['label'].value_counts()
print(label_counts)
print(f"\nPositive ratio: {label_counts['Positive']/len(df)*100:.1f}%")
print(f"Negative ratio: {label_counts['Negative']/len(df)*100:.1f}%")
print(f"Imbalance ratio: {label_counts['Positive']/label_counts['Negative']:.2f}:1")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
colors = ['#2ecc71', '#e74c3c']
bars = axes[0].bar(label_counts.index, label_counts.values, color=colors, edgecolor='black', linewidth=0.5)
for bar, val in zip(bars, label_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, 
                 f'{val}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom', fontweight='bold')
axes[0].set_title('Label Distribution (Bar Chart)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Count')
axes[0].set_xlabel('Sentiment')

# Pie chart
axes[1].pie(label_counts.values, labels=label_counts.index, colors=colors, 
            autopct='%1.1f%%', startangle=90, explode=(0.05, 0.05),
            textprops={'fontsize': 13, 'fontweight': 'bold'})
axes[1].set_title('Label Distribution (Pie Chart)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/01_label_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/01_label_distribution.png")

# ====== 3. COMMENT LENGTH ANALYSIS ======
print("\n" + "=" * 60)
print("3. COMMENT LENGTH ANALYSIS")
print("=" * 60)
df['comment_len'] = df['Comment'].str.len()
df['word_count'] = df['Comment'].str.split().apply(len)

print(f"Character length - Mean: {df['comment_len'].mean():.0f}, "
      f"Median: {df['comment_len'].median():.0f}, "
      f"Max: {df['comment_len'].max()}, Min: {df['comment_len'].min()}")
print(f"Word count - Mean: {df['word_count'].mean():.0f}, "
      f"Median: {df['word_count'].median():.0f}, "
      f"Max: {df['word_count'].max()}, Min: {df['word_count'].min()}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribution of comment length by label
for label, color in zip(['Positive', 'Negative'], colors):
    subset = df[df['label'] == label]
    axes[0].hist(subset['comment_len'], bins=50, alpha=0.6, label=label, color=color, edgecolor='black', linewidth=0.3)
axes[0].set_title('Distribution of Comment Length (chars)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Character Count')
axes[0].set_ylabel('Frequency')
axes[0].legend()
axes[0].set_xlim(0, 2000)

# Word count distribution
for label, color in zip(['Positive', 'Negative'], colors):
    subset = df[df['label'] == label]
    axes[1].hist(subset['word_count'], bins=50, alpha=0.6, label=label, color=color, edgecolor='black', linewidth=0.3)
axes[1].set_title('Distribution of Word Count', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Word Count')
axes[1].set_ylabel('Frequency')
axes[1].legend()
axes[1].set_xlim(0, 400)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/02_comment_length_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/02_comment_length_distribution.png")

# Box plot comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(x='label', y='comment_len', data=df, palette={'Positive': '#2ecc71', 'Negative': '#e74c3c'}, ax=axes[0])
axes[0].set_title('Comment Length by Sentiment', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Character Count')
axes[0].set_ylim(0, 1500)

sns.boxplot(x='label', y='word_count', data=df, palette={'Positive': '#2ecc71', 'Negative': '#e74c3c'}, ax=axes[1])
axes[1].set_title('Word Count by Sentiment', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Word Count')
axes[1].set_ylim(0, 300)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/03_comment_length_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/03_comment_length_boxplot.png")

# ====== 4. TOP FREQUENT WORDS ======
print("\n" + "=" * 60)
print("4. TOP FREQUENT WORDS")
print("=" * 60)

# Vietnamese stopwords (common)
STOPWORDS_VI = set([
    'và', 'là', 'của', 'có', 'cho', 'được', 'trong', 'đã', 'với', 'không',
    'này', 'các', 'để', 'một', 'những', 'từ', 'đến', 'như', 'cũng', 'nhưng',
    'hay', 'rất', 'thì', 'khi', 'ở', 'nên', 'mà', 'vì', 'còn', 'đó',
    'tôi', 'mình', 'bạn', 'anh', 'chị', 'em', 'họ', 'nó', 'thế', 'ra',
    'lại', 'rồi', 'đi', 'lên', 'về', 'nữa', 'quá', 'lắm', 'thấy', 'phải',
    'bị', 'vẫn', 'lúc', 'sau', 'trước', 'nào', 'thật', 'hơn', 'chỉ', 'vào',
    'qua', 'sẽ', 'tại', 'theo', 'trên', 'dưới', 'người', 'chưa', 'nhiều',
    'ít', 'luôn', 'đều', 'gì', 'ai', 'đâu', 'sao', 'bao', 'chứ', 'nhé',
    'ạ', 'nha', 'nhỉ', 'mấy', 'thôi', 'vậy', 'hết', 'xong', 'làm', 'biết',
    'bên', 'số', 'cái', 'lần', 'ngày', 'cả', 'rồi', 'ơi', 'thêm', 'vừa',
    'mới', 'đang', 'nhất', 'chỗ', 'suất', 'bát', 'hàng', 'quán'
])

def clean_text(text):
    """Basic text cleaning"""
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)  # Remove URLs
    text = re.sub(r'[^\w\sàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_word_freq(texts, stopwords=STOPWORDS_VI):
    """Get word frequency from list of texts"""
    words = []
    for text in texts:
        cleaned = clean_text(str(text))
        for word in cleaned.split():
            if word not in stopwords and len(word) > 1:
                words.append(word)
    return Counter(words)

pos_freq = get_word_freq(df[df['Rating'] == 1]['Comment'])
neg_freq = get_word_freq(df[df['Rating'] == 0]['Comment'])
all_freq = get_word_freq(df['Comment'])

print("Top 15 words (Overall):")
for word, count in all_freq.most_common(15):
    print(f"  {word}: {count}")

print("\nTop 15 words (Positive):")
for word, count in pos_freq.most_common(15):
    print(f"  {word}: {count}")

print("\nTop 15 words (Negative):")
for word, count in neg_freq.most_common(15):
    print(f"  {word}: {count}")

# Plot top words
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Overall
top_all = all_freq.most_common(20)
axes[0].barh([w for w, _ in top_all][::-1], [c for _, c in top_all][::-1], color='#3498db', edgecolor='black', linewidth=0.3)
axes[0].set_title('Top 20 Words (Overall)', fontsize=14, fontweight='bold')

# Positive
top_pos = pos_freq.most_common(20)
axes[1].barh([w for w, _ in top_pos][::-1], [c for _, c in top_pos][::-1], color='#2ecc71', edgecolor='black', linewidth=0.3)
axes[1].set_title('Top 20 Words (Positive)', fontsize=14, fontweight='bold')

# Negative
top_neg = neg_freq.most_common(20)
axes[2].barh([w for w, _ in top_neg][::-1], [c for _, c in top_neg][::-1], color='#e74c3c', edgecolor='black', linewidth=0.3)
axes[2].set_title('Top 20 Words (Negative)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/04_top_words.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/04_top_words.png")

# ====== 5. WORD CLOUDS ======
print("\n" + "=" * 60)
print("5. WORD CLOUDS")
print("=" * 60)
from wordcloud import WordCloud

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Positive word cloud
wc_pos = WordCloud(width=800, height=400, background_color='white', 
                   colormap='Greens', max_words=100, 
                   stopwords=STOPWORDS_VI).generate_from_frequencies(pos_freq)
axes[0].imshow(wc_pos, interpolation='bilinear')
axes[0].set_title('Word Cloud - Positive Reviews', fontsize=14, fontweight='bold')
axes[0].axis('off')

# Negative word cloud
wc_neg = WordCloud(width=800, height=400, background_color='white', 
                   colormap='Reds', max_words=100,
                   stopwords=STOPWORDS_VI).generate_from_frequencies(neg_freq)
axes[1].imshow(wc_neg, interpolation='bilinear')
axes[1].set_title('Word Cloud - Negative Reviews', fontsize=14, fontweight='bold')
axes[1].axis('off')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/05_wordclouds.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/05_wordclouds.png")

# ====== 6. N-GRAM ANALYSIS ======
print("\n" + "=" * 60)
print("6. BIGRAM ANALYSIS")
print("=" * 60)

def get_ngrams(texts, n=2, stopwords=STOPWORDS_VI):
    """Get n-gram frequency"""
    ngrams = []
    for text in texts:
        words = clean_text(str(text)).split()
        words = [w for w in words if w not in stopwords and len(w) > 1]
        for i in range(len(words) - n + 1):
            ngram = ' '.join(words[i:i+n])
            ngrams.append(ngram)
    return Counter(ngrams)

pos_bigrams = get_ngrams(df[df['Rating'] == 1]['Comment'], n=2)
neg_bigrams = get_ngrams(df[df['Rating'] == 0]['Comment'], n=2)

print("Top 10 Bigrams (Positive):")
for bg, cnt in pos_bigrams.most_common(10):
    print(f"  {bg}: {cnt}")

print("\nTop 10 Bigrams (Negative):")
for bg, cnt in neg_bigrams.most_common(10):
    print(f"  {bg}: {cnt}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

top_pos_bg = pos_bigrams.most_common(15)
axes[0].barh([w for w, _ in top_pos_bg][::-1], [c for _, c in top_pos_bg][::-1], color='#2ecc71', edgecolor='black', linewidth=0.3)
axes[0].set_title('Top 15 Bigrams (Positive)', fontsize=14, fontweight='bold')

top_neg_bg = neg_bigrams.most_common(15)
axes[1].barh([w for w, _ in top_neg_bg][::-1], [c for _, c in top_neg_bg][::-1], color='#e74c3c', edgecolor='black', linewidth=0.3)
axes[1].set_title('Top 15 Bigrams (Negative)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/06_bigrams.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/06_bigrams.png")

# ====== 7. REVIEW LENGTH STATISTICS TABLE ======
print("\n" + "=" * 60)
print("7. STATISTICS SUMMARY")
print("=" * 60)

stats = df.groupby('label').agg(
    count=('Comment', 'count'),
    avg_chars=('comment_len', 'mean'),
    median_chars=('comment_len', 'median'),
    avg_words=('word_count', 'mean'),
    median_words=('word_count', 'median'),
    max_words=('word_count', 'max'),
    min_words=('word_count', 'min')
).round(1)
print(stats)

# ====== 8. RATING PER REVIEW ID ANALYSIS ======
print("\n" + "=" * 60)
print("8. DATA QUALITY SUMMARY")
print("=" * 60)
print(f"Total samples: {len(df)}")
print(f"Unique reviewers (UserId): {df['UserId'].nunique()}")
print(f"Unique reviews (RevId): {df['RevId'].nunique()}")
print(f"Duplicate comments: {df['Comment'].duplicated().sum()}")
print(f"Missing values:\n{df.isnull().sum()}")

# Save cleaned dataset
df_clean = df[['Comment', 'Rating', 'label']].copy()
df_clean.to_csv(f'{OUTPUT_DIR}/dataset_cleaned.csv', index=False, encoding='utf-8-sig')
print(f"\n[SAVED] {OUTPUT_DIR}/dataset_cleaned.csv")

print("\n" + "=" * 60)
print("EDA COMPLETE! All visualizations saved to:", OUTPUT_DIR)
print("=" * 60)
