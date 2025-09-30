import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time
from torch.utils.data import Dataset, DataLoader

# Для воспроизводимости
torch.manual_seed(42)

# Создаем небольшой синтетический набор данных для перевода
# Английский -> Французский
data = [
    ("i am late", "je suis en retard"),
    ("he is tall", "il est grand"),
    ("she is smart", "elle est intelligente"),
    ("we are happy", "nous sommes heureux"),
    ("they are here", "ils sont ici"),
    ("the cat sits", "le chat est assis"),
    ("a dog barks", "un chien aboie"),
    ("the sun shines", "le soleil brille"),
    ("i love you", "je t aime"),
    ("open the door", "ouvre la porte")
]

# Параметры
SRC_VOCAB_SIZE = 50  # Размер словаря исходного языка (англ.)
TGT_VOCAB_SIZE = 50  # Размер словаря целевого языка (фр.)
EMBEDDING_DIM = 64   # Размерность эмбеддингов
HIDDEN_DIM = 128     # Размерность скрытого состояния
NUM_EPOCHS = 50      # Количество эпох
BATCH_SIZE = 2       # Размер батча (очень маленький из-за крошечного датасета)

# Создаем словари
src_word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2}
tgt_word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2}

# Заполняем словари словами из нашего набора данных
for src, tgt in data:
    for word in src.split():
        if word not in src_word2idx:
            src_word2idx[word] = len(src_word2idx)
    for word in tgt.split():
        if word not in tgt_word2idx:
            tgt_word2idx[word] = len(tgt_word2idx)

src_idx2word = {v: k for k, v in src_word2idx.items()}
tgt_idx2word = {v: k for k, v in tgt_word2idx.items()}

# Функция для преобразования предложения в тензор индексов
def sentence_to_tensor(sentence, word2idx, is_target=False):
    tokens = sentence.split()
    # Добавляем <SOS> и <EOS> для целевых последовательностей
    if is_target:
        tokens = ['<SOS>'] + tokens + ['<EOS>']
    indices = [word2idx[word] for word in tokens]
    return torch.tensor(indices, dtype=torch.long)

# Создаем тензоры для данных
src_tensors = []
tgt_tensors = []
for src_sent, tgt_sent in data:
    src_tensors.append(sentence_to_tensor(src_sent, src_word2idx))
    tgt_tensors.append(sentence_to_tensor(tgt_sent, tgt_word2idx, is_target=True))

# Далее нам понадобится DataLoader с коллатной функцией для паддинга
def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    # Паддинг до максимальной длины в батче
    src_padded = nn.utils.rnn.pad_sequence(src_batch, padding_value=src_word2idx["<PAD>"])
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_batch, padding_value=tgt_word2idx["<PAD>"])
    return src_padded, tgt_padded

# Создаем Dataset и DataLoader
class TranslationDataset(Dataset):
    def __init__(self, src_tensors, tgt_tensors):
        self.src_tensors = src_tensors
        self.tgt_tensors = tgt_tensors
        
    def __len__(self):
        return len(self.src_tensors)
    
    def __getitem__(self, idx):
        return self.src_tensors[idx], self.tgt_tensors[idx]

dataset = TranslationDataset(src_tensors, tgt_tensors)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)


class SimpleTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, embed_dim, nhead, num_layers):
        super(SimpleTransformer, self).__init__()
        self.embed_dim = embed_dim
        
        # Эмбеддинги для исходного и целевого языков
        self.src_embedding = nn.Embedding(src_vocab_size, embed_dim)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embed_dim)
        
        # Позиционное кодирование (упрощенное, learnable)
        self.pos_encoding = nn.Embedding(100, embed_dim) # Максимальная длина 100
        
        # Собственно Transformer
        self.transformer = nn.Transformer(
            d_model=embed_dim,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=False # Для совместимости с нашими данными
        )
        
        # Финальный линейный слой
        self.fc_out = nn.Linear(embed_dim, tgt_vocab_size)
        
    def forward(self, src, tgt):
        # src: (src_seq_len, batch_size)
        # tgt: (tgt_seq_len, batch_size)
        
        # Создаем маски
        src_seq_len, batch_size = src.shape
        tgt_seq_len, _ = tgt.shape
        
        # Маска для исходной последовательности (pad masking)
        src_padding_mask = (src == 0).transpose(0, 1) # (batch_size, src_seq_len)
        
        # Маска для целевой последовательности (no-peek mask)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len)
        
        # Эмбеддинг + позиционное кодирование для исходной последовательности
        src_positions = torch.arange(src_seq_len).unsqueeze(1).expand(-1, batch_size).to(src.device)
        src_embedded = self.src_embedding(src) * np.sqrt(self.embed_dim) + self.pos_encoding(src_positions)
        
        # Эмбеддинг + позиционное кодирование для целевой последовательности
        tgt_positions = torch.arange(tgt_seq_len).unsqueeze(1).expand(-1, batch_size).to(tgt.device)
        tgt_embedded = self.tgt_embedding(tgt) * np.sqrt(self.embed_dim) + self.pos_encoding(tgt_positions)
        
        # Прямой проход через Transformer
        transformer_out = self.transformer(
            src_embedded, 
            tgt_embedded,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=(tgt == 0).transpose(0, 1),
            memory_key_padding_mask=src_padding_mask
        )
        
        # Финальный линейный слой
        output = self.fc_out(transformer_out)
        
        return output

# Инициализация Transformer модели
model_transformer = SimpleTransformer(
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    embed_dim=EMBEDDING_DIM,
    nhead=8,  # 8 голов внимания
    num_layers=3  # 3 слоя в энкодере и декодере
)

optimizer_transformer = optim.Adam(model_transformer.parameters(), lr=0.001)