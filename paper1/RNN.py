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

class EncoderRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super(EncoderRNN, self).__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=False) # batch_first=False для совместимости

    def forward(self, x, hidden=None):
        # x: (seq_len, batch_size)
        embedded = self.embedding(x) # (seq_len, batch_size, embed_dim)
        output, (hidden, cell) = self.lstm(embedded, hidden)
        return output, (hidden, cell)

class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super(DecoderRNN, self).__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=False)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden):
        # x: (1, batch_size) - один токен за раз
        embedded = self.embedding(x) # (1, batch_size, embed_dim)
        output, (hidden, cell) = self.lstm(embedded, hidden)
        prediction = self.fc_out(output.squeeze(0))
        return prediction, (hidden, cell)

class Seq2SeqRNN(nn.Module):
    def __init__(self, encoder, decoder):
        super(Seq2SeqRNN, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        # src: (src_seq_len, batch_size)
        # tgt: (tgt_seq_len, batch_size)
        batch_size = tgt.shape[1]
        tgt_len = tgt.shape[0]
        tgt_vocab_size = self.decoder.fc_out.out_features
        
        # Тензор для хранения выходов декодера
        outputs = torch.zeros(tgt_len, batch_size, tgt_vocab_size)
        
        # Прямой проход через энкодер
        _, (hidden, cell) = self.encoder(src)
        
        # Первый вход для декодера - <SOS> токен
        decoder_input = tgt[0, :].unsqueeze(0) # (1, batch_size)
        
        for t in range(1, tgt_len):
            output, (hidden, cell) = self.decoder(decoder_input, (hidden, cell))
            outputs[t] = output
            # Teacher Forcing: с вероятностью teacher_forcing_ratio используем правильный следующий токен
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)
            decoder_input = tgt[t].unsqueeze(0) if teacher_force else top1.unsqueeze(0)
        
        return outputs

# Инициализация моделей
encoder_rnn = EncoderRNN(SRC_VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM)
decoder_rnn = DecoderRNN(TGT_VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM)
model_rnn = Seq2SeqRNN(encoder_rnn, decoder_rnn)

# Функция потерь и оптимизатор
criterion = nn.CrossEntropyLoss(ignore_index=tgt_word2idx["<PAD>"])
optimizer_rnn = optim.Adam(model_rnn.parameters())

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

def train_model(model, optimizer, model_name, num_epochs=NUM_EPOCHS):
    print(f"\n=== Обучение {model_name} ===")
    model.train()
    start_time = time.time()
    
    for epoch in range(num_epochs):
        total_loss = 0
        for src, tgt in dataloader:
            # Для Transformer: вход декодера - это tgt без последнего токена
            if model_name == "Transformer":
                tgt_input = tgt[:-1, :]
                tgt_expected = tgt[1:, :]
            else: # Для RNN
                tgt_input = tgt
                tgt_expected = tgt
            
            optimizer.zero_grad()
            
            if model_name == "Transformer":
                output = model(src, tgt_input)
            else:
                output = model(src, tgt_input)
            
            # output: (seq_len, batch_size, vocab_size)
            # Переформатируем для функции потерь
            loss = criterion(output.reshape(-1, output.shape[2]), tgt_expected.reshape(-1))
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f'Эпоха [{epoch+1}/{num_epochs}], Потеря: {total_loss/len(dataloader):.4f}')
    
    training_time = time.time() - start_time
    print(f"Время обучения {model_name}: {training_time:.2f} секунд")
    return training_time

# Обучаем RNN модель
rnn_time = train_model(model_rnn, optimizer_rnn, "RNN")

# Обучаем Transformer модель
transformer_time = train_model(model_transformer, optimizer_transformer, "Transformer")

def translate_sentence(sentence, model, model_name):
    model.eval()
    with torch.no_grad():
        src_tensor = sentence_to_tensor(sentence, src_word2idx).unsqueeze(1) # (seq_len, 1)
        
        if model_name == "RNN":
            # Для RNN: итеративное предсказание
            _, (hidden, cell) = model.encoder(src_tensor)
            decoder_input = torch.tensor([[tgt_word2idx["<SOS>"]]]) # (1, 1)
            
            translated_words = []
            for _ in range(20): # Максимальная длина
                output, (hidden, cell) = model.decoder(decoder_input, (hidden, cell))
                predicted_idx = output.argmax(1).item()
                
                if predicted_idx == tgt_word2idx["<EOS>"]:
                    break
                    
                translated_words.append(tgt_idx2word[predicted_idx])
                decoder_input = torch.tensor([[predicted_idx]])
            
            return " ".join(translated_words)
        
        else: # Transformer
            # Для Transformer: прямое предсказание всей последовательности
            tgt_input = torch.tensor([[tgt_word2idx["<SOS>"]]]) # (1, 1)
            
            for _ in range(20):
                output = model(src_tensor, tgt_input)
                next_token = output.argmax(2)[-1:, :]
                tgt_input = torch.cat([tgt_input, next_token], dim=0)
                
                if next_token.item() == tgt_word2idx["<EOS>"]:
                    break
            
            # Конвертируем индексы в слова
            translated_words = []
            for idx in tgt_input[1:, 0].tolist(): # Пропускаем <SOS>
                if idx == tgt_word2idx["<EOS>"]:
                    break
                translated_words.append(tgt_idx2word[idx])
            
            return " ".join(translated_words)

# Тестируем на примерах
test_sentences = ["i am late", "he is tall", "the cat sits"]

print("\n=== Сравнение результатов ===")
for sent in test_sentences:
    rnn_translation = translate_sentence(sent, model_rnn, "RNN")
    transformer_translation = translate_sentence(sent, model_transformer, "Transformer")
    
    print(f"Исходное: '{sent}'")
    print(f"RNN: '{rnn_translation}'")
    print(f"Transformer: '{transformer_translation}'")
    print("---")

print(f"\n=== Сравнение времени обучения ===")
print(f"RNN: {rnn_time:.2f} секунд")
print(f"Transformer: {transformer_time:.2f} секунд")

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

def calculate_bleu(reference, candidate):
    """
    Calculate BLEU score for a single sentence pair
    """
    # Токенизируем предложения
    ref_tokens = [reference.split()]
    cand_tokens = candidate.split()
    
    # Используем smoothing function для избежания нулевых оценок
    smoothie = SmoothingFunction().method4
    return sentence_bleu(ref_tokens, cand_tokens, smoothing_function=smoothie)

def evaluate_models_bleu(models, test_data):
    """
    Оценка моделей с помощью BLEU score
    """
    results = {}
    
    for model_name, model in models.items():
        print(f"\n=== Оценка {model_name} с помощью BLEU ===")
        total_bleu = 0
        num_samples = 0
        
        for src_sent, true_tgt in test_data:
            # Убираем служебные токены для сравнения
            clean_true = true_tgt.replace('<SOS>', '').replace('<EOS>', '').strip()
            
            # Получаем перевод от модели
            if model_name == "RNN":
                predicted = translate_sentence(src_sent, model, "RNN")
            else:
                predicted = translate_sentence(src_sent, model, "Transformer")
            
            # Вычисляем BLEU score
            bleu_score = calculate_bleu(clean_true, predicted)
            total_bleu += bleu_score
            num_samples += 1
            
            print(f"Исходное: '{src_sent}'")
            print(f"Ожидаемый: '{clean_true}'")
            print(f"Полученный: '{predicted}'")
            print(f"BLEU: {bleu_score:.4f}")
            print("---")
        
        avg_bleu = total_bleu / num_samples
        results[model_name] = avg_bleu
        print(f"Средний BLEU score для {model_name}: {avg_bleu:.4f}")
    
    return results

from collections import Counter

def calculate_word_accuracy(reference, candidate):
    """
    Вычисление точности на уровне слов
    """
    ref_words = reference.split()
    cand_words = candidate.split()
    
    # Выравнивание последовательностей для сравнения
    correct = 0
    total = len(ref_words)
    
    for i in range(min(len(ref_words), len(cand_words))):
        if ref_words[i] == cand_words[i]:
            correct += 1
    
    return correct / total if total > 0 else 0

def calculate_exact_match(reference, candidate):
    """
    Exact Match - полное совпадение предложений
    """
    return 1 if reference == candidate else 0

def comprehensive_evaluation(models, test_data):
    """
    Комплексная оценка моделей
    """
    metrics = {
        'BLEU': [],
        'Word_Accuracy': [],
        'Exact_Match': [],
        'Length_Ratio': []
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n=== Комплексная оценка {model_name} ===")
        
        model_metrics = {key: [] for key in metrics.keys()}
        
        for src_sent, true_tgt in test_data:
            # Чистый эталонный перевод
            clean_true = true_tgt.replace('<SOS>', '').replace('<EOS>', '').strip()
            
            # Предсказание модели
            if model_name == "RNN":
                predicted = translate_sentence(src_sent, model, "RNN")
            else:
                predicted = translate_sentence(src_sent, model, "Transformer")
            
            # Вычисляем все метрики
            bleu = calculate_bleu(clean_true, predicted)
            word_acc = calculate_word_accuracy(clean_true, predicted)
            exact_match = calculate_exact_match(clean_true, predicted)
            length_ratio = len(predicted.split()) / len(clean_true.split()) if len(clean_true.split()) > 0 else 0
            
            model_metrics['BLEU'].append(bleu)
            model_metrics['Word_Accuracy'].append(word_acc)
            model_metrics['Exact_Match'].append(exact_match)
            model_metrics['Length_Ratio'].append(length_ratio)
            
            print(f"Исходное: '{src_sent}'")
            print(f"Ожидаемый: '{clean_true}'")
            print(f"Полученный: '{predicted}'")
            print(f"BLEU: {bleu:.4f}, Word Accuracy: {word_acc:.4f}, Exact Match: {exact_match}")
            print("---")
        
        # Вычисляем средние значения метрик
        results[model_name] = {
            'avg_BLEU': np.mean(model_metrics['BLEU']),
            'avg_Word_Accuracy': np.mean(model_metrics['Word_Accuracy']),
            'avg_Exact_Match': np.mean(model_metrics['Exact_Match']),
            'std_BLEU': np.std(model_metrics['BLEU']),
            'std_Word_Accuracy': np.std(model_metrics['Word_Accuracy']),
            'length_ratio_mean': np.mean(model_metrics['Length_Ratio']),
            'length_ratio_std': np.std(model_metrics['Length_Ratio'])
        }
    
    return results

import matplotlib.pyplot as plt
import pandas as pd

def plot_comparison_results(results):
    """
    Визуализация сравнения моделей
    """
    models = list(results.keys())
    metrics = ['avg_BLEU', 'avg_Word_Accuracy', 'avg_Exact_Match']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, metric in enumerate(metrics):
        values = [results[model][metric] for model in models]
        axes[i].bar(models, values, color=['skyblue', 'lightcoral'])
        axes[i].set_title(f'Сравнение {metric}')
        axes[i].set_ylabel(metric)
        
        # Добавляем значения на столбцы
        for j, v in enumerate(values):
            axes[i].text(j, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def create_comparison_table(results):
    """
    Создание таблицы сравнения
    """
    comparison_data = []
    for model_name, metrics in results.items():
        row = {
            'Model': model_name,
            'BLEU Score': f"{metrics['avg_BLEU']:.4f} ± {metrics['std_BLEU']:.4f}",
            'Word Accuracy': f"{metrics['avg_Word_Accuracy']:.4f} ± {metrics['std_Word_Accuracy']:.4f}",
            'Exact Match Rate': f"{metrics['avg_Exact_Match']:.4f}",
            'Length Ratio': f"{metrics['length_ratio_mean']:.4f} ± {metrics['length_ratio_std']:.4f}"
        }
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)

# Подготовка тестовых данных
test_data = [
    ("i am late", "je suis en retard"),
    ("he is tall", "il est grand"), 
    ("she is smart", "elle est intelligente"),
    ("we are happy", "nous sommes heureux"),
    ("they are here", "ils sont ici")
]

# Словарь моделей для оценки
models_to_evaluate = {
    "RNN": model_rnn,
    "Transformer": model_transformer
}

# Запуск комплексной оценки
print("Начинаем оценку качества моделей...")

# 1. Оценка BLEU score
bleu_results = evaluate_models_bleu(models_to_evaluate, test_data)

# 2. Комплексная оценка
comprehensive_results = comprehensive_evaluation(models_to_evaluate, test_data)

# 3. Визуализация результатов
plot_comparison_results(comprehensive_results)

# 4. Создание таблицы сравнения
comparison_table = create_comparison_table(comprehensive_results)
print("\n=== ИТОГОВОЕ СРАВНЕНИЕ ===")
print(comparison_table)

# 5. Сравнение времени обучения
print(f"\n=== СРАВНЕНИЕ ВРЕМЕНИ ОБУЧЕНИЯ ===")
print(f"RNN: {rnn_time:.2f} секунд")
print(f"Transformer: {transformer_time:.2f} секунд")
print(f"Отношение скорости: {rnn_time/transformer_time:.2f}x")

def calculate_perplexity(model, test_loader, model_name):
    """
    Вычисление перплексии (мера уверенности модели)
    """
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for src, tgt in test_loader:
            if model_name == "Transformer":
                tgt_input = tgt[:-1, :]
                tgt_expected = tgt[1:, :]
                output = model(src, tgt_input)
            else:
                tgt_input = tgt
                tgt_expected = tgt
                output = model(src, tgt_input)
            
            loss = criterion(output.reshape(-1, output.shape[2]), tgt_expected.reshape(-1))
            total_loss += loss.item() * len(tgt_expected.reshape(-1))
            total_tokens += len(tgt_expected.reshape(-1))
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    return perplexity

# Вычисление перплексии
print("\n=== ВЫЧИСЛЕНИЕ ПЕРПЛЕКСИИ ===")
for model_name, model in models_to_evaluate.items():
    perplexity = calculate_perplexity(model, dataloader, model_name)
    print(f"Перплексия {model_name}: {perplexity:.4f}")