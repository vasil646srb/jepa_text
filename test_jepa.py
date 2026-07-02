"""
🧪 Тестирование обученной Text-JEPA модели
7 сложных задач для проверки качества эмбеддингов
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer
import onnxruntime as ort
from pathlib import Path
from collections import defaultdict

# Импорт архитектуры из обучающего скрипта
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import TextJEPAEncoder
from config import Config

# ==========================================
# НАСТРОЙКИ
# ==========================================
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def find_latest_checkpoint(checkpoint_dir="./checkpoints"):
    """Автоматически находит самый свежий чекпоинт в папке."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None
    checkpoints = list(ckpt_dir.glob("*.pt"))
    if not checkpoints:
        return None
    latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
    return str(latest)

MODEL_PATH = "./bge-small-en-v1.5-onnx-Q"
CHECKPOINT_PATH = find_latest_checkpoint()
if CHECKPOINT_PATH is None:
    print("❌ Чекпоинты не найдены!")
    sys.exit(1)
print(f"🎯 Выбран чекпоинт: {CHECKPOINT_PATH}")
DEVICE = torch.device("cpu")

# ==========================================
# ЗАГРУЗКА МОДЕЛЕЙ
# ==========================================
def load_models():
    """Загружает ONNX BGE и обученный JEPA encoder."""
    print("🔄 Загрузка моделей...")
    
    # 1. Загрузка ONNX (BGE embeddings)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    onnx_files = sorted([f for f in os.listdir(MODEL_PATH) if f.endswith('.onnx')])
    ort_session = ort.InferenceSession(
        os.path.join(MODEL_PATH, onnx_files[0]),
        providers=['CPUExecutionProvider']
    )
    expected_inputs = [inp.name for inp in ort_session.get_inputs()]
    
    # 2. Загрузка JEPA encoder
    config = Config()
    encoder = TextJEPAEncoder(
        config.input_dim, config.hidden_dim, config.embed_dim,
        config.num_layers, config.nhead, config.max_seq_len
    ).to(DEVICE)
    
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    encoder.load_state_dict(ckpt['context_encoder_state'])
    encoder.eval()
    
    print(f"✅ ONNX модель: {onnx_files[0]}")
    print(f"✅ JEPA чекпоинт: шаг {ckpt.get('global_step', ckpt.get('step', 'N/A'))}")
    print(f"📐 Размерность эмбеддингов: {config.embed_dim}\n")
    
    return tokenizer, ort_session, expected_inputs, encoder, config


def get_bge_embeddings(texts, tokenizer, ort_session, expected_inputs, max_length=64):
    """Получает BGE эмбеддинги через ONNX."""
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=max_length, return_tensors="np"
    )
    
    ort_inputs = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64)
    }
    
    if "token_type_ids" in expected_inputs:
        if "token_type_ids" in inputs:
            ort_inputs["token_type_ids"] = inputs["token_type_ids"].astype(np.int64)
        else:
            ort_inputs["token_type_ids"] = np.zeros_like(inputs["input_ids"], dtype=np.int64)
    
    outputs = ort_session.run(None, ort_inputs)
    embeddings = torch.tensor(outputs[0], dtype=torch.float32)
    embeddings = F.normalize(embeddings, p=2, dim=-1, eps=1e-9)
    key_padding_mask = torch.tensor(inputs["attention_mask"] == 0, dtype=torch.bool)
    
    return embeddings, key_padding_mask


def get_jepa_embeddings(texts, tokenizer, ort_session, expected_inputs, encoder, config):
    """Получает финальные JEPA эмбеддинги (pooled representation)."""
    with torch.no_grad():
        x, key_padding_mask = get_bge_embeddings(
            texts, tokenizer, ort_session, expected_inputs, config.max_seq_len
        )
        x = x.to(DEVICE)
        key_padding_mask = key_padding_mask.to(DEVICE)
        
        _, pooled_repr = encoder(x, key_padding_mask)
        
        # Нормализуем для cosine similarity
        pooled_repr = F.normalize(pooled_repr, p=2, dim=-1)
    
    return pooled_repr.cpu().numpy()


def cosine_sim(a, b):
    """Cosine similarity между двумя векторами."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)


def print_result(task_name, passed, total, details=""):
    """Красивый вывод результата."""
    status = "✅ PASS" if passed == total else "⚠️  PARTIAL" if passed > 0 else "❌ FAIL"
    pct = (passed / total * 100) if total > 0 else 0
    print(f"\n{status} | {task_name}: {passed}/{total} ({pct:.0f}%)")
    if details:
        print(f"   💡 {details}")


# ==========================================
# ТЕСТ 1: ПАРАФРАЗЫ (Paraphrase Detection)
# ==========================================
def test_paraphrases(encoder, tokenizer, ort_session, expected_inputs, config):
    """
    Модель должна понимать, что разные фразы означают одно и то же.
    Парафразы должны иметь ВЫСОКУЮ схожесть (> 0.7).
    """
    print("=" * 70)
    print("🧪 ТЕСТ 1: ПАРАФРАЗЫ (Paraphrase Detection)")
    print("=" * 70)
    
    paraphrase_pairs = [
        # Научные перефразирования
        ("The cat sat on the mat", "A feline was resting upon the rug"),
        ("Machine learning is transforming industries", 
         "Artificial intelligence is revolutionizing business sectors"),
        
        # Разные стили, один смысл
        ("I'm extremely hungry right now", "I could really use something to eat"),
        ("The project deadline has been extended", 
         "We have more time to finish the project"),
        
        # Сленг vs формальный
        ("That movie was totally awesome!", "The film was exceptionally impressive"),
        ("I gotta go now", "I must depart immediately"),
        
        # Активный vs пассивный залог
        ("The dog chased the cat", "The cat was pursued by the dog"),
        ("Scientists discovered a new species", "A new species was found by researchers"),
    ]
    
    passed = 0
    threshold = 0.70
    
    for sent_a, sent_b in paraphrase_pairs:
        embs = get_jepa_embeddings([sent_a, sent_b], tokenizer, ort_session, 
                                   expected_inputs, encoder, config)
        sim = cosine_sim(embs[0], embs[1])
        status = "✓" if sim >= threshold else "✗"
        
        if sim >= threshold:
            passed += 1
        
        print(f"  {status} sim={sim:.3f}")
        print(f"     A: {sent_a[:60]}...")
        print(f"     B: {sent_b[:60]}...")
    
    print_result("Парафразы", passed, len(paraphrase_pairs),
                 f"Порог схожести: {threshold}")
    return passed, len(paraphrase_pairs)


# ==========================================
# ТЕСТ 2: БЕЛАЯ ВОРОНА (Odd-one-out)
# ==========================================
def test_odd_one_out(encoder, tokenizer, ort_session, expected_inputs, config):
    """
    В списке из 5 тематически близких текстов + 1 чужак.
    Модель должна найти чужака через среднюю схожесть с остальными.
    """
    print("\n" + "=" * 70)
    print("🧪 ТЕСТ 2: БЕЛАЯ ВОРОНА (Odd-one-out)")
    print("=" * 70)
    
    test_cases = [
        {
            "theme": "Фрукты",
            "texts": [
                "Apples are rich in fiber and vitamins",
                "Bananas contain potassium and natural sugars",
                "Oranges are an excellent source of vitamin C",
                "Strawberries are sweet red berries",
                "Grapes can be eaten fresh or made into wine",
                "The stock market crashed yesterday"  # ← чужак
            ],
            "odd_idx": 5
        },
        {
            "theme": "Программирование",
            "texts": [
                "Python is great for data science",
                "JavaScript runs in web browsers",
                "Rust provides memory safety without garbage collection",
                "Go has excellent concurrency support",
                "TypeScript adds static typing to JavaScript",
                "My cat loves to sleep in the sun"  # ← чужак
            ],
            "odd_idx": 5
        },
        {
            "theme": "Погода",
            "texts": [
                "Heavy rain caused flooding in the city",
                "Snow covered the mountains overnight",
                "The hurricane made landfall at dawn",
                "Thunderstorms are expected this afternoon",
                "A cold front is moving from the north",
                "The restaurant serves excellent pasta"  # ← чужак
            ],
            "odd_idx": 5
        },
    ]
    
    passed = 0
    
    for case in test_cases:
        print(f"\n  🎯 Тема: {case['theme']}")
        embs = get_jepa_embeddings(case["texts"], tokenizer, ort_session,
                                   expected_inputs, encoder, config)
        
        # Для каждого текста считаем среднюю схожесть с остальными
        avg_sims = []
        for i in range(len(embs)):
            other_sims = [cosine_sim(embs[i], embs[j]) 
                         for j in range(len(embs)) if i != j]
            avg_sims.append(np.mean(other_sims))
        
        # Чужак должен иметь САМУЮ низкую среднюю схожесть
        predicted_odd = np.argmin(avg_sims)
        is_correct = predicted_odd == case["odd_idx"]
        
        if is_correct:
            passed += 1
        
        status = "✓" if is_correct else "✗"
        print(f"     {status} Предсказан чужак: #{predicted_odd} "
              f"(avg_sim={avg_sims[predicted_odd]:.3f})")
        print(f"     Настоящий чужак: #{case['odd_idx']}")
        
        # Показать топ-3 самых "чужих"
        ranked = sorted(enumerate(avg_sims), key=lambda x: x[1])
        print(f"     Топ-3 самых непохожих: "
              f"{[(i, f'{s:.3f}') for i, s in ranked[:3]]}")
    
    print_result("Белая ворона", passed, len(test_cases),
                 "Чужак = текст с наименьшей средней схожестью с группой")
    return passed, len(test_cases)


# ==========================================
# ТЕСТ 3: УСТОЙЧИВОСТЬ К ШУМУ
# ==========================================
def test_noise_robustness(encoder, tokenizer, ort_session, expected_inputs, config):
    """
    Одно предложение + его искажённые версии (опечатки, удаление слов).
    Модель должна показать высокую схожесть с оригиналом.
    """
    print("\n" + "=" * 70)
    print("🧪 ТЕСТ 3: УСТОЙЧИВОСТЬ К ШУМУ (Noise Robustness)")
    print("=" * 70)
    
    original = "Artificial intelligence will transform healthcare in the next decade"
    
    noisy_versions = [
        ("Опечатки", "Artifical inteligence will transfom healthcare in the next decade"),
        ("Удаление слов", "Artificial intelligence transform healthcare next decade"),
        ("Синонимы", "Machine learning will revolutionize medicine in the coming years"),
        ("Разный регистр", "ARTIFICIAL INTELLIGENCE WILL TRANSFORM HEALTHCARE"),
        ("Перестановка", "Healthcare will be transformed by artificial intelligence"),
        ("Лишние слова", "Well, I think artificial intelligence will definitely transform healthcare"),
    ]
    
    all_texts = [original] + [v[1] for v in noisy_versions]
    embs = get_jepa_embeddings(all_texts, tokenizer, ort_session,
                               expected_inputs, encoder, config)
    
    passed = 0
    threshold = 0.75
    
    for i, (noise_type, text) in enumerate(noisy_versions):
        sim = cosine_sim(embs[0], embs[i + 1])
        status = "✓" if sim >= threshold else "✗"
        
        if sim >= threshold:
            passed += 1
        
        print(f"  {status} [{noise_type:20s}] sim={sim:.3f}")
        print(f"     Original: {original}")
        print(f"     Noisy:    {text}")
    
    print_result("Устойчивость к шуму", passed, len(noisy_versions),
                 f"Порог: {threshold}. Модель должна узнавать смысл сквозь искажения")
    return passed, len(noisy_versions)


# ==========================================
# ТЕСТ 4: АСИММЕТРИЧНЫЙ ПОИСК
# ==========================================
def test_asymmetric_retrieval(encoder, tokenizer, ort_session, expected_inputs, config):
    """
    Короткий запрос vs несколько длинных документов.
    Модель должна найти самый релевантный документ.
    """
    print("\n" + "=" * 70)
    print("🧪 ТЕСТ 4: АСИММЕТРИЧНЫЙ ПОИСК (Asymmetric Retrieval)")
    print("=" * 70)
    
    test_cases = [
        {
            "query": "How to make coffee?",
            "documents": [
                "Coffee is prepared by brewing ground coffee beans with hot water. "
                "Different methods include espresso, French press, and drip brewing.",
                "Tea is made by steeping tea leaves in hot water for several minutes. "
                "Popular varieties include green, black, and herbal teas.",
                "The stock market experienced significant volatility today as investors "
                "reacted to new economic data released by the Federal Reserve.",
            ],
            "relevant_idx": 0
        },
        {
            "query": "Python programming tutorial",
            "documents": [
                "The history of ancient Rome spans over a thousand years, from its "
                "founding in 753 BC to the fall of the Western Roman Empire.",
                "Python is a high-level programming language known for its simple syntax. "
                "Beginners can start with variables, loops, and functions.",
                "Mountain climbing requires extensive preparation, proper equipment, "
                "and physical conditioning to safely reach the summit.",
            ],
            "relevant_idx": 1
        },
        {
            "query": "climate change effects",
            "documents": [
                "Basketball is played by two teams of five players on a rectangular court. "
                "The objective is to shoot the ball through the opponent's hoop.",
                "The restaurant serves authentic Italian cuisine with fresh ingredients "
                "imported directly from various regions of Italy.",
                "Rising global temperatures are causing sea levels to rise, extreme weather "
                "events to become more frequent, and ecosystems to shift dramatically.",
            ],
            "relevant_idx": 2
        },
    ]
    
    passed = 0
    
    for case in test_cases:
        print(f"\n  🔍 Запрос: '{case['query']}'")
        
        all_texts = [case["query"]] + case["documents"]
        embs = get_jepa_embeddings(all_texts, tokenizer, ort_session,
                                   expected_inputs, encoder, config)
        
        query_emb = embs[0]
        doc_embs = embs[1:]
        
        sims = [cosine_sim(query_emb, doc) for doc in doc_embs]
        predicted_relevant = np.argmax(sims)
        is_correct = predicted_relevant == case["relevant_idx"]
        
        if is_correct:
            passed += 1
        
        status = "✓" if is_correct else "✗"
        print(f"     {status} Найден документ #{predicted_relevant} "
              f"(sim={sims[predicted_relevant]:.3f})")
        
        for i, (doc, sim) in enumerate(zip(case["documents"], sims)):
            marker = "→" if i == predicted_relevant else " "
            print(f"     {marker} Doc {i} (sim={sim:.3f}): {doc[:70]}...")
    
    print_result("Асимметричный поиск", passed, len(test_cases),
                 "Query (короткий) vs Documents (длинные)")
    return passed, len(test_cases)


# ==========================================
# ТЕСТ 5: ТОНКИЕ СМЫСЛЫ (Word Sense)
# ==========================================
def test_fine_grained_senses(encoder, tokenizer, ort_session, expected_inputs, config):
    """
    Многозначные слова в разных контекстах.
    Модель должна показать: одинаковый смысл = высокая sim, разный = низкая.
    """
    print("\n" + "=" * 70)
    print("🧪 ТЕСТ 5: ТОНКИЕ СМЫСЛЫ (Word Sense Disambiguation)")
    print("=" * 70)
    
    # Пары: (предложение_A, предложение_B, должны_быть_близки?)
    test_pairs = [
        # "bank" = финансовое учреждение vs берег реки
        ("I deposited money at the bank", 
         "The bank of the river was flooded", False),
        ("I deposited money at the bank",
         "She works at a financial institution", True),
        
        # "bat" = летучая мышь vs бейсбольная бита
        ("The bat flew out of the cave at dusk",
         "He swung the bat and hit a home run", False),
        ("The bat flew out of the cave at dusk",
         "A nocturnal mammal with wings", True),
        
        # "light" = свет vs лёгкий
        ("Turn on the light please",
         "This suitcase is very light", False),
        ("Turn on the light please",
         "The room was bright and sunny", True),
        
        # "play" = играть (в игру) vs играть (на инструменте) vs пьеса
        ("Children play in the park every afternoon",
         "The musician will play the violin tonight", False),
        ("Shakespeare wrote many famous plays",
         "Hamlet is a tragic drama performed on stage", True),
    ]
    
    passed = 0
    
    for sent_a, sent_b, should_be_close in test_pairs:
        embs = get_jepa_embeddings([sent_a, sent_b], tokenizer, ort_session,
                                   expected_inputs, encoder, config)
        sim = cosine_sim(embs[0], embs[1])
        
        if should_be_close:
            # Должны быть близки (sim > 0.65)
            is_correct = sim > 0.65
        else:
            # Должны быть далеки (sim < 0.55)
            is_correct = sim < 0.55
        
        if is_correct:
            passed += 1
        
        expected = "близки" if should_be_close else "далеки"
        status = "✓" if is_correct else "✗"
        
        print(f"  {status} sim={sim:.3f} (ожидается: {expected})")
        print(f"     A: {sent_a}")
        print(f"     B: {sent_b}")
    
    print_result("Тонкие смыслы", passed, len(test_pairs),
                 "Модель должна различать многозначные слова по контексту")
    return passed, len(test_pairs)


# ==========================================
# ТЕСТ 6: КЛАСТЕРИЗАЦИЯ БЕЗ УЧИТЕЛЯ
# ==========================================
def test_unsupervised_clustering(encoder, tokenizer, ort_session, expected_inputs, config):
    """
    18 текстов из 3 разных тем (по 6).
    Модель должна автоматически сгруппировать их через K-Means.
    Считаем чистоту кластеризации (accuracy после best permutation).
    """
    print("\n" + "=" * 70)
    print("🧪 ТЕСТ 6: КЛАСТЕРИЗАЦИЯ БЕЗ УЧИТЕЛЯ (Unsupervised Clustering)")
    print("=" * 70)
    
    texts = [
        # Тема 0: Космос (6 текстов)
        "NASA launched a new satellite into orbit",
        "Mars rovers are exploring the red planet",
        "Black holes have immense gravitational pull",
        "The Milky Way contains billions of stars",
        "Astronauts trained for the space mission",
        "Telescopes observe distant galaxies",
        
        # Тема 1: Кулинария (6 текстов)
        "The chef prepared a delicious pasta dish",
        "Fresh herbs enhance the flavor of any meal",
        "Baking requires precise measurements",
        "Olive oil is a staple in Mediterranean cooking",
        "The restaurant serves authentic sushi",
        "Seasoning meat properly is essential",
        
        # Тема 2: Спорт (6 текстов)
        "The soccer team won the championship",
        "Tennis requires quick reflexes and agility",
        "Marathon runners train for months",
        "The basketball game went into overtime",
        "Swimming is excellent cardiovascular exercise",
        "The Olympic Games bring nations together",
    ]
    
    true_labels = ([0] * 6) + ([1] * 6) + ([2] * 6)
    
    embs = get_jepa_embeddings(texts, tokenizer, ort_session,
                               expected_inputs, encoder, config)
    
    # Простой K-Means (без sklearn, чтобы не добавлять зависимость)
    def simple_kmeans(X, k=3, max_iter=50):
        n = X.shape[0]
        # Инициализация: берём k разных точек
        np.random.seed(42)
        centers = X[np.random.choice(n, k, replace=False)]
        
        labels = np.zeros(n, dtype=int)
        
        for _ in range(max_iter):
            # Присваиваем кластеры
            for i in range(n):
                sims = [cosine_sim(X[i], c) for c in centers]
                labels[i] = np.argmax(sims)
            
            # Обновляем центры
            new_centers = []
            for j in range(k):
                mask = labels == j
                if mask.sum() > 0:
                    center = X[mask].mean(axis=0)
                    center = center / (np.linalg.norm(center) + 1e-9)
                    new_centers.append(center)
                else:
                    new_centers.append(centers[j])
            new_centers = np.array(new_centers)
            
            if np.allclose(centers, new_centers):
                break
            centers = new_centers
        
        return labels
    
    predicted = simple_kmeans(embs, k=3)
    
    # Считаем accuracy через best permutation (3! = 6 вариантов)
    from itertools import permutations
    best_acc = 0
    best_perm = None
    
    for perm in permutations([0, 1, 2]):
        mapped = np.array([perm[p] for p in predicted])
        acc = (mapped == np.array(true_labels)).mean()
        if acc > best_acc:
            best_acc = acc
            best_perm = perm
    
    print(f"\n  🎯 Истинные темы: Космос / Кулинария / Спорт")
    print(f"  📊 Accuracy кластеризации: {best_acc*100:.1f}%")
    print(f"  🔄 Лучшая перестановка: {best_perm}")
    
    # Показываем как распределились тексты
    theme_names = ["🚀 Космос", "🍳 Кулинария", "⚽ Спорт"]
    
    for cluster_id in range(3):
        cluster_texts = [i for i, p in enumerate(predicted) if p == cluster_id]
        true_themes = [true_labels[i] for i in cluster_texts]
        dominant_theme = max(set(true_themes), key=true_themes.count)
        purity = true_themes.count(dominant_theme) / len(true_themes)
        
        print(f"\n  📦 Кластер {cluster_id} (чистота {purity*100:.0f}%, "
              f"доминирует: {theme_names[dominant_theme]}):")
        for i in cluster_texts:
            print(f"     • [{theme_names[true_labels[i]]}] {texts[i][:55]}...")
    
    # Успех если accuracy >= 80%
    passed = 1 if best_acc >= 0.80 else 0
    print_result("Кластеризация", passed, 1,
                 f"Точность: {best_acc*100:.1f}% (порог: 80%)")
    return passed, 1


# ==========================================
# ТЕСТ 7: ИЕРАРХИЯ ПОНЯТИЙ
# ==========================================
def test_hierarchical_similarity(encoder, tokenizer, ort_session, expected_inputs, config):
    """
    Проверяем, выстраивает ли модель иерархию абстракций.
    "животное" должно быть ближе к "собака", чем к "лабрадор ретривер",
    а "собака" должно быть ближе к "лабрадор", чем к "животное".
    """
    print("\n" + "=" * 70)
    print("🧪 ТЕСТ 7: ИЕРАРХИЯ ПОНЯТИЙ (Hierarchical Similarity)")
    print("=" * 70)
    
    hierarchies = [
        {
            "name": "Животные",
            "abstract": "Living organisms in the animal kingdom",
            "middle": "Domestic dogs are loyal companions",
            "specific": "The golden retriever puppy played fetch in the park",
        },
        {
            "name": "Технологии",
            "abstract": "Modern technology shapes our daily lives",
            "middle": "Smartphones have become essential communication devices",
            "specific": "The iPhone 15 features a titanium frame and USB-C port",
        },
        {
            "name": "Еда",
            "abstract": "Food provides essential nutrients for the body",
            "middle": "Italian cuisine is famous for pasta and pizza",
            "specific": "Spaghetti carbonara uses eggs, pecorino, guanciale, and black pepper",
        },
    ]
    
    passed = 0
    
    for h in hierarchies:
        texts = [h["abstract"], h["middle"], h["specific"]]
        embs = get_jepa_embeddings(texts, tokenizer, ort_session,
                                   expected_inputs, encoder, config)
        
        # Считаем pairwise similarities
        sim_am = cosine_sim(embs[0], embs[1])  # abstract-middle
        sim_ms = cosine_sim(embs[1], embs[2])  # middle-specific
        sim_as = cosine_sim(embs[0], embs[2])  # abstract-specific
        
        print(f"\n  🎯 Иерархия: {h['name']}")
        print(f"     sim(abstract, middle)   = {sim_am:.3f}")
        print(f"     sim(middle, specific)   = {sim_ms:.3f}")
        print(f"     sim(abstract, specific) = {sim_as:.3f}")
        
        #middle должен быть "мостом": ближе к обоим, чем они друг к другу
        # То есть: sim_am и sim_ms > sim_as
        is_correct = (sim_am > sim_as) and (sim_ms > sim_as)
        
        if is_correct:
            passed += 1
            print(f"     ✓ Middle уровень служит мостом (как и ожидалось)")
        else:
            print(f"     ✗ Иерархия не выстроена корректно")
    
    print_result("Иерархия понятий", passed, len(hierarchies),
                 "Средний уровень абстракции должен быть мостом между общим и частным")
    return passed, len(hierarchies)


# ==========================================
# ГЛАВНАЯ ФУНКЦИЯ
# ==========================================
def main():
    print("🚀 ТЕСТИРОВАНИЕ ОБУЧЕННОЙ TEXT-JEPA МОДЕЛИ")
    print("=" * 70)
    
    tokenizer, ort_session, expected_inputs, encoder, config = load_models()
    
    results = []
    
    # Запускаем все тесты
    results.append(("1. Парафразы", test_paraphrases(
        encoder, tokenizer, ort_session, expected_inputs, config)))
    results.append(("2. Белая ворона", test_odd_one_out(
        encoder, tokenizer, ort_session, expected_inputs, config)))
    results.append(("3. Устойчивость к шуму", test_noise_robustness(
        encoder, tokenizer, ort_session, expected_inputs, config)))
    results.append(("4. Асимметричный поиск", test_asymmetric_retrieval(
        encoder, tokenizer, ort_session, expected_inputs, config)))
    results.append(("5. Тонкие смыслы", test_fine_grained_senses(
        encoder, tokenizer, ort_session, expected_inputs, config)))
    results.append(("6. Кластеризация", test_unsupervised_clustering(
        encoder, tokenizer, ort_session, expected_inputs, config)))
    results.append(("7. Иерархия понятий", test_hierarchical_similarity(
        encoder, tokenizer, ort_session, expected_inputs, config)))
    
    # Итоговый отчёт
    print("\n\n" + "=" * 70)
    print("📊 ИТОГОВЫЙ ОТЧЁТ")
    print("=" * 70)
    
    total_passed = 0
    total_cases = 0
    
    print(f"\n{'Тест':<30} {'Пройдено':<15} {'Процент':<10}")
    print("-" * 55)
    
    for name, (passed, cases) in results:
        pct = (passed / cases * 100) if cases > 0 else 0
        total_passed += passed
        total_cases += cases
        print(f"{name:<30} {passed:>6}/{cases:<8} {pct:>6.0f}%")
    
    total_pct = (total_passed / total_cases * 100) if total_cases > 0 else 0
    print("-" * 55)
    print(f"{'ВСЕГО':<30} {total_passed:>6}/{total_cases:<8} {total_pct:>6.0f}%")
    
    # Вердикт
    print("\n" + "=" * 70)
    if total_pct >= 85:
        print("🏆 ОТЛИЧНО! Модель демонстрирует выдающееся понимание языка")
    elif total_pct >= 70:
        print("✅ ХОРОШО! Модель успешно решает большинство задач")
    elif total_pct >= 50:
        print("⚠️  УДОВЛЕТВОРИТЕЛЬНО. Есть потенциал для улучшения")
    else:
        print("❌ ТРЕБУЕТСЯ ДОПОЛНИТЕЛЬНОЕ ОБУЧЕНИЕ или больше данных")
    print("=" * 70)


if __name__ == "__main__":
    main()
