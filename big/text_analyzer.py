import os
import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, SnowballStemmer
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import logging
from tqdm import tqdm
import chardet
import openpyxl
import csv
from concurrent.futures import ProcessPoolExecutor
import spacy
from typing import List, Dict, Tuple, Union, Optional
from .multilingual import MultilingualProcessor

# Настраиваем логирование
logger = logging.getLogger(__name__)

class TextAnalyzer:
    """
    Класс для анализа текста, включая извлечение намерений и частот слов.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Инициализация анализатора текста.
        
        Args:
            config (dict, optional): Конфигурация анализатора
        """
        self.config = config or {}
        self.multilingual_processor = MultilingualProcessor()
        self.vectorizer = TfidfVectorizer()
        self.intent_examples = self.config.get('intents', {})
        self.similarity_threshold = self.config.get('similarity_threshold', 0.6)
        
        # Загружаем необходимые ресурсы NLTK
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
        except Exception as e:
            logger.error(f"Не удалось загрузить ресурсы NLTK: {e}")
    
    def set_intent_examples(self, intent_examples: Dict[str, List[str]]) -> None:
        """
        Установка примеров намерений.
        
        Args:
            intent_examples (dict): Словарь примеров намерений в формате {имя_намерения: [пример1, пример2, ...]}
        """
        self.intent_examples = intent_examples
        logger.info(f"Установлены примеры намерений: {len(intent_examples)} типов")
    
    def process_text(self, text: str, language: Optional[str] = None) -> Dict:
        """
        Обработка текста для извлечения намерений и частот слов.
        
        Args:
            text (str): Входной текст
            language (str, optional): Код языка
            
        Returns:
            dict: Результаты анализа
        """
        if not text:
            return {'intents': [], 'word_frequencies': [], 'language': 'unknown', 'text_length': 0}

        try:
            # Определяем язык, если он не предоставлен
            if language is None or language == 'auto':
                language = self.multilingual_processor.detect_language(text)
            
            # Нормализуем и токенизируем текст
            tokens = self.multilingual_processor.tokenize_words(text, language, remove_stopwords=True)
            
            # Извлекаем частоты слов
            word_frequencies = Counter(tokens)

            # Извлекаем намерения
            intents = self.extract_intents(text, language)

            return {
                'extracted_intents': intents,
                'word_frequencies': dict(word_frequencies),
                'language': language,
                'text_length': len(text)
            }
        except Exception as e:
            logger.error(f"Ошибка при обработке текста: {e}")
            return {
                'extracted_intents': {},
                'word_frequencies': {},
                'language': 'unknown',
                'text_length': len(text)
            }
    
    def extract_intents(self, text: str, language: Optional[str] = None) -> Dict:
        """
        Извлечение намерений из текста.
        
        Args:
            text (str): Входной текст
            language (str, optional): Код языка
            
        Returns:
            list: Список найденных намерений
        """
        if not text or not self.intent_examples:
            return {}

        # Определяем язык, если он не предоставлен
        if language is None or language == 'auto':
            language = self.multilingual_processor.detect_language(text)
            
        extracted_intents = {}
        for intent_name, examples in self.intent_examples.items():
            extracted_intents[intent_name] = []
            for example in examples:
                similarity = self.multilingual_processor.calculate_similarity(text, example, language=language)
                if similarity >= self.similarity_threshold:
                    extracted_intents[intent_name].append({
                        'text': text[:100] + '...' if len(text) > 100 else text,
                        'similarity': similarity
                    })
        
        # Убираем интенты без совпадений
        return {k: v for k, v in extracted_intents.items() if v}
    
    def extract_word_frequencies(self, text: str, language: Optional[str] = None) -> List[Tuple[str, int]]:
        """
        Извлечение частот слов из текста.
        
        Args:
            text (str): Входной текст
            language (str, optional): Код языка
            
        Returns:
            list: Список кортежей (слово, частота)
        """
        if not text:
            return []
            
        # Определяем язык, если он не предоставлен
        if language is None:
            language = self.multilingual_processor.detect_language(text)
            
        # Токенизируем текст
        tokens = self.multilingual_processor.tokenize_words(text, language)
        if not tokens:
            return []
            
        # Подсчитываем частоты
        frequencies = Counter(tokens)
        
        # Сортируем по частоте
        return sorted(frequencies.items(), key=lambda x: x[1], reverse=True)
    
    def analyze_file(self, file_path: str, language: Optional[str] = None) -> Dict:
        """
        Анализ содержимого файла.
        
        Args:
            file_path (str): Путь к файлу
            language (str, optional): Код языка
            
        Returns:
            dict: Результаты анализа
        """
        from .utils import load_file_content

        chunks = load_file_content(file_path)
        if not chunks:
            return {}
            
        # Объединяем все чанки из файла в один текст для анализа
        full_text = " ".join(chunks)

        return self.process_text(full_text, language)
    
    def analyze_directory(self, directory_path: str, language: Optional[str] = None) -> Dict:
        """
        Анализ всех текстовых файлов в директории.
        
        Args:
            directory_path (str): Путь к директории
            language (str, optional): Код языка
            
        Returns:
            dict: Агрегированные результаты анализа
        """
        import os
        
        all_intents = []
        all_word_frequencies = Counter()
        
        for filename in os.listdir(directory_path):
            if filename.endswith('.txt'):
                file_path = os.path.join(directory_path, filename)
                results = self.analyze_file(file_path, language)
                
                all_intents.extend(results['intents'])
                all_word_frequencies.update(dict(results['word_frequencies']))
                
        return {
            'intents': sorted(all_intents, key=lambda x: x['confidence'], reverse=True),
            'word_frequencies': sorted(all_word_frequencies.items(), 
                                    key=lambda x: x[1], reverse=True)
        }


def main():
    """
    Демонстрационная функция для TextAnalyzer.
    """
    print("Демонстрация TextAnalyzer")
    
    # Пример текста для анализа
    sample_text = "I am not satisfied with your service. I want to file a complaint. How can I use this feature?"
    
    # Создаем анализатор
    analyzer = TextAnalyzer(config={'similarity_threshold': 0.5})
    
    # Устанавливаем примеры намерений
    intent_examples = {
        "complaint": [
            "I am not satisfied with your service",
            "This product doesn't work as advertised"
        ],
        "inquiry": [
            "How can I use this feature?",
            "What is the price of this product?"
        ]
    }
    analyzer.set_intent_examples(intent_examples)
    
    # Анализируем текст
    results = analyzer.process_text(sample_text, language='en')
    
    # Выводим результаты
    print("\nРезультаты анализа:")
    print("-" * 20)
    print(f"Язык: {results['language']}")
    print(f"Длина текста: {results['text_length']}")
    
    print("\nЧастота слов (топ-5):")
    top_5_words = sorted(results['word_frequencies'].items(), key=lambda x: x[1], reverse=True)[:5]
    for word, freq in top_5_words:
        print(f"- {word}: {freq}")

    print("\nИзвлеченные намерения:")
    for intent, matches in results['extracted_intents'].items():
        print(f"\nНамерение: {intent}")
        for match in matches:
            print(f"  - Схожесть: {match['similarity']:.2f}")
            print(f"    Текст: {match['text']}")

if __name__ == "__main__":
    # Для запуска этой демонстрации, убедитесь, что у вас установлены
    # все зависимости и загружены модели для spaCy.
    # python -m spacy download en_core_web_sm
    # python -m spacy download ru_core_news_sm
    main()
