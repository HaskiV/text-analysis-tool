import argparse
import logging
import os
import sys
import json
import time
from concurrent.futures import ProcessPoolExecutor

from .config_loader import ConfigLoader, create_default_config
from .text_analyzer import TextAnalyzer
from .visualization import ResultVisualizer
from .utils import load_file_content

logger = logging.getLogger(__name__)


def merge_results(results_list):
    """
    Объединение результатов из нескольких чанков.
    """
    logger.info("Объединение результатов из всех чанков")

    merged = {
        'word_frequencies': {},
        'extracted_intents': {},
        'languages': {},
        'total_text_length': 0
    }

    for results in results_list:
        for word, freq in results['word_frequencies'].items():
            merged['word_frequencies'][word] = merged['word_frequencies'].get(word, 0) + freq

        for intent, matches in results['extracted_intents'].items():
            if intent not in merged['extracted_intents']:
                merged['extracted_intents'][intent] = []
            merged['extracted_intents'][intent].extend(matches)

        lang = results['language']
        merged['languages'][lang] = merged['languages'].get(lang, 0) + 1

        merged['total_text_length'] += results['text_length']

    merged['word_frequencies'] = sorted(
        merged['word_frequencies'].items(),
        key=lambda x: x[1],
        reverse=True
    )

    return merged

def parse_arguments():
    """Разбор аргументов командной строки."""
    parser = argparse.ArgumentParser(description="Многоязычный инструмент анализа текста")

    parser.add_argument("--config", "-c", type=str, default="config.yml",
                        help="Путь к файлу конфигурации (YAML или JSON)")

    parser.add_argument("--files", "-f", type=str, nargs="+",
                        help="Файлы для анализа (переопределяет список файлов из конфига)")

    parser.add_argument("--output-dir", "-o", type=str,
                        help="Директория для результатов (переопределяет конфиг)")

    parser.add_argument("--create-config", action="store_true",
                        help="Создать файл конфигурации по умолчанию и выйти")

    parser.add_argument("--chunk-size", type=int,
                        help="Размер чанков текста для обработки (переопределяет конфиг)")

    parser.add_argument("--workers", "-w", type=int,
                        help="Количество рабочих процессов (переопределяет конфиг)")

    parser.add_argument("--language", "-l", type=str, choices=["auto", "en", "ru"],
                        help="Принудительная обработка на определенном языке (переопределяет конфиг)")

    return parser.parse_args()

def main():
    """Основная функция для запуска инструмента анализа текста."""
    start_time = time.time()

    # Настраиваем логирование
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("text_analysis.log"),
            logging.StreamHandler()
        ]
    )

    # Разбираем аргументы командной строки
    args = parse_arguments()

    # Создаем конфиг по умолчанию, если запрошено
    if args.create_config:
        create_default_config(args.config)
        logger.info(f"Конфигурация по умолчанию создана в: {args.config}")
        return

    # Загружаем конфигурацию
    try:
        config = ConfigLoader.load_config(args.config)
        logger.info(f"Конфигурация загружена из {args.config}")
    except Exception as e:
        logger.error(f"Ошибка загрузки конфигурации: {str(e)}")
        return

    # Получаем настройки анализа
    settings = ConfigLoader.get_analysis_settings(config)

    # Переопределяем настройки аргументами командной строки, если они предоставлены
    if args.output_dir:
        settings['output_dir'] = args.output_dir
    if args.chunk_size:
        settings['chunk_size'] = args.chunk_size
    if args.workers:
        settings['num_workers'] = args.workers
    if args.language:
        settings['language'] = args.language

    # Создаем директорию для результатов, если она не существует
    if not os.path.exists(settings['output_dir']):
        os.makedirs(settings['output_dir'])

    # Инициализируем анализатор текста
    analyzer = TextAnalyzer()

    # Загружаем примеры намерений из конфига
    intent_examples = ConfigLoader.get_intent_examples(config)
    if intent_examples:
        logger.info(f"Загружено {len(intent_examples)} примеров намерений")
        analyzer.set_intent_examples(intent_examples)
    else:
        logger.warning("Не найдены примеры намерений в конфигурации")

    # Получаем файлы для обработки
    files_to_process = []
    if args.files:
        files_to_process = args.files
    elif 'files' in config:
        files_to_process = config['files']

    if not files_to_process:
        logger.error("Не указаны файлы для обработки")
        return

    # Загружаем содержимое всех файлов
    all_text_chunks = []
    for file_path in files_to_process:
        chunks = load_file_content(file_path)
        all_text_chunks.extend(chunks)

    if not all_text_chunks:
        logger.error("Не удалось загрузить текстовое содержимое из файлов")
        return

    logger.info(f"Загружено {len(all_text_chunks)} текстовых чанков из {len(files_to_process)} файлов")

    # Разбиваем большие чанки на меньшие на основе chunk_size
    processed_chunks = []
    for chunk in all_text_chunks:
        if len(chunk) > settings['chunk_size']:
            words = chunk.split()
            for i in range(0, len(words), settings['chunk_size']):
                end = min(i + settings['chunk_size'], len(words))
                processed_chunks.append(' '.join(words[i:end]))
        else:
            processed_chunks.append(chunk)

    logger.info(f"Обработка {len(processed_chunks)} чанков с {settings['num_workers']} рабочими процессами")

    # Обрабатываем чанки параллельно
    results_list = []
    # Поскольку логика теперь в TextAnalyzer, мы можем вызывать ее напрямую.
    # Параллельная обработка может быть добавлена обратно в TextAnalyzer, если потребуется.
    for chunk in processed_chunks:
        try:
            result = analyzer.process_text(chunk, language=settings['language'])
            results_list.append(result)
        except Exception as e:
            logger.error(f"Ошибка обработки чанка: {str(e)}")

    # Объединяем результаты из всех чанков
    merged_results = merge_results(results_list)

    # Инициализируем визуализатор
    visualizer = ResultVisualizer(output_dir=settings['output_dir'])

    # Создаем визуализации
    image_paths = {}
    image_paths['wordcloud'] = visualizer.create_word_cloud(dict(merged_results['word_frequencies'][:100]))
    image_paths['barchart'] = visualizer.create_bar_chart(
        merged_results['word_frequencies'][:20],
        "Слово",
        "Частота",
        "Топ-20 самых частых слов"
    )

    if merged_results['extracted_intents']:
        image_paths['distribution'] = visualizer.create_intent_distribution_chart(merged_results['extracted_intents'])
        image_paths['heatmap'] = visualizer.create_intent_similarity_heatmap(merged_results['extracted_intents'])

    # Создаем HTML-отчет
    report_path = visualizer.create_html_report(merged_results, image_paths, analyzer)

    # Сохраняем результаты в JSON
    results_path = os.path.join(settings['output_dir'], 'analysis_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        serializable_results = {
            'word_frequencies': dict(merged_results['word_frequencies']),
            'languages': merged_results['languages'],
            'total_text_length': merged_results['total_text_length'],
            'extracted_intents': {
                intent: [
                    {'text': match['text'], 'similarity': match['similarity']}
                    for match in matches
                ]
                for intent, matches in merged_results['extracted_intents'].items()
            }
        }
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)

    elapsed_time = time.time() - start_time
    logger.info(f"Анализ завершен за {elapsed_time:.2f} секунд")
    logger.info(f"Результаты сохранены в {settings['output_dir']}")
    logger.info(f"HTML-отчет доступен по адресу: {report_path}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"Необработанное исключение: {str(e)}")
        sys.exit(1)
