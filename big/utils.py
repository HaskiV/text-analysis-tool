import os
import logging
import pandas as pd

logger = logging.getLogger(__name__)

def load_file_content(file_path):
    """
    Загрузка содержимого файла в зависимости от его расширения.

    Args:
        file_path (str): Путь к файлу

    Returns:
        list: Список текстовых чанков из файла
    """
    # Преобразуем путь к стандартному формату для OS
    file_path = os.path.normpath(file_path)
    # Получаем абсолютный путь
    abs_path = os.path.abspath(file_path)

    logger.info(f"Попытка доступа к файлу: {abs_path}")

    if not os.path.exists(abs_path):
        logger.error(f"Файл не найден: {file_path} (абсолютный путь: {abs_path})")
        return []

    file_ext = os.path.splitext(file_path)[1].lower()

    try:
        if file_ext in ['.txt', '.md']:
            with open(file_path, 'r', encoding='utf-8') as f:
                return [f.read()]

        elif file_ext == '.csv':
            df = pd.read_csv(file_path)
            # Объединяем все текстовые колонки
            return [' '.join(df[col].astype(str)) for col in df.columns if df[col].dtype == 'object']

        elif file_ext == '.xlsx':
            # Читаем все листы
            xlsx = pd.ExcelFile(file_path, engine='openpyxl')
            text_chunks = []

            for sheet_name in xlsx.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl')
                # Объединяем все текстовые колонки
                text_chunks.extend([' '.join(df[col].astype(str)) for col in df.columns if df[col].dtype == 'object'])

            return text_chunks

        else:
            logger.warning(f"Неподдерживаемый формат файла: {file_ext}")
            return []

    except Exception as e:
        logger.error(f"Ошибка загрузки файла {file_path}: {str(e)}")
        return []
