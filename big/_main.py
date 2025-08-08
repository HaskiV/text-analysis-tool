#!/usr/bin/env python3
"""
Многоязычный инструмент анализа текста

Этот файл служит в качестве основной библиотеки для проекта.
Точка входа для командной строки находится в `cli.py`.
"""

import logging

# Настраиваем логирование
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("text_analysis.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Пустой файл, так как вся логика была перенесена в другие модули.
# Оставлен для возможного будущего расширения в качестве библиотеки.