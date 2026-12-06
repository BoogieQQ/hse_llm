# Домашняя работа по мультимодальным моделям

Скопируйте папку `vlm_homework_23_11_26` целиком на Linux-девбокс с NVIDIA GPU. Откройте терминал в этой папке. На edu-01 доступны Python 3.12, `uv` и две A100. Выберите выделенную вам GPU. Первичная установка скачивает библиотеки с PyPI и индекса PyTorch.

```bash
python3.12 -m venv .venv
UV_LOCK_TIMEOUT=1800 ~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m ipykernel install --user --name vlm-homework-23-11 --display-name "VLM homework"
```

Откройте `02_Домашняя_работа.ipynb` и выберите ядро **VLM homework**. По ходу выполнения заполните ответы и три блока кода. В `materials/` лежат модель и 600 пар «изображение — анекдот». В конце можно ввести URL своей картинки.

Если на другом девбоксе нет `uv`, установите те же зависимости командой `.venv/bin/python -m pip install -r requirements.txt`.

В VS Code при работе под общим пользователем выберите в меню ядер Python-интерпретатор `.venv/bin/python` именно из своей папки. Команда `ipykernel install` нужна, если вы выбираете ядро по имени в Jupyter.
