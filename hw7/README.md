# HW7: квантизация и дистилляция

- Данные: [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive)
- Бейзлайн и ученик: `Qwen/Qwen3-8B`
- Учитель: `Qwen/Qwen3-32B-AWQ`, 4-битная версия Qwen3-32B (из-за ограничений диска на машине)

## Запуск

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install autoawq==0.2.9 --no-deps
```
