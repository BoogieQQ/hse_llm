# Анекдот по картинке

600 изображений с вымышленными анекдотами на русском языке. Для обучения используйте train.json (540 пар), для проверки — test.json (60 пар). Первые 360 обучающих и 40 тестовых записей сохранены из версии на 400 примеров. У каждой записи есть id, путь image к JPEG и эталонный joke. У 200 новых записей также указаны category и subject — человек или персонаж, которому посвящена история. Эти поля помогают выбирать примеры для разбора. При генерации модели передаются только изображение и общая инструкция.

Новые примеры: 60 с реальными людьми, 55 с героями мультфильмов, 52 с героями игрового кино и сериалов, 33 с героями аниме. Внешние кадры из демонстрации в ноутбуке отложены отдельно. Некоторые люди из демонстрации встречаются на других фотографиях в обучении. Все реплики сочинены для задания.

## Изображения и тексты

Основной источник изображений — [русский корпус text_meme](https://huggingface.co/datasets/d0rj/text_meme/tree/b28119df2d1d11f6a21ac7172d3c6ebbf91c97c4), создатели указывают Apache-2.0 для корпуса. Числовые id этих строк совпадают с исходными. Встречаются фотографии, иллюстрации, кадры сериалов, монтажи и мемы. Часть исходных подписей обрезана, на ряде кадров сохраняются реплики и надписи. Анекдоты написаны для изображений с помощью языковых моделей. Для новых примеров имена сверяли с изображениями и описаниями, развязки вычитывали.

Дополнительные кадры взяты из официальных галерей Studio Ghibli, архива фотографий Белого дома и коллекции NASA. Ниже указаны источники конкретных изображений; сохранённые JPEG уменьшены для занятия. Условия использования кадров Studio Ghibli приведены в галереях каждого фильма.

- 20004 · Studio Ghibli · chihiro · [страница источника](https://www.ghibli.jp/works/chihiro/) · [кадр](https://www.ghibli.jp/gallery/chihiro019.jpg)
- 20006 · Studio Ghibli · chihiro · [страница источника](https://www.ghibli.jp/works/chihiro/) · [кадр](https://www.ghibli.jp/gallery/chihiro027.jpg)
- 20007 · Studio Ghibli · chihiro · [страница источника](https://www.ghibli.jp/works/chihiro/) · [кадр](https://www.ghibli.jp/gallery/chihiro031.jpg)
- 20008 · Studio Ghibli · chihiro · [страница источника](https://www.ghibli.jp/works/chihiro/) · [кадр](https://www.ghibli.jp/gallery/chihiro035.jpg)
- 20100 · Studio Ghibli · majo · [страница источника](https://www.ghibli.jp/works/majo/) · [кадр](https://www.ghibli.jp/gallery/majo003.jpg)
- 20102 · Studio Ghibli · majo · [страница источника](https://www.ghibli.jp/works/majo/) · [кадр](https://www.ghibli.jp/gallery/majo011.jpg)
- 20103 · Studio Ghibli · majo · [страница источника](https://www.ghibli.jp/works/majo/) · [кадр](https://www.ghibli.jp/gallery/majo015.jpg)
- 20104 · Studio Ghibli · majo · [страница источника](https://www.ghibli.jp/works/majo/) · [кадр](https://www.ghibli.jp/gallery/majo019.jpg)
- 20106 · Studio Ghibli · majo · [страница источника](https://www.ghibli.jp/works/majo/) · [кадр](https://www.ghibli.jp/gallery/majo027.jpg)
- 20109 · Studio Ghibli · majo · [страница источника](https://www.ghibli.jp/works/majo/) · [кадр](https://www.ghibli.jp/gallery/majo039.jpg)
- 20203 · Studio Ghibli · totoro · [страница источника](https://www.ghibli.jp/works/totoro/) · [кадр](https://www.ghibli.jp/gallery/totoro015.jpg)
- 20204 · Studio Ghibli · totoro · [страница источника](https://www.ghibli.jp/works/totoro/) · [кадр](https://www.ghibli.jp/gallery/totoro019.jpg)
- 20205 · Studio Ghibli · totoro · [страница источника](https://www.ghibli.jp/works/totoro/) · [кадр](https://www.ghibli.jp/gallery/totoro023.jpg)
- 20207 · Studio Ghibli · totoro · [страница источника](https://www.ghibli.jp/works/totoro/) · [кадр](https://www.ghibli.jp/gallery/totoro031.jpg)
- 20302 · Studio Ghibli · porco · [страница источника](https://www.ghibli.jp/works/porco/) · [кадр](https://www.ghibli.jp/gallery/porco011.jpg)
- 20305 · Studio Ghibli · porco · [страница источника](https://www.ghibli.jp/works/porco/) · [кадр](https://www.ghibli.jp/gallery/porco023.jpg)
- 20307 · Studio Ghibli · porco · [страница источника](https://www.ghibli.jp/works/porco/) · [кадр](https://www.ghibli.jp/gallery/porco031.jpg)
- 20400 · Studio Ghibli · howl · [страница источника](https://www.ghibli.jp/works/howl/) · [кадр](https://www.ghibli.jp/gallery/howl003.jpg)
- 20403 · Studio Ghibli · howl · [страница источника](https://www.ghibli.jp/works/howl/) · [кадр](https://www.ghibli.jp/gallery/howl015.jpg)
- 20408 · Studio Ghibli · howl · [страница источника](https://www.ghibli.jp/works/howl/) · [кадр](https://www.ghibli.jp/gallery/howl035.jpg)
- 20409 · Studio Ghibli · howl · [страница источника](https://www.ghibli.jp/works/howl/) · [кадр](https://www.ghibli.jp/gallery/howl039.jpg)
- 30000 · The White House · Shealah Craighead · [страница источника](https://www.flickr.com/photos/whitehouse/34031496153/)
- 30002 · The White House · Pete Souza · [страница источника](https://www.flickr.com/photos/whitehouse/8341814352/)
- 30003 · The White House · Shealah Craighead · [страница источника](https://commons.wikimedia.org/wiki/File:Donald_Trump_with_ceremonial_swordsmen_on_his_arrival_to_Murabba_Palace%2C_May_2017.jpg)
- 31000 · NASA · [страница источника](https://images.nasa.gov/details/iss034e009786)
- 31001 · NASA · [страница источника](https://images.nasa.gov/details/9502821)
- 31002 · NASA · [страница источника](https://images.nasa.gov/details/6900960)
- 31003 · NASA · [страница источника](https://images.nasa.gov/details/iss051e051923)
- 31004 · NASA · [страница источника](https://images.nasa.gov/details/S84-27031)
