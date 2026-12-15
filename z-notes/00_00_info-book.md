MACHINE LEARNING WITH RUST Second Edition
Implement data pipelines, classical models, deep learning and NLP using burn, candle, linfa and smartcore
===
Ctrl + E	Перейти в конец строки
===
cargo test -p data-pipeline
cargo build -p data-pipeline
cargo run -p rust-ml-cli
===
01 БАЗА Rust для проекта
---
02 ИНЖЕНЕРИЯ ДАННЫХ С POLARS И ARROW
Создадётся полноценный уровень инженерии данных для проекта в рамках крейта `data-pipeline`. 
Исполюзуется Polars — библиотека для работы с DataFrame:
- загрузка CSV-файлов
- объединение файлов в единый набор данных
- очистка и проверка каждого столбца
- создание новых признаков (фич)
- экспорт обработанных результатов в формат Parquet
В основе представления данных в памяти в Polars лежит формат Apache Arrow, что обеспечивает взаимодействие с другими инструментами экосистемы Arrow без необходимости копирования данных (zero-copy).
---