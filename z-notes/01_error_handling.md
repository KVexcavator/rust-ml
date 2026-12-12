Тип Result и оператор ?

В языке Rust часто используются типы `Result<T, E>` и `Option<T>`, что позволяет сделать все возможные сценарии сбоев явными и контролируемыми на уровне компилятора.
Оператор `?` — основной инструмент для удобной проброса ошибок в Rust. Вместо того чтобы оборачивать каждый потенциально «ошибочный» вызов в конструкцию `match`, оператор `?` позволяет либо немедленно вернуть ошибку (если она возникла), либо извлечь успешный результат и продолжить выполнение программы. 
В контексте конвейеров машинного обучения (ML-пайплайнов), где для продолжения работы необходимо успешное выполнение всей последовательности операций, такой подход позволяет писать код, который читается линейно, при этом корректно обрабатывая все возможные ошибки.
Крейт `thiserror` позволяет автоматически генерировать стандартные реализации трейта `Error` для пользовательских перечислений (enum) ошибок.
===
Создание пользовательского перечисления ошибок

В примере определена функция для загрузки данных , которая использует `Result` и оператор `?` для аккуратной передачи ошибок, возникающих при работе с файлами или их разборе, через специально созданный тип ошибки:

```rust
use std::fs;
use std::num::ParseFloatError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DataError {
    #[error("IO error reading data file: {0}")]
    Io(#[from] std::io::Error),
    #[error("Failed to parse feature value: {0}")]
    Parse(#[from] ParseFloatError),
    #[error("Empty dataset: file contained no parseable values")]
    Empty,
}

fn load_features(path: &str) -> Result<Vec<f64>, DataError> {
    let content = fs::read_to_string(path)?;
    let values: Result<Vec<f64>, _> = content
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| line.trim().parse::<f64>())
        .collect();
    let data = values?;

    if data.is_empty() {
        return Err(DataError::Empty);
    }

    Ok(data)
}

fn main() {
    match load_features("features.txt") {
        Ok(data) => println!("Loaded {} feature values", data.len()),
        Err(DataError::Io(e)) => eprintln!("File error: {}", e),
        Err(DataError::Parse(e)) => eprintln!("Parse error: {}", e),
        Err(DataError::Empty) => eprintln!("No data found in file"),
    }
}
```

Вывод:
Loaded 10000 feature values
// Output (file not found):
File error: No such file or directory (os error 2)
// Output (parse error):
Parse error: invalid digit found in string