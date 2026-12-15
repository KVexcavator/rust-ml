use data_pipeline::pipeline::{
    DataPipeline,
    RetailPipeline,
};
use std::error::Error;

// cargo run -p rust-ml-cli
fn main() {
    if let Err(err) = run() {
        eprintln!();
        eprintln!("======================================");
        eprintln!("  ОШИБКА ВЫПОЛНЕНИЯ PIPELINE");
        eprintln!("======================================");
        eprintln!();
        eprintln!("Причина: {err}");
        eprintln!();

        std::process::exit(1);
    }
}
/*
Когда main возвращает Err, стандартный механизм завершения программы выводит ошибку в Debug-представлении. Это каша, которую трудно читать.
Поэтому, здесь:
- run() выполняет программу и возвращает Result.
- if let Err(err) извлекает ошибку, если она возникла.
- {err} использует Display, а не Debug.
- eprintln! выводит сообщение в stderr.
- exit(1) завершает программу с кодом ошибки.
*/

fn run() -> Result<(), Box<dyn Error>> {
    println!("======================================");
    println!("  RETAIL INTELLIGENCE PIPELINE");
    println!("  Система аналитики розничной торговли");
    println!("======================================");

    let pipeline = RetailPipeline {
        path_2009: "data/raw/online_retail_2009_2010.csv".into(),
        path_2010: "data/raw/online_retail_2010_2011.csv".into(),
        transactions_out: "data/processed/transactions.parquet".into(),
        costomers_out: "data/processed/costomers.parquet".into(),
    };

    println!("\nЗапуск обработки данных...\n");

    let (transactions, customers) = pipeline.run()?;

    println!("======================================");
    println!("  РЕЗУЛЬТАТ ОБРАБОТКИ");
    println!("======================================");

    println!(
        "\nТранзакции: {} строк × {} столбцов",
        transactions.height(),
        transactions.width(),
    );

    println!(
        "Клиенты:     {} строк × {} столбцов",
        customers.height(),
        customers.width(),
    );

    println!("\nОбработка успешно завершена!");

    Ok(())
}


