use polars::prelude::*;
use crate::PipelineError;
use std::fs;
use std::path::Path;

// загрузка сырых данных
pub fn load_raw(
    path_2009: &str,
    path_2010: &str,
) -> Result<LazyFrame, PipelineError> {

    let df_2009 = LazyCsvReader::new(path_2009.into())
        .with_has_header(true)
        .with_infer_schema_length(Some(1000))
        .finish()?;

    let df_2010 = LazyCsvReader::new(path_2010.into())
        .with_has_header(true)
        .with_infer_schema_length(Some(1000))
        .finish()?;

    let combined = concat(
        [df_2009, df_2010],
        UnionArgs::default(),
    )?;

    Ok(combined)
}

/*
- LazyCsvReader::new() — создаёт ленивый CSV reader, не считывает файлы на данном этапе - регистрирует источник данных и определяет схему на основе первых 1000 строк.
- .finish() — возвращает LazyFrame, а не загруженный DataFrame.
- concat() объединяет два ленивых плана.
- Фактическое чтение данных происходит только тогда, когда впоследствии вызывается метод .collect().
 */

// собирает небольшой образец данных (заголовочную часть) и выводит схему, а также общее количество строк
pub fn inspect(lf: &LazyFrame) -> Result<(), PipelineError> {
    let sample = lf.clone().limit(5).collect()?;

    // Schema реализует Debug, а не Display.
    println!("Schema:\n{:#?}", sample.schema());
    println!("\nFirst 5 rows:\n{}", sample);

    // len() считает строки, включая строки с null.
    let row_count = lf.clone()
        .select([len().alias("n")])
        .collect()?;

    println!("\nTotal rows: {}", row_count);

    Ok(())
}
/*
конвеер в Parquet двух файлов в data/processed/: 
- полный очищенный набор данных на уровне транзакций 
- агрегированная таблица на уровне клиентов
 */
pub fn export_parquet(
    mut df: DataFrame,
    output_path: &str,
) -> Result<(), PipelineError> {
    if let Some(parent) = Path::new(output_path).parent() {
        fs::create_dir_all(parent)?;
    }

    let mut file = std::fs::File::create(output_path)?;
    ParquetWriter::new(&mut file)
        .with_compression(ParquetCompression::Snappy)
        .finish(&mut df)?;

    println!("Exported {} rows to {}", df.height(), output_path);
    Ok(())
}