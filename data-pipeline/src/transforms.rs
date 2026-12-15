use polars::prelude::*;
use crate::PipelineError;

// удаляет все строки, в которых Customer ID имеет значение null
pub fn drop_missing_customers(lf: LazyFrame) -> LazyFrame {
    lf.filter(col("Customer ID").is_not_null())
}

// удаляет счета на аннулирование, а также строки с неположительным количеством или неположительной ценой
pub fn filter_valid_transactions(lf: LazyFrame) -> LazyFrame {
    lf
        .filter(
            col("Invoice")
                .str()
                .starts_with(lit("C"))
                .not()
        )
        .filter(col("Quantity").gt(lit(0)))
        .filter(col("Price").gt(lit(0.0)))
}

// Удаление пробелов в описании
pub fn trim_descriptions(lf: LazyFrame) -> LazyFrame {
    lf.with_column(
        col("Description")
            .str()
            .strip_chars(lit(" "))
            .alias("Description")
    )
}

// Расчет выручки на одну транзакцию
pub fn add_revenue(lf: LazyFrame) -> LazyFrame {
    lf.with_column(
        (col("Quantity").cast(DataType::Float64) * col("Price"))
            .alias("revenue")
    )
}

// Извлечение признаков из даты
// После этого этапа каждая строка транзакций содержит три новых целочисленных столбца наряду с исходным строковым представлением даты.
pub fn extract_date_features(lf: LazyFrame) -> LazyFrame {
    let parsed = lf.with_column(
        col("InvoiceDate")
            .str()
            .to_datetime(
                Some(TimeUnit::Milliseconds),
                None,
                StrptimeOptions { 
                    format: Some("%d%m%y %H:%M".into()), 
                    strict: false, 
                    exact: true, 
                    cache: true,
                },
                lit("raise"),
            )
            .alias("invoice_datetime")
    );

    parsed
        .with_column(
            col("invoice_datetime").dt().year().alias("year"),
        )
        .with_column(
            col("invoice_datetime").dt().month().alias("month"),
        )
        .with_column(
            col("invoice_datetime")
            .dt()
            .weekday()
            .alias("day_of_weak"),
        )
}

/*
Формирование агрегированных показателей на уровне клиентов
Этот процесс преобразует набор данных на уровне транзакций в таблицу, где каждому клиенту соответствует одна строка, а столбцы содержат такие показатели, как общая выручка, количество уникальных счетов, суммарный объем покупок и средняя выручка в расчете на один счет.
*/

pub fn build_customer_features(lf: LazyFrame) -> Result<DataFrame, PipelineError> {
    let customer_df = lf
        .group_by([col("Customer ID")])
        .agg([
            col("revenue").sum().alias("total_revenue"),
            col("Invoice").n_unique().alias("num_invoices"),
            col("Quantity").sum().alias("total_quantity"),
            (col("revenue").sum() / col("Invoice").n_unique())
                .alias("avg_revenue_per_invoice"),
            col("Country").first().alias("country"),
        ])
        .sort(
            ["total_revenue"], 
            SortMultipleOptions::default().with_order_descending(true)
        )
        .collect()?;

    Ok(customer_df)
}