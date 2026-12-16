use std::net::IpAddr::V4;

use polars::prelude::*;
use crate::MlError;
use linfa::Dataset;
use ndarray::{Array1, Array2, Ix1};

// Чтение из Parquet
pub fn load_customers(path: &str) -> Result<DataFrame, MlError> {
    let df = LazyFrame::scan_parquet(path.into(), ScanArgsParquet::default())?
        .select([
            col("Customer ID"),
            col("total_revenue"),
            col("num_invoices"),
            col("total_quantity"),
            col("avg_revenue_invoice"),
        ])
        .drop_nulls(None)
        .collect()?;

    println!(
        "Loaded customer dataset: {} rows x {} cols",
        df.height(),
        df.width(),
    );

    Ok(df)
}

/*
Преобразование linfa Dataset
1) извлечение из DataFrame столбцов с признаками и указанного целевого столбца
2) формирование матрицы признаков Array2<f64> и вектора целевых значений Array1<f64>
3) объединение их в структуру linfa::Dataset
*/
pub fn to_regression_dataset(
    df: &DataFrame,
    feature_cols: &[&str],
    target_col: &str,
) -> Result<Dataset<f64, f64, Ix1>, MlError> {
    let n_rows = df.height();
    let n_cols = feature_cols.len();
    let mut features = Array2::<f64>::zeros((n_rows, n_cols));

    // проход по каждому столбцу признаков, приведение его к типу Float64 и заполнение соответствующего столбца двумерной матрицей признаков (ndarray)
    for (j, &col_name) in feature_cols.iter().enumerate() {
        let series = df
            .column(col_name)
            .map_err(|_| MlError::MissingColumn(col_name.to_string()))?
            .cast(&DataType::Float64)?;

        let ca = series.f64()?;
        
        for (i, val) in ca.iter().enumerate() {
            features[[i,j]] = val.unwrap_or(0.0);
        }
    }

    // извлечение целевого столбца в виде одномерного массива ndarray и объединение обоих массивов в структуру Dataset
    let target_series = df
        .column(target_col)
        .map_err(|_| MlError::MissingColumn(target_col.to_string()))?
        .cast(&DataType::Float64)?;

    let target_ca = target_series.f64()?;

    let targets: Array1<f64> = target_ca
        .iter()
        .map(|v| v.unwrap_or(0.0))
        .collect::<Vec<f64>>()
        // преобразовать targets в матрицу с одним столбцом.
        .into();

    Ok(Dataset::new(features, targets))
}

// to_classification_dataset принимает массив бинарных меток и объединяет его с матрицей признаков
// см notes/03_regression_and_classification.md
pub fn to_classification_dataset(
    df: &DataFrame,
    feature_cols: &[&str],
    labels: Array1<usize>,
) -> Result<Dataset<f64, usize, Ix1>, MlError> {
    let n_rows = df.height();
    let n_cols = feature_cols.len();
    let mut features = Array2::<f64>::zeros((n_rows, n_cols));

    for (j, &col_name) in feature_cols.iter().enumerate() {
        let series = df
            .column(col_name)
            .map_err(|_| MlError::MissingColumn(col_name.to_string()))?
            .cast(&DataType::Float64)?;

        let ca = series.f64()?;
        for (i, val) in ca.iter().enumerate() {
            features[[i,j]] = val.unwrap_or(0.0);
        }
    }

    Ok(Dataset::new(features, labels))
}

/*
Применение логистической регрессии
Задача классификации состоит в том, чтобы присвоить каждому клиенту метку — «высокая ценность» или «низкая ценность» — на основе его суммарной выручки. 
Для этого мы вычисляем медианное значение суммарной выручки по всем клиентам: тем, у кого этот показатель равен медиане или превышает её, присваиваем бинарную метку 1, а тем, у кого он ниже медианы, — метку 0.
*/

// Создание бинарной целевой переменной
// функция на основе столбца total_revenue в DataFrame с данными о клиентах формирует бинарную метку, указывающую на высокую ценность клиента
pub fn create_segment_labels(
    df: &DataFrame,
) -> Result<Array1<usize>, MlError> {
    let revenue = df
        .column("total_revenue")
        .map_err(|_| MlError::MissingColumn("total_revenue".to_string()))?
        .cast(&DataType::Float64)?;
    let ca = revenue.f64()?;
    let values: Vec<f64> = ca.iter()
        .filter_map(|v| v)
        .collect();
    // сортируем значения выручки
    let mut sorted = values.clone();
    sorted.sort_by(|a,b| a.partial_cmp(b).unwrap());
    // щпределяем медианный полог
    let median = sorted[sorted.len() / 2];
    // присваиваем каждому клиенту бинарную метку: 1 — для клиентов с высокой ценностью, 0 — для клиентов с низкой ценностью
    let labels: Array1<usize> = values
        .iter()
        .map(|&v| if v >= median {1} else {0})
        .collect::<Vec<usize>>()
        .into();

    // считаем размеры обоих сегментов и выводим их вместе с пороговым медианным значением, чтобы вызывающая сторона могла проверить распределение меток
    let high_value_count = labels.iter().filter(|&&l| l==1).count();
    println!(
        "Segment labels: {} high-value, {} low-value (median threshold: £{:.2})",
        high_value_count,
        labels.len() - high_value_count,
        median
    );

    Ok(labels)
}