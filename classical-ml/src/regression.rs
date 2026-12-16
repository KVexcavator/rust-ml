/*
Реализация линейной регрессии
Задача — спрогнозировать средний доход на один счет (avg_revenue_per_invoice), используя двe features клиента:
- количество счетов (num_invoices)
- общее количество приобретенных товаров (total_quantity)
*/

/*
train_and_evaluate_linear:
- формирует набор данных linfa::Dataset на основе данных о клиентах
- разбивает его на обучающую и тестовую выборки (80/20)
- обучает модель линейной регрессии (LinearRegression)
- выполняет прогнозирование
- рассчитывает метрики RMSE, MAE и R² на тестовой выборке.
 */

use linfa::prelude::*;
use linfa_linear::{
    LinearRegression,
    FittedLinearRegression,
};
use linfa_elasticnet::ElasticNet;
use crate::{MlError, data};
use polars::prelude::DataFrame;

const FEATURE_COLS: &[&str] = &["num_invoices", "total_quantity"];
const TARGET_COL: &str = "avg_revenue_per_invoice";

pub fn train_and_evaluate_linear(
    df: &DataFrame,
) -> Result<FittedLinearRegression<f64>, MlError> {
    let dataset = data::to_regression_dataset(df, FEATURE_COLS, TARGET_COL)?;

    // обучение модели LinearRegression на обучающей выборке
    let (train, test) = dataset.split_with_ratio(0.8);
    let model = LinearRegression::default()
        .fit(&train)
        .map_err(|e| MlError::Fit(e.to_string()))?;
    // вызов метода predict для получения оценок на отложенной тестовой выборке
    let predictions = model.predict(&test);
    // среднеквадратичная ошибка(mean-squared error)
    let rmse = predictions
        .mean_squared_error(&test)
        .map_err(|e| MlError::Fit(e.to_string()))?
        .sqrt();
    // средняя абсолютная ошибка(absolute error)
    let mae = predictions
        .mean_absolute_error(&test)
        .map_err(|e| MlError::Fit(e.to_string()))?;
    // коэффициент детерминации (R²) на основе прогнозов для тестовой выборки
    let r2 = predictions
        .r2(&test)
        .map_err(|e| MlError::Fit(e.to_string()))?;
    // вывод всех трёх регрессионных метрик
    println!("\n--Linear Regression Result--");
    // RMSE наказывает за крупные ошибки прогнозирования квадратично, что делает этот показатель чувствительным к выбросам в распределении выручки.
    println!("  RMSE : {:.4}", rmse);
    // MAE придает всем ошибкам одинаковый вес, и его проще интерпретировать в единицах измерения целевой переменной.
    println!("  MAE : {:.4}", mae);
    // R² отражает долю дисперсии целевой переменной, объясненную моделью: значение 1,0 соответствует идеальному прогнозу, а 0,0 означает, что модель работает не лучше, чем простое прогнозирование среднего значения.
    println!("  R² : {:.4}", r2);

    Ok(model)
}

/*
Регуляризация Elastic Net
Линейная регрессия склонна к переобучению, если признаки сильно коррелируют друг с другом. 
Метод Elastic Net сочетает в себе штрафы L1 и L2: 
они уменьшают коэффициенты, причем компонент L1 может обнулять некоторые из них. 
Параметр штрафа определяет общую интенсивность регуляризации, а коэффициент l1_ratio задает баланс между L1 и L2. 
Значение 0,5 означает, что оба штрафа имеют равный вес — это стандартная отправная точка перед началом подбора гиперпараметров.
*/
pub fn train_and_evaluate_elasticnet(
    df: &DataFrame,
    penalty: f64,
    l1_ratio: f64,
) -> Result<ElasticNet<f64>, MlError> {
    let dataset = data::to_regression_dataset(df, FEATURE_COLS, TARGET_COL)?;
    let (train, test) = dataset.split_with_ratio(0.8);
    // обучение модели ElasticNet с заданными параметрами штрафа и коэффициентом L1
    let model = ElasticNet::params()
        .penalty(penalty)
        .l1_ratio(l1_ratio)
        .with_intercept(true)
        .fit(&train)
        .map_err(|e| MlError::Fit(e.to_string()))?;
    // формирование прогнозов
    let predictions = model.predict(&test);

    // расчет RMSE и R² на основе прогнозов для тестовой выборки и вывод результатов для модели Elastic Net с заданными значениями гиперпараметров
    let rmse = predictions
        .mean_squared_error(&test)
        .map_err(|e| MlError::Fit(e.to_string()))?
        .sqrt();
    let r2 = predictions
        .r2(&test)
        .map_err(|e| MlError::Fit(e.to_string()))?;

    println!(
        "\n--Elastic Net Results (penalty={}, l1_ratio={})--",
        penalty,
        l1_ratio
    );
    println!("  RMSE : {:.4}", rmse);
    println!("  R² : {:.4}", r2);

    Ok(model)
}

/*
Перекрестная проверка (кросс-валидация)
k-fold cross-validation
Набор данных делится на k блоков (фолдов): модель обучается на k-1 блоках, а затем оценивается на оставшемся блоке. Этот процесс повторяется k раз — таким образом, каждая запись оказывается в тестовой выборке ровно один раз. Среднее значение и стандартное отклонение метрики, рассчитанные по всем блокам, дают гораздо более надежную оценку обобщающей способности модели, чем результат одного разбиения.
*/

// Реализация пятиблочной перекрестной проверки
pub fn cross_validate_linear(df: &DataFrame) -> Result<(), MlError> {
    let mut dataset =
        data::to_regression_dataset(df, FEATURE_COLS, TARGET_COL)?;

    let mut rmse_scores: Vec<f64> = Vec::new();
    let mut r2_scores: Vec<f64> = Vec::new();

    // Linfa сама создаёт training/validation разбиения.
    // Closure обучает и возвращает новую модель для каждого fold.
    for (model_result, valid) in dataset.iter_fold(5, |train| {
        LinearRegression::default()
            .fit(train)
            .map_err(|e| MlError::Fit(e.to_string()))
    }) {
        // Получаем обученную модель или возвращаем ошибку обучения.
        let model = model_result?;

        // Проверяем модель на validation-наборе.
        let predictions = model.predict(&valid);

        let rmse = predictions
            .mean_squared_error(&valid)
            .map_err(|e| MlError::Fit(e.to_string()))?
            .sqrt();

        let r2 = predictions
            .r2(&valid)
            .map_err(|e| MlError::Fit(e.to_string()))?;

        rmse_scores.push(rmse);
        r2_scores.push(r2);
    }

    // Усредняем оценки пяти разбиений.
    let mean_rmse =
        rmse_scores.iter().sum::<f64>() / rmse_scores.len() as f64;

    let mean_r2 =
        r2_scores.iter().sum::<f64>() / r2_scores.len() as f64;

    // Стандартное отклонение RMSE между fold.
    let variance = rmse_scores
        .iter()
        .map(|&x| (x - mean_rmse).powi(2))
        .sum::<f64>() / rmse_scores.len() as f64;

    let std_rmse = variance.sqrt();

    println!("\n-- 5-Fold Cross-Validation: Linear Regression --");
    println!(" Mean RMSE : {:.4} (± {:.4})", mean_rmse, std_rmse);
    println!(" Mean R²   : {:.4}", mean_r2);
    /*
    Низкое стандартное отклонение для пяти значений RMSE подтверждает, что модель стабильна при работе с различными подмножествами данных. Высокое же стандартное отклонение указывает на то, что эффективность модели сильно зависит от того, какие именно клиенты попали в обучающую выборку; это свидетельствует о переобучении или недостаточном охвате признаков.
    */

    Ok(())
}

/* page 86
Обучение и оценка классификатора
функция для обучения и оценки логистической регрессии в которой используются:
- create_segment_labels из data.rs
- все три числовых признака,включая avg_revenue_per_invoice (средний доход на один счет)
*/