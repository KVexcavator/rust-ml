# Шпаргалка: `linfa` 0.9.0 + linear / logistic / elasticnet

scikit-learn, который заставляет обработать `Result`.

## Описание

Linfa — это фреймворк классического машинного обучения на Rust от сообщества rust-ml (идейный аналог scikit-learn в Python) для предобработки данных и задач статистического обучения. 
https://github.com/rust-ml/linfa
https://rust-ml.github.io/linfa/rustdocs/linfa/
https://ai.miraheze.org/wiki/Linfa

Архитектура и подход

Проект разбит на набор небольших крейтов: 
• Ядро linfa задаёт общие структуры данных (Dataset), трейты, метрики и валидацию.
• Алгоритмы вынесены в отдельные подкрейты — например, linfa-linear (OLS, GLM, изотоническая регрессия) и linfa-clustering (K-Means, DBSCAN, OPTICS, GMM), так что в Cargo.toml подключается только нужное.
• По умолчанию работает на чистом Rust, но при необходимости поддерживает опциональные BLAS-бэкенды (OpenBLAS, NetBLAS, Intel MKL) и сборку под wasm32-unknown-unknown через wasm-bindgen.
• Распространяется под двойной лицензией Apache-2.0 / MIT. 

Что умеет
• Предобработка и снижение размерности: нормализация, векторизация/TF-IDF, PCA, t-SNE, диффузионные отображения, ядерные методы.
• Регрессия и классификация: линейные модели, Elastic Net, SVM, деревья решений, наивный байесовский классификатор, PLS, FTRL.
• Кластеризация и анализ: K-Means, DBSCAN, OPTICS, Gaussian Mixture, ICA. 

## Подключение

```toml
[dependencies]
linfa = "0.9.0"
linfa-linear = "0.9.0"
linfa-logistic = "0.9.0"
linfa-elasticnet = "0.9.0"
ndarray = "0.16"          # НЕ 0.17: типы окажутся несовместимы
rand = "0.8"
rand_xoshiro = "0.6"
```

```rust
use linfa::prelude::*;    // Dataset, Fit, Predict, метрики, Pr
use linfa_elasticnet::{ElasticNet, MultiTaskElasticNet};
use linfa_linear::{IsotonicRegression, LinearRegression, TweedieRegressor};
use linfa_logistic::{LogisticRegression, MultiLogisticRegression};
use ndarray::{array, Array1, Array2, Axis};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256Plus;
```

## Общая схема

`параметры → .fit(&dataset)? → модель → .predict(..)`

## Dataset

```rust
// x: Array2<f64> (объекты × признаки), y: Array1<_>
let ds = Dataset::new(x, y).with_feature_names(vec!["a", "b"]);

ds.records();  ds.targets();
ds.nsamples(); ds.nfeatures();

let mut rng = Xoshiro256Plus::seed_from_u64(42);
let (train, valid) = ds.shuffle(&mut rng).split_with_ratio(0.8);
```

`split_with_ratio` сам не перемешивает, поэтому сначала `shuffle`.

## Линейная регрессия (OLS)

```rust
let m = LinearRegression::new()     // .with_intercept(false)
    .fit(&train)?;

m.params();       // &Array1<f64>
m.intercept();    // f64

let pred = m.predict(&valid);       // Array1<f64>
let pred2 = m.predict(&x_new);      // &Array2<f64>
```

### Tweedie (GLM)

```rust
let m = TweedieRegressor::params()
    .power(1.0)     // 0 Normal, 1 Poisson, 2 Gamma, 3 Inverse Gaussian
    .alpha(0.1)     // L2
    .fit(&train)?;
```

### Изотоническая регрессия

```rust
let ds = Dataset::new(array![[1.], [2.], [3.]], array![1., 3., 2.]);
let m = IsotonicRegression::new().fit(&ds)?;   // один признак
let p = m.predict(&array![[1.5]]);
```

## ElasticNet / Lasso / Ridge

```rust
let m = ElasticNet::params()
    .penalty(0.1)          // сила регуляризации (alpha в sklearn), default 1.0
    .l1_ratio(0.5)         // 1 = Lasso, 0 = Ridge, default 0.5
    .with_intercept(true)
    .max_iterations(1000)  // u32
    .tolerance(1e-4)
    .fit(&train)?;

ElasticNet::<f64>::lasso().penalty(0.1).fit(&train)?;
ElasticNet::<f64>::ridge().penalty(0.1).fit(&train)?;

m.hyperplane();    // коэффициенты (не params!)
m.intercept();
m.n_steps();
m.duality_gap();
m.z_score()?;
m.confidence_95th()?;
```

Несколько целей сразу (`y: Array2<f64>`):

```rust
let m = MultiTaskElasticNet::params()
    .penalty(0.1)
    .fit(&Dataset::new(x, y_multi))?;
```

## Логистическая регрессия

### Бинарная

```rust
// метки любые с Ord: bool, usize, &str
let m = LogisticRegression::default()
    .alpha(1.0)                 // L2, default 1.0
    .max_iterations(200)        // u64, default 100
    .gradient_tolerance(1e-4)
    .with_intercept(true)
    .fit(&train)?
    .set_threshold(0.5);        // метод уже обученной модели

let pred = m.predict(&valid);              // метки
let p = m.predict_probabilities(&x_new);   // Array1<f64>: P(положительный класс)

m.params();  m.intercept();
m.labels().pos.class;                      // кто тут положительный
```

Положительный класс всегда **больший** по `Ord`: `true`, `1`, `"yes"` (против `"no"`).

### Многоклассовая (softmax)

```rust
let m = MultiLogisticRegression::default()
    .max_iterations(200)
    .fit(&train)?;

m.predict(&valid);
m.predict_probabilities(&x_new);  // Array2: строки × классы
m.classes();                      // порядок столбцов
m.params();                       // Array2
```

## Метрики

### Регрессия

Порядок: `prediction.метрика(&truth)`.

```rust
pred.r2(&valid)?;
pred.mean_squared_error(&valid)?;
pred.mean_absolute_error(&valid)?;
pred.explained_variance(&valid)?;
```

RMSE: `pred.mean_squared_error(&valid)?.sqrt()`.

### Классификация

```rust
let cm = pred.confusion_matrix(&valid)?;  // строки: прогноз, столбцы: факт
cm.accuracy();
cm.f1_score();
cm.mcc();
```

> **Внимание:** при таком порядке вызова `cm.precision()` возвращает recall, а `cm.recall()` возвращает precision (проверено на 0.9.0). То есть:
>
> ```rust
> let precision = cm.recall();
> let recall = cm.precision();
> ```

### ROC AUC и log loss

```rust
let pr: Array1<Pr> = m
    .predict_probabilities(valid.records())
    .mapv(|v| Pr::new(v as f32));

let truth: Vec<bool> = valid.targets().iter().map(|&t| t == "yes").collect();

let roc = pr.roc(&truth)?;
roc.area_under_curve();
roc.get_curve();
pr.log_loss(&truth)?;
```

## Кросс-валидация и подбор параметров

```rust
let mut data = Dataset::new(x, y);   // нужен mut и владение данными
let models = vec![
    ElasticNet::params().penalty(0.01),
    ElasticNet::params().penalty(1.0),
];
let scores = data.cross_validate_single(5, &models, |pred, truth| pred.r2(truth))?;
// Array1: средний R² на каждую модель
```

Перемешайте данные заранее: фолды нарезаются по порядку.

## Грабли

1. `linfa` 0.9.0 работает с `ndarray` 0.16. Ошибка «expected `ArrayBase`, found `ArrayBase`» означает две версии в дереве: `cargo tree -d`.
2. Признаки не масштабируются автоматически. Для регуляризованных моделей это важно (см. `linfa-preprocessing`).
3. `alpha` у логистической и `penalty` у ElasticNet по умолчанию 1.0, а это заметная регуляризация.
4. Коэффициенты: `params()` у linear/logistic, `hyperplane()` у ElasticNet. Да, единство стиля взяло отпуск.
5. Бинарный `LogisticRegression` с тремя классами вернёт ошибку `TooManyClasses`.
6. `Pr` хранит `f32`, поэтому вероятности нужно приводить.