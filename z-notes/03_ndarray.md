# Шпаргалка: `ndarray` 0.16 (Rust, под `linfa` 0.9.0)
NumPy, только компилятор проверяет, не перепутали ли вы `&`.

## Описание

ndarray — это базовая библиотека для работы с многомерными массивами, матрицами и тензорами в Rust, идейный аналог NumPy из Python.
Именно на структурах данных ndarray строится работа большинства ML- и научных библиотек в экосистеме Rust, включая linfa.

Ключевые концепции и типы

В основе лежат обобщённые типы ArrayBase<S, D>, где S определяет способ хранения данных, а D — размерность:
• Array<A, D> (OwnedRepr): владеющий массив в куче, который можно изменять и передавать по значению (аналог Vec<T>, но многомерный). Часто используются алиасы Array1<T>, Array2<T>, Array3<T> или ArrayD<T> для динамической размерности.
• ArrayView<'a, A, D> (ViewRepr<&'a A>): неизменяемый срез (представление) без копирования данных в памяти.
• ArrayViewMut<'a, A, D> (ViewRepr<&'a mut A>): изменяемый срез, позволяющий модифицировать часть массива на месте.
• ArcArray<A, D>: массив с подсчётом ссылок и семантикой copy-on-write (копирование при записи).

Основные возможности

• Срезы и индексация: мощный макрос s![] для выбора подматриц, строк, столбцов и шагов (striding), аналогичный синтаксису срезов в NumPy.
• Broadcasting (трансляция): автоматическое приведение размерностей при поэлементных операциях (например, прибавление одномерного вектора к каждой строке двумерной матрицы).
• Итераторы: эффективный обход по осям (axis_iter, lanes), по строкам/столбцам (rows, columns) и параллельные вычисления через интеграцию с крейтом rayon.
• Линейная алгебра: базовое матричное умножение (.dot()) встроено, а для продвинутых операций (SVD, обращение матриц, собственные значения) подключается сопутствующий крейт ndarray-linalg с поддержкой BLAS/LAPACK.

Быстрый пример
```rust
use ndarray::{array, s, Array2};

fn main() {
    // Создание 2D-массива (матрицы 2x3)
    let a = array![[1., 2., 3.], [4., 5., 6.]];
    
    // Вектор (1D-массив)
    let b = array![10., 20., 30.];

    // Broadcasting: прибавляем вектор к каждой строке матрицы
    let sum = &a + &b;

    // Срез: берём все строки и только столбцы начиная с индекса 1 (без копирования)
    let slice = sum.slice(s![.., 1..]);

    // Матричное умножение (транспонируем slice, чтобы совпали размерности)
    let matmul = a.dot(&slice.t());

    println!("Сумма:\n{}", sum);
    println!("Результат умножения:\n{}", matmul);
}
```

Связь с linfa

Модели в linfa принимают признаки в виде Array2<f64> (матрица «объекты × признаки») и целевую переменную в виде Array1<T>, оборачивая их в структуру linfa::Dataset.

## Подключение

```toml
[dependencies]
ndarray = { version = "0.16", features = ["rayon"] }  # ещё: serde, approx, blas
ndarray-rand = "0.15"   # случайные массивы
```

```rust
use ndarray::prelude::*;
use ndarray::{concatenate, stack, Order, Zip};
```

## Типы

| Тип | Что это | Аналогия |
|---|---|---|
| `Array<A, D>` | владеет данными | `Vec<T>` |
| `ArrayView<A, D>` | неизменяемый вид | `&[T]` |
| `ArrayViewMut<A, D>` | изменяемый вид | `&mut [T]` |
| `ArcArray<A, D>` | общий буфер, copy-on-write | `Arc<Vec<T>>` |
| `CowArray<A, D>` | вид или своя копия | `Cow<[T]>` |

Размерности: `Array1` … `Array6`, `ArrayD` (динамическая, `IxDyn`).

### Сигнатуры функций

Принимайте виды: так функция работает с любым владельцем данных.

```rust
fn total(a: ArrayView2<f64>) -> f64 { a.sum() }
fn double(mut a: ArrayViewMut2<f64>) { a *= 2.0; }

total(a.view());
double(a.view_mut());
```

## Создание

```rust
let a = array![[1., 2., 3.], [4., 5., 6.]];
Array2::<f64>::zeros((2, 3));
Array2::<f64>::ones((2, 3));
Array::from_elem((2, 3), 7);
Array2::<f64>::eye(3);
Array::range(0., 10., 2.);          // 0, 2, 4, 6, 8
Array::linspace(0., 1., 5);         // конец включён
Array::from_vec(vec![1, 2, 3, 4]);
Array2::from_shape_vec((2, 2), vec![1, 2, 3, 4])?;  // row-major
Array2::from_shape_fn((3, 3), |(i, j)| i * j);

use ndarray_rand::{RandomExt, rand_distr::Uniform};
Array::random((2, 3), Uniform::new(0., 1.));
```

## Свойства и доступ

```rust
a.shape();   // &[2, 3]
a.dim();     // (2, 3)
a.nrows(); a.ncols(); a.ndim(); a.len(); a.strides();

a[[0, 1]];       // паника при выходе за границы
a.get((9, 9));   // Option
a.row(0); a.column(1);
```

## Срезы

```rust
a.slice(s![.., 1..]);          // все строки, столбцы с 1-го
a.slice(s![1, ..]);            // строка 1 (размерность уменьшается)
a.slice(s![1..2, ..]);         // строка 1 (остаётся 2D)
a.slice(s![..;-1, ..;2]);      // строки задом наперёд, столбцы через один
a.slice(s![.., NewAxis, ..]);  // новая ось
a.index_axis(Axis(0), 1);      // вид по индексу вдоль оси
a.select(Axis(1), &[2, 0]);    // копия выбранных столбцов
```

Изменение:

```rust
let mut m = a.clone();
m.slice_mut(s![.., 0]).fill(0.);
m.row_mut(0).assign(&array![9., 9., 9.]);

// два изменяемых среза сразу
let (mut l, r) = m.multi_slice_mut((s![.., 0], s![.., 1]));
l += &r;

let (top, bottom) = m.view().split_at(Axis(0), 1);
```

## Арифметика и владение

```rust
&a + &b     // новый массив, оба живы
a + &b      // переиспользует буфер a, a перемещён
a += &b;    // на месте
&a * &b     // ПОЭЛЕМЕНТНО, не матричное
&a * 2.0;  2.0 * &a;  -&a;
```

Broadcasting работает как в NumPy:

```rust
&a + &array![1., 2., 3.];   // (2,3) + (3,)
a.broadcast((2, 2, 3));     // Option<ArrayView>
```

## Линейная алгебра

```rust
a.dot(&a.t());                  // матрица × матрица
a.dot(&array![1., 1., 1.]);     // матрица × вектор
array![1., 2.].dot(&array![3., 4.]);  // скаляр
```

Обратная матрица, SVD, собственные значения: крейт `ndarray-linalg` (нужен LAPACK-бэкенд; проверьте совместимость его версии с `ndarray`).

## Агрегации

`Axis(0)` схлопывает строки (результат по столбцам), `Axis(1)` наоборот.

```rust
a.sum(); a.product(); a.mean();      // mean -> Option
a.var(0.); a.std(1.);                // аргумент: ddof
a.sum_axis(Axis(0));
a.mean_axis(Axis(1));                // Option
a.std_axis(Axis(0), 0.);
a.fold_axis(Axis(0), f64::MIN, |acc, &x| acc.max(x));
a.map_axis(Axis(1), |row| row.iter().cloned().fold(f64::MIN, f64::max));

// max / argmax
a.iter().copied().max_by(f64::total_cmp);
a.indexed_iter()
    .max_by(|x, y| x.1.total_cmp(y.1))
    .map(|(idx, _)| idx);
```

## Поэлементные операции

```rust
a.mapv(|x| x.sqrt());          // по значению, новый массив
a.map(|x| *x as i32);          // по ссылке, можно сменить тип
b.mapv_inplace(|x| x + 1.);    // на месте
a.exp(); a.sqrt(); a.abs(); a.powi(2); a.clamp(0., 1.);
```

## Итерация и Zip

```rust
a.iter();  a.indexed_iter();
a.rows();  a.columns();
a.axis_iter(Axis(0));
a.axis_chunks_iter(Axis(0), 2);
a.windows((2, 2));

for (i, mut row) in out.rows_mut().into_iter().enumerate() {
    row += i as f64;
}

Zip::from(&mut out).and(&a).and(&b)
    .for_each(|o, &x, &y| *o = x * y);

let c = Zip::from(&a).and(&b).map_collect(|&x, &y| x + y);
```

Формы в `Zip` должны совпадать, иначе паника.

Параллельно (feature `rayon`):

```rust
b.par_mapv_inplace(|x| x.sqrt());
Zip::from(&mut out).and(&a).par_for_each(|o, &x| *o = x * x);
```

## Форма и объединение

```rust
a.to_shape((3, 2))?;                         // вид или копия
a.to_shape(((3, 2), Order::ColumnMajor))?;
a.into_shape_with_order(6)?;                 // без копии, может вернуть Err
a.flatten();
a.t();                                       // транспонированный вид
a.reversed_axes();                           // то же, но забирает a
a.permuted_axes([1, 0]);
a.insert_axis(Axis(0));

concatenate(Axis(0), &[a.view(), b.view()])?;  // вдоль имеющейся оси
stack(Axis(0), &[a.view(), b.view()])?;        // по новой оси

g.push_row(aview1(&[7., 8., 9.]))?;
g.push_column(array![1., 2., 3.].view())?;
```

`into_shape` устарел: используйте `to_shape` или `into_shape_with_order`.

## Конвертации

```rust
a.view().to_owned();
a.to_shared();                  // ArcArray
a.as_slice();                   // None, если не C-порядок подряд
a.as_standard_layout();         // гарантирует C-порядок
v.to_vec();                     // только 1D
let (vec, offset) = a.into_raw_vec_and_offset();  // порядок как в памяти
let d = a.into_dyn();
d.into_dimensionality::<Ix2>()?;
```

## Грабли

1. `*` не матричное умножение. Для матриц `.dot()`.
2. `a + b` перемещает `a`. Если он ещё нужен, пишите `&a + &b`.
3. `let x = a;` перемещает, `a.clone()` копирует данные, `a.view()` не копирует.
4. `Zip` и `+=` не прощают несовместимых форм: это паника, а не `Result`.
5. После `.t()` массив не в C-порядке, поэтому `as_slice()` вернёт `None`.
6. `f64` не реализует `Ord`: для максимума берите `total_cmp`.
7. В цикле по индексам проверки границ стоят денег. `Zip` и итераторы быстрее.
8. Замеры скорости делайте с `--release`. В debug `ndarray` задумчив, как понедельник.