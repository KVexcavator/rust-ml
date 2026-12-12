Библиотека Rayon предоставляет модель параллелизма данных, основанную на параллельных итераторах. 
Вызов `.iter()` на `.par_iter()` для последовательного преобразования .
Здесь не требуется ни ручное управление потоками, ни явная синхронизация, а риск возникновения состояний гонки (data races) исключен, поскольку API Rayon строго соблюдает те же правила заимствования (borrow rules), что и в однопоточном Rust.

```Cargo.toml
[dependencies]
rayon = { workspace = true }
```
```rust
use rayon::prelude::*;

fn parallel_normalize(data: &[f64]) -> Vec<f64> {
    let min = data.par_iter().cloned().reduce(|| f64::INFINITY, f64::min);
    let max = data.par_iter().cloned().reduce(|| f64::NEG_INFINITY, f64::max);

    let range = max - min;

    data.par_iter().map(|&x| (x - min) / range).collect()
}

fn main() {
    let large_dataset: Vec<f64> = (1..=1_000_000)
        .map(|x| x as f64)
        .collect();

    let normalazed = parallel_normalize(&large_dataset);

    println!("First 5 normalazed: {:?}", &normalazed[..5]);
    println!("Last 5 normalazed: {:?}", &normalazed[999_995..]);
}
```
Вывод:
First 5 normalazed: [0.0, 1.000001000001e-6, 2.000002000002e-6, 3.000003000003e-6, 4.000004000004e-6]
Last 5 normalazed: [0.999995999996, 0.999996999997, 0.999997999998, 0.999998999999, 1.0]