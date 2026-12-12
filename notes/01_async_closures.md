Асинхронные замыкания для композиции конвейеров данных
Rust 1.85 стабилизирует асинхронные замыкания нативно, это означает, что теперь мы можем писать async |input| { ... } и передавать эти замыкания функциям, которые принимают ограничения трейтов AsyncFn, AsyncFnMut или AsyncFnOnce.
Для конвейеров машинного обучения, которые асинхронно загружают данные с диска или сети, это делает практичным выражение шагов преобразования в виде компонуемых асинхронных замыканий без накопления шаблонного кода.

В примере - асинхронный шаг конвейера, который принимает асинхронное замыкание в качестве функции преобразования.

```
[dependencies]
# features - main не включен поумолчанию
tokio = { workspace = true, features = ["full"] }
```

```rust
use std::future::Future;

async fn apply_async<F, Fut>(data: Vec<f64>, transform: F) -> Vec<f64>
where 
    F: Fn(f64) -> Fut,
    Fut: Future<Output = f64>
{
    let mut result = Vec::with_capacity(data.len());

    for value in data {
        result.push(transform(value).await);
    }

    result
}

#[tokio::main]
async fn main(){
    let raw_data = vec![1.0,2.0,3.0,4.0,5.0];

    let scale = async |x: f64| -> f64{ x * 0.5};

    let scaled = apply_async(raw_data, scale).await;

    println!("Scaled output: {:?}", scaled);
}
```

Вывод:
Scaled output: [0.5, 1.0, 1.5, 2.0, 2.5]