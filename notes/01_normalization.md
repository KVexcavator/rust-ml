пример нормализации вектора с borrowing 
```rust
fn normalize(data: &[f64]) -> Vec<f64> {
    // трюл, начинаем поиск с положителной бесконечности при поиске минимума
    let mim = data.iter().cloned().fold(f64::INFINITY, f64::min);
    // трюк, начинаем поиск с отрицателной бесконечности
    let max = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let range = max - min;

    data.iter().map(|&x| (x - min) / range).collect()
}

// cloned  тут н еобязательный, достаточно было copied
// range = 0.0 . если все елементы в data равны, надо обрабатывать этот случай

fn main(){
    let raw_prices: Vec<f64> = vec![2.50, 15.99, 4.75, 29.99, 8.00];
    let normalized = normalize(&raw_prices);

    println!("Original prices: {:?}", raw_prices);
    println!("Normalized: {:?}", normalized);
}
```
Вывод:
Original prices: [2.5, 15.99, 4.75, 29.99, 8.0]
Normalized: [0.0, 0.4934, 0.0812, 1.0, 0.1942]
