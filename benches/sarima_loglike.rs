use std::hint::black_box;

use _native::kalman::{KalmanWorkspace, sarima_loglike_with_workspace};
use _native::sarima::{SarimaOrder, SarimaStateSpace};
use criterion::{Criterion, criterion_group, criterion_main};

fn synthetic_wineind(n: usize) -> Vec<f64> {
    (0..n)
        .map(|t| {
            let tf = t as f64;
            25_000.0
                + 50.0 * tf
                + 4_000.0 * (2.0 * std::f64::consts::PI * tf / 12.0).sin()
                + 1_500.0 * (4.0 * std::f64::consts::PI * tf / 12.0).cos()
        })
        .collect()
}

fn bench_sarima_loglike(c: &mut Criterion) {
    let y = synthetic_wineind(176);
    let order = SarimaOrder::new((0, 1, 2), (0, 1, 1, 12)).unwrap();
    let ss = SarimaStateSpace::build(order, &[], &[-0.62, 0.14], &[], &[-0.48], 4.5e6, false)
        .unwrap();
    let mut ws = KalmanWorkspace::new(ss.k_states);

    c.bench_function("sarima_loglike_wineind_012_011_12", |b| {
        b.iter(|| {
            black_box(sarima_loglike_with_workspace(
                black_box(&y),
                black_box(&ss),
                false,
                &mut ws,
            ))
        })
    });
}

criterion_group!(benches, bench_sarima_loglike);
criterion_main!(benches);
