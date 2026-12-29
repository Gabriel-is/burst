//! Train a tiny network on XOR with the lesson 3 autograd and watch the loss fall.
//! Run: cargo run --example xor

use burst::rng::Rng;
use burst::scalar::Mlp;
use burst::Value;

fn main() {
    let mut rng = Rng::new(0);
    let net = Mlp::new(&[2, 4, 1], &mut rng);
    let data = [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 1.0),
        ([1.0, 0.0], 1.0),
        ([1.0, 1.0], 0.0),
    ];
    println!("{} parameters", net.parameters().len());

    for step in 0..=2000 {
        // Forward: run all four examples, add up the squared errors.
        let loss = data.iter().fold(Value::new(0.0), |acc, (x, target)| {
            let out = &net.forward(&[Value::new(x[0]), Value::new(x[1])])[0];
            acc + (out - *target).powf(2.0)
        });
        // Backward: gradients of the loss with respect to every parameter.
        for p in net.parameters() {
            p.zero_grad();
        }
        loss.backward();
        // Step: nudge each parameter a little downhill.
        for p in net.parameters() {
            p.set_data(p.data() - 0.05 * p.grad());
        }
        if (step <= 250 && step % 25 == 0) || step % 500 == 0 {
            println!("step {step:>4}  loss {:.5}", loss.data());
        }
    }

    for (x, target) in &data {
        let out = net.forward(&[Value::new(x[0]), Value::new(x[1])])[0].data();
        println!("{x:?} -> {out:.3}  (want {target})");
    }
}
