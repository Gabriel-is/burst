//! Lesson 16: burst against PyTorch on the same inputs, every error measured against float64.
//! `cargo run --release --example vs_pytorch`

use burst::compare::*;
use burst::optim::{AdamW, Optimizer, Sgd};
use burst::Var;

struct Row {
    case: String,
    arrays: usize,
    numbers: usize,
    burst: f64,
    torch: f64,
    apart: f64,
}

/// Compare one set of burst results with the fixture's float32 and float64 arrays.
/// `keep` picks which entries of each array count (by the array's name).
fn row(
    fix: &Fixture,
    case: &str,
    label: &str,
    got: &[(String, Vec<f32>)],
    keep: impl Fn(&str, &[f64]) -> Vec<f64>,
) -> Row {
    let (mut b, mut t, mut a, mut n, mut arrays) = (0.0f64, 0.0f64, 0.0f64, 0, 0);
    for (name, g) in got {
        let g: Vec<f32> = keep(name, &g.iter().map(|&x| x as f64).collect::<Vec<_>>())
            .iter()
            .map(|&x| x as f32)
            .collect();
        if g.is_empty() {
            continue;
        }
        let truth = &keep(name, fix.values(&format!("{case}.f64.{name}")));
        let torch: Vec<f32> = keep(name, fix.values(&format!("{case}.f32.{name}")))
            .iter()
            .map(|&x| x as f32)
            .collect();
        let g = &g;
        b = b.max(rel_error(g, truth));
        t = t.max(rel_error(&torch, truth));
        a = a.max(rel_error(g, &torch.iter().map(|&x| x as f64).collect::<Vec<_>>()));
        n += g.len();
        arrays += 1;
    }
    Row {
        case: label.to_string(),
        arrays,
        numbers: n,
        burst: b,
        torch: t,
        apart: a,
    }
}

fn all(_: &str, v: &[f64]) -> Vec<f64> {
    v.to_vec()
}

/// Parameter index from a name like "p05" (None for "losses").
fn index(name: &str) -> Option<usize> {
    name.strip_prefix('p').and_then(|s| s.parse().ok())
}

fn no_kb(name: &str, v: &[f64]) -> Vec<f64> {
    match index(name) {
        Some(j) => without_key_bias(gpt_config(false), j, v),
        None => v.to_vec(),
    }
}

fn only_kb(name: &str, v: &[f64]) -> Vec<f64> {
    match index(name).and_then(|j| key_bias_range(gpt_config(false), j)) {
        Some(r) => v[r].to_vec(),
        None => vec![],
    }
}

fn grads(names: &[&str], vars: &[Var], loss: &Var) -> Vec<(String, Vec<f32>)> {
    let mut out = vec![("loss".to_string(), vec![loss.value().item()])];
    for (n, v) in names.iter().zip(vars) {
        out.push((format!("grad.{n}"), v.grad().unwrap().to_vec()));
    }
    out
}

fn main() {
    let fix = Fixture::bundled();
    let mut rows = vec![];

    let (x, y) = (Var::param(fix.tensor("ops.in.x")), Var::param(fix.tensor("ops.in.y")));
    let loss = ops_case(&x, &y, &fix.ids("ops.targets"));
    loss.backward();
    rows.push(row(&fix, "ops", "ops", &grads(&["x", "y"], &[x, y], &loss), all));

    let (x, w, b) = (
        Var::param(fix.tensor("norm.in.x")),
        Var::param(fix.tensor("norm.in.w")),
        Var::param(fix.tensor("norm.in.b")),
    );
    let loss = norm_case(&x, &w, &b, &fix.tensor("norm.r"));
    loss.backward();
    rows.push(row(
        &fix,
        "norm",
        "norm",
        &grads(&["x", "w", "b"], &[x, w, b], &loss),
        all,
    ));

    let (ids, tg) = (fix.ids("gpt.ids"), fix.ids("gpt.targets"));
    for (case, tied) in [("gpt", false), ("gpt_tied", true)] {
        let gpt = load_gpt(&fix, &format!("{case}.in."), tied);
        let loss = gpt.loss(&ids, &tg, 2, 6);
        loss.backward();
        let ps = gpt.parameters();
        let names: Vec<String> = (0..ps.len()).map(|j| format!("p{j:02}")).collect();
        let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        rows.push(row(&fix, case, case, &grads(&names, &ps, &loss), all));
    }

    for opt_name in ["adamw", "sgd"] {
        let gpt = load_gpt(&fix, "gpt.in.", false);
        let ps = gpt.parameters();
        let mut opt: Box<dyn Optimizer> = if opt_name == "adamw" {
            let mut o = AdamW::new(ps.clone(), 1e-2);
            o.weight_decay = 0.1;
            Box::new(o)
        } else {
            Box::new(Sgd::new(ps.clone(), 0.1, 0.9))
        };
        let mut losses = vec![];
        for _ in 0..5 {
            opt.zero_grad();
            let loss = gpt.loss(&ids, &tg, 2, 6);
            loss.backward();
            losses.push(loss.value().item());
            opt.step();
        }
        let mut got = vec![("losses".to_string(), losses)];
        for (j, p) in ps.iter().enumerate() {
            got.push((format!("p{j:02}"), p.value().to_vec()));
        }
        rows.push(row(
            &fix,
            opt_name,
            &format!("{opt_name}, key biases left out"),
            &got,
            no_kb,
        ));
        rows.push(row(
            &fix,
            opt_name,
            &format!("{opt_name}, key biases only"),
            &got,
            only_kb,
        ));
    }

    println!("| case | arrays | numbers | burst's worst error | PyTorch f32's worst error | burst vs PyTorch f32 |");
    println!("|---|---|---|---|---|---|");
    for r in rows {
        println!(
            "| {} | {} | {} | {:.1e} | {:.1e} | {:.1e} |",
            r.case, r.arrays, r.numbers, r.burst, r.torch, r.apart
        );
    }
}
