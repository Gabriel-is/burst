//! Lesson 16: side by side with PyTorch.
//!
//! `pytorch/reference.py` ran each case in PyTorch float32 and float64 and saved everything to
//! `tests/fixtures/pytorch.txt`. Here burst runs the same cases from the same inputs. Every
//! answer is measured against PyTorch float64 (the truth, to about 16 digits), so the tests ask
//! two things: does burst agree with PyTorch, and is it at least as close to the truth?

use burst::compare::*;
use burst::optim::{AdamW, Optimizer, Sgd};
use burst::{Tensor, Var};

/// The worst error over a whole case, for burst and for PyTorch float32.
#[derive(Default)]
struct Worst {
    ours: f64,
    theirs: f64,
}

impl Worst {
    /// Every array must be within 2e-6 of the truth (about 30 float32 steps at 1).
    fn add(&mut self, case: &str, name: &str, got: &[f32], truth: &[f64], torch: &[f32]) {
        let (ours, theirs) = (rel_error(got, truth), rel_error(torch, truth));
        assert!(ours <= 2e-6, "{case}.{name}: burst is {ours:.1e} from the truth");
        self.ours = self.ours.max(ours);
        self.theirs = self.theirs.max(theirs);
    }

    fn compare(&mut self, fix: &Fixture, case: &str, name: &str, got: &[f32]) {
        self.add(
            case,
            name,
            got,
            fix.values(&format!("{case}.f64.{name}")),
            fix.floats(&format!("{case}.f32.{name}")),
        );
    }

    /// And over the whole case, burst's worst may be at most twice PyTorch's worst. Array by
    /// array that would be too strict: where PyTorch happens to land 1 step from the truth and
    /// burst 3, both are just rounding.
    fn finish(&self, case: &str) {
        assert!(
            self.ours <= 2.0 * self.theirs,
            "{case}: burst's worst {:.1e} vs PyTorch's {:.1e}",
            self.ours,
            self.theirs
        );
    }
}

fn check_grads(fix: &Fixture, case: &str, loss: &Var, vars: &[(&str, &Var)]) {
    let mut w = Worst::default();
    w.compare(fix, case, "loss", &[loss.value().item()]);
    for (n, v) in vars {
        w.compare(fix, case, &format!("grad.{n}"), &v.grad().unwrap().to_vec());
    }
    w.finish(case);
}

#[test]
fn float32_inputs_read_back_exactly() {
    // PyTorch's float32 inputs were written in the fewest digits that round back to the same
    // float32 (at most 9), so burst starts from the very same bits and every difference comes
    // from the arithmetic, not from copying the inputs. Writing them back out the shortest way
    // gives the same number again.
    let fix = Fixture::bundled();
    for name in ["ops.in.x", "norm.in.x", "gpt.in.p04", "gpt.f32.grad.p04"] {
        for &v in fix.floats(name) {
            assert_eq!(format!("{v:e}").parse::<f32>().unwrap().to_bits(), v.to_bits());
            let digits = format!("{v:e}")
                .split('e')
                .next()
                .unwrap()
                .chars()
                .filter(|c| c.is_ascii_digit())
                .count();
            assert!(digits <= 9, "{name}: {v} needs {digits} digits");
        }
    }
    assert_eq!(fix.shape("gpt.in.p04"), &[24, 8]);
}

#[test]
fn element_wise_ops_broadcasting_and_cross_entropy() {
    let fix = Fixture::bundled();
    let (x, y) = (Var::param(fix.tensor("ops.in.x")), Var::param(fix.tensor("ops.in.y")));
    let loss = ops_case(&x, &y, &fix.ids("ops.targets"));
    loss.backward();
    check_grads(&fix, "ops", &loss, &[("x", &x), ("y", &y)]);
}

#[test]
fn layer_norm_and_both_gelus() {
    let fix = Fixture::bundled();
    let (x, w, b) = (
        Var::param(fix.tensor("norm.in.x")),
        Var::param(fix.tensor("norm.in.w")),
        Var::param(fix.tensor("norm.in.b")),
    );
    let loss = norm_case(&x, &w, &b, &fix.tensor("norm.r"));
    loss.backward();
    check_grads(&fix, "norm", &loss, &[("x", &x), ("w", &w), ("b", &b)]);
}

fn gpt_grads(case: &str, tied: bool) {
    let fix = Fixture::bundled();
    let gpt = load_gpt(&fix, &format!("{case}.in."), tied);
    let loss = gpt.loss(&fix.ids("gpt.ids"), &fix.ids("gpt.targets"), 2, 6);
    loss.backward();
    let ps = gpt.parameters();
    assert_eq!(ps.len(), if tied { 28 } else { 30 });
    let mut w = Worst::default();
    w.compare(&fix, case, "loss", &[loss.value().item()]);
    for (j, p) in ps.iter().enumerate() {
        w.compare(&fix, case, &format!("grad.p{j:02}"), &p.grad().unwrap().to_vec());
    }
    w.finish(case);
}

#[test]
fn a_whole_gpt_every_gradient() {
    gpt_grads("gpt", false);
}

#[test]
fn a_whole_gpt_with_a_tied_head() {
    // The token table is used twice (looked up at the input, multiplied at the output), so its
    // gradient is the sum of two paths. A mistake in adding them would show up here.
    gpt_grads("gpt_tied", true);
}

fn train(opt_name: &str) -> (Vec<Var>, Vec<f32>, Vec<Vec<f32>>) {
    let fix = Fixture::bundled();
    let gpt = load_gpt(&fix, "gpt.in.", false);
    let ps = gpt.parameters();
    let start = ps.iter().map(|p| p.value().to_vec()).collect();
    let mut opt: Box<dyn Optimizer> = if opt_name == "adamw" {
        let mut o = AdamW::new(ps.clone(), 1e-2);
        o.weight_decay = 0.1;
        Box::new(o)
    } else {
        Box::new(Sgd::new(ps.clone(), 0.1, 0.9))
    };
    let (ids, tg) = (fix.ids("gpt.ids"), fix.ids("gpt.targets"));
    let mut losses = vec![];
    for _ in 0..5 {
        opt.zero_grad();
        let loss = gpt.loss(&ids, &tg, 2, 6);
        loss.backward();
        losses.push(loss.value().item());
        opt.step();
    }
    (ps, losses, start)
}

fn check_training(opt_name: &str) {
    let fix = Fixture::bundled();
    let cfg = gpt_config(false);
    let (ps, losses, _) = train(opt_name);
    let mut w = Worst::default();
    w.compare(&fix, opt_name, "losses", &losses);
    for (j, p) in ps.iter().enumerate() {
        let name = format!("p{j:02}");
        let got = without_key_bias(cfg, j, &p.value().to_vec());
        let truth = without_key_bias(cfg, j, fix.values(&format!("{opt_name}.f64.{name}")));
        let torch = without_key_bias(cfg, j, fix.floats(&format!("{opt_name}.f32.{name}")));
        w.add(opt_name, &name, &got, &truth, &torch);
    }
    w.finish(opt_name);
}

#[test]
fn five_adamw_steps_match_torch_optim_adamw() {
    check_training("adamw");
}

#[test]
fn five_sgd_momentum_steps_match_torch_optim_sgd() {
    check_training("sgd");
}

/// Total distance the key biases moved from their start, over both blocks.
fn key_bias_travel(cfg: burst::gpt::Config, start: &[Vec<f32>], end: impl Fn(usize) -> Vec<f64>) -> f64 {
    (0..start.len())
        .filter_map(|j| key_bias_range(cfg, j).map(|r| (j, r)))
        .map(|(j, r)| r.map(|i| (end(j)[i] - start[j][i] as f64).abs()).sum::<f64>())
        .sum()
}

#[test]
fn key_bias_gradients_are_rounding_noise() {
    // In exact arithmetic the key biases' gradient is 0 (see key_bias_range). PyTorch float64
    // gets about 1e-17; burst's float32 gets about 1e-9: noise in the 9th digit of numbers of
    // size 1, 6 or 7 orders of magnitude below the query biases right next to them.
    let fix = Fixture::bundled();
    let cfg = gpt_config(false);
    let gpt = load_gpt(&fix, "gpt.in.", false);
    gpt.loss(&fix.ids("gpt.ids"), &fix.ids("gpt.targets"), 2, 6).backward();
    for j in [5, 17] {
        let r = key_bias_range(cfg, j).unwrap();
        let g = gpt.parameters()[j].grad().unwrap().to_vec();
        let truth = fix.values(&format!("gpt.f64.grad.p{j:02}"));
        let query = truth[..8].iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        assert!(query > 1e-3, "p{j}: the query biases should have a real gradient");
        assert!(
            truth[r.clone()].iter().all(|v| v.abs() < 1e-15),
            "p{j}: float64 key-bias gradient not ~0"
        );
        assert!(
            g[r].iter().all(|v| v.abs() < 1e-7),
            "p{j}: float32 key-bias gradient bigger than noise"
        );
    }
}

#[test]
fn adamw_turns_that_noise_into_steps_and_sgd_does_not() {
    // AdamW divides each gradient by its own running size, √v + eps. In float64 the noise
    // (1e-17) is far below eps (1e-8), so the step is ~0 and the key biases only feel the weight
    // decay. In float32 the noise (1e-9) is close to eps, so it is blown up into steps of up to
    // about lr. burst and PyTorch float32 both do this, by different random amounts, which is
    // why the comparisons above leave the key biases out. SGD's step is lr · gradient, so noise
    // stays noise.
    let fix = Fixture::bundled();
    let cfg = gpt_config(false);
    let (_, _, start) = train("adamw");
    let (ps, _, _) = train("adamw");
    let burst = key_bias_travel(cfg, &start, |j| {
        ps[j].value().to_vec().iter().map(|&x| x as f64).collect()
    });
    let torch32 = key_bias_travel(cfg, &start, |j| fix.values(&format!("adamw.f32.p{j:02}")).to_vec());
    let torch64 = key_bias_travel(cfg, &start, |j| fix.values(&format!("adamw.f64.p{j:02}")).to_vec());
    assert!(
        burst > 5.0 * torch64 && torch32 > 5.0 * torch64,
        "travel: burst {burst}, torch32 {torch32}, torch64 {torch64}"
    );
    let (sp, _, sstart) = train("sgd");
    let sgd = key_bias_travel(cfg, &sstart, |j| {
        sp[j].value().to_vec().iter().map(|&x| x as f64).collect()
    });
    assert!(sgd < 1e-6, "SGD moved the key biases by {sgd}");
}

#[test]
fn where_burst_and_pytorch_differ_a_parameter_with_no_gradient() {
    // PyTorch's AdamW skips a parameter whose .grad is None completely, weight decay included
    // (the fixture: it stays at exactly 2). burst's AdamW still decays it (lesson 4's choice:
    // "decoupled" decay that doesn't depend on the gradient). Only matters for a parameter the
    // loss never touched in a step, like an expert no token was routed to (lesson 8).
    let fix = Fixture::bundled();
    assert_eq!(fix.values("nograd.after"), &[2.0, 2.0, 2.0]);
    let p = Var::param(Tensor::full(&[3], 2.0));
    let mut opt = AdamW::new(vec![p.clone()], 0.1);
    opt.step();
    assert_eq!(p.value().to_vec(), vec![2.0 * (1.0 - 0.1 * 0.01); 3]);
}
