//! Lesson 3: autograd, on single numbers.
//!
//! Every [`Value`] remembers how it was made: which operation, from which inputs. Together
//! those records form the computation graph. `backward()` walks the graph from the output back
//! to the inputs, applying the chain rule at each step:
//!
//!   d(output)/d(input) = d(output)/d(this node) * d(this node)/d(input)
//!
//! and adding up the contributions when a value is used in more than one place.
//!
//! PyTorch's autograd does exactly this, with tensors instead of single numbers. That's what
//! the later lessons add.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use crate::rng::Rng;

#[derive(Clone, Copy, Debug)]
enum Op {
    Leaf,
    Add,
    Mul,
    Pow(f64),
    Exp,
    Ln,
    Tanh,
    Relu,
}

struct Node {
    data: f64,
    grad: f64,
    op: Op,
    inputs: Vec<Value>,
}

/// One number that remembers its history, so gradients can flow back through it.
/// Cloning a Value gives another handle to the same node, not a copy.
#[derive(Clone)]
pub struct Value(Rc<RefCell<Node>>);

impl Value {
    /// A leaf: a number you made directly (an input or a weight), not computed from others.
    pub fn new(data: f64) -> Value {
        Value::node(data, Op::Leaf, vec![])
    }

    fn node(data: f64, op: Op, inputs: Vec<Value>) -> Value {
        Value(Rc::new(RefCell::new(Node {
            data,
            grad: 0.0,
            op,
            inputs,
        })))
    }

    pub fn data(&self) -> f64 {
        self.0.borrow().data
    }

    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    pub fn set_data(&self, data: f64) {
        self.0.borrow_mut().data = data;
    }

    /// Gradients add up across backward() calls, just like PyTorch's .grad, so reset them
    /// before each training step.
    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = 0.0;
    }

    pub fn is_leaf(&self) -> bool {
        matches!(self.0.borrow().op, Op::Leaf)
    }

    fn add_grad(&self, g: f64) {
        self.0.borrow_mut().grad += g;
    }

    // ---------- operations ----------

    pub fn plus(&self, other: &Value) -> Value {
        Value::node(self.data() + other.data(), Op::Add, vec![self.clone(), other.clone()])
    }

    pub fn times(&self, other: &Value) -> Value {
        Value::node(self.data() * other.data(), Op::Mul, vec![self.clone(), other.clone()])
    }

    pub fn powf(&self, p: f64) -> Value {
        Value::node(self.data().powf(p), Op::Pow(p), vec![self.clone()])
    }

    pub fn exp(&self) -> Value {
        Value::node(self.data().exp(), Op::Exp, vec![self.clone()])
    }

    pub fn ln(&self) -> Value {
        Value::node(self.data().ln(), Op::Ln, vec![self.clone()])
    }

    pub fn tanh(&self) -> Value {
        Value::node(self.data().tanh(), Op::Tanh, vec![self.clone()])
    }

    pub fn relu(&self) -> Value {
        Value::node(self.data().max(0.0), Op::Relu, vec![self.clone()])
    }

    // These need no backward rules of their own: they're built from the ones above.
    pub fn negate(&self) -> Value {
        self.times(&Value::new(-1.0))
    }

    pub fn minus(&self, other: &Value) -> Value {
        self.plus(&other.negate())
    }

    pub fn divide(&self, other: &Value) -> Value {
        self.times(&other.powf(-1.0))
    }

    // ---------- backward ----------

    /// Every node this one depends on, ordered so each node comes after all its inputs.
    fn topo_order(&self) -> Vec<Value> {
        fn visit(v: &Value, seen: &mut HashSet<*const RefCell<Node>>, order: &mut Vec<Value>) {
            if seen.insert(Rc::as_ptr(&v.0)) {
                for input in &v.0.borrow().inputs {
                    visit(input, seen, order);
                }
                order.push(v.clone());
            }
        }
        let mut order = Vec::new();
        visit(self, &mut HashSet::new(), &mut order);
        order
    }

    /// Fill in d(self)/d(x) for every value x this one was computed from.
    ///
    /// Like PyTorch: leaves accumulate (+=) across calls; intermediate results start fresh
    /// each call (PyTorch doesn't keep their gradients at all unless asked).
    pub fn backward(&self) {
        let order = self.topo_order();
        for v in &order {
            if !v.is_leaf() {
                v.zero_grad();
            }
        }
        self.add_grad(1.0); // d(self)/d(self) = 1

        // Outputs first, so a node's gradient is complete before it's passed on.
        for v in order.iter().rev() {
            let node = v.0.borrow();
            let g = node.grad;
            match node.op {
                Op::Leaf => {}
                Op::Add => {
                    // d(a+b)/da = 1, d(a+b)/db = 1
                    node.inputs[0].add_grad(g);
                    node.inputs[1].add_grad(g);
                }
                Op::Mul => {
                    // d(a*b)/da = b, d(a*b)/db = a
                    let (a, b) = (&node.inputs[0], &node.inputs[1]);
                    let (da, db) = (b.data(), a.data());
                    a.add_grad(g * da);
                    b.add_grad(g * db);
                }
                Op::Pow(p) => {
                    // d(a^p)/da = p * a^(p-1)
                    let a = &node.inputs[0];
                    a.add_grad(g * p * a.data().powf(p - 1.0));
                }
                Op::Exp => {
                    // d(e^a)/da = e^a, which is this node's own value
                    node.inputs[0].add_grad(g * node.data);
                }
                Op::Ln => {
                    // d(ln a)/da = 1/a
                    let a = &node.inputs[0];
                    a.add_grad(g / a.data());
                }
                Op::Tanh => {
                    // d(tanh a)/da = 1 - tanh(a)^2
                    node.inputs[0].add_grad(g * (1.0 - node.data * node.data));
                }
                Op::Relu => {
                    // slope 1 where it was positive, 0 elsewhere (PyTorch also uses 0 at exactly 0)
                    let a = &node.inputs[0];
                    a.add_grad(if a.data() > 0.0 { g } else { 0.0 });
                }
            }
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.0.borrow();
        write!(f, "Value(data={}, grad={}, op={:?})", n.data, n.grad, n.op)
    }
}

// Let `a + b`, `a * 2.0` and so on work for Values and &Values.
macro_rules! operator {
    ($trait:ident, $method:ident, $inherent:ident) => {
        impl std::ops::$trait<&Value> for &Value {
            type Output = Value;
            fn $method(self, rhs: &Value) -> Value {
                self.$inherent(rhs)
            }
        }
        impl std::ops::$trait<Value> for Value {
            type Output = Value;
            fn $method(self, rhs: Value) -> Value {
                self.$inherent(&rhs)
            }
        }
        impl std::ops::$trait<&Value> for Value {
            type Output = Value;
            fn $method(self, rhs: &Value) -> Value {
                self.$inherent(rhs)
            }
        }
        impl std::ops::$trait<Value> for &Value {
            type Output = Value;
            fn $method(self, rhs: Value) -> Value {
                self.$inherent(&rhs)
            }
        }
        impl std::ops::$trait<f64> for &Value {
            type Output = Value;
            fn $method(self, rhs: f64) -> Value {
                self.$inherent(&Value::new(rhs))
            }
        }
        impl std::ops::$trait<f64> for Value {
            type Output = Value;
            fn $method(self, rhs: f64) -> Value {
                self.$inherent(&Value::new(rhs))
            }
        }
    };
}

operator!(Add, add, plus);
operator!(Sub, sub, minus);
operator!(Mul, mul, times);
operator!(Div, div, divide);

impl std::ops::Neg for &Value {
    type Output = Value;
    fn neg(self) -> Value {
        self.negate()
    }
}

impl std::ops::Neg for Value {
    type Output = Value;
    fn neg(self) -> Value {
        self.negate()
    }
}

// ---------- a tiny neural network made of Values ----------

/// One neuron: a weighted sum of its inputs plus a bias, optionally squashed by tanh.
pub struct Neuron {
    weights: Vec<Value>,
    bias: Value,
    squash: bool,
}

impl Neuron {
    pub fn new(inputs: usize, squash: bool, rng: &mut Rng) -> Neuron {
        Neuron {
            weights: (0..inputs).map(|_| Value::new(rng.range(-1.0, 1.0))).collect(),
            bias: Value::new(0.0),
            squash,
        }
    }

    pub fn forward(&self, x: &[Value]) -> Value {
        let sum = self
            .weights
            .iter()
            .zip(x)
            .fold(self.bias.clone(), |acc, (w, xi)| acc + w * xi);
        if self.squash {
            sum.tanh()
        } else {
            sum
        }
    }
}

/// A multi-layer perceptron: layers of neurons, tanh on every layer but the last.
/// `Mlp::new(&[2, 4, 1], ..)` = 2 inputs, 4 hidden neurons, 1 output.
pub struct Mlp {
    layers: Vec<Vec<Neuron>>,
}

impl Mlp {
    pub fn new(sizes: &[usize], rng: &mut Rng) -> Mlp {
        let last = sizes.len() - 2;
        let layers = (0..sizes.len() - 1)
            .map(|l| {
                (0..sizes[l + 1])
                    .map(|_| Neuron::new(sizes[l], l != last, rng))
                    .collect()
            })
            .collect();
        Mlp { layers }
    }

    pub fn forward(&self, x: &[Value]) -> Vec<Value> {
        self.layers.iter().fold(x.to_vec(), |acts, layer| {
            layer.iter().map(|n| n.forward(&acts)).collect()
        })
    }

    /// Every adjustable number in the network: what training changes.
    pub fn parameters(&self) -> Vec<Value> {
        self.layers
            .iter()
            .flatten()
            .flat_map(|n| n.weights.iter().cloned().chain(std::iter::once(n.bias.clone())))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_rule_by_hand() {
        // f = (a*b + c)^2, a=2, b=-3, c=10: a*b + c = 4, f = 16
        let (a, b, c) = (Value::new(2.0), Value::new(-3.0), Value::new(10.0));
        let f = (&a * &b + &c).powf(2.0);
        f.backward();
        assert_eq!(f.data(), 16.0);
        // df/d(inner) = 2*4 = 8; then da = 8*b, db = 8*a, dc = 8
        assert_eq!(a.grad(), -24.0);
        assert_eq!(b.grad(), 16.0);
        assert_eq!(c.grad(), 8.0);
    }

    #[test]
    fn a_value_used_twice_gets_both_contributions() {
        let a = Value::new(3.0);
        let f = &a * &a + &a; // a^2 + a, so df/da = 2a + 1 = 7
        f.backward();
        assert_eq!(a.grad(), 7.0);
    }

    #[test]
    fn leaf_gradients_accumulate_like_pytorch() {
        let a = Value::new(3.0);
        let f = &a * 2.0;
        f.backward();
        f.backward();
        assert_eq!(a.grad(), 4.0); // 2 + 2: forgot zero_grad, same as in PyTorch
        a.zero_grad();
        f.backward();
        assert_eq!(a.grad(), 2.0);
    }

    /// Check every backward rule against the definition of a derivative:
    /// df/dx ~ (f(x + h) - f(x - h)) / 2h for a small h.
    #[test]
    fn gradients_match_finite_differences() {
        fn f(x: &Value, y: &Value) -> Value {
            (x * y + x.powf(2.0)).tanh() * y.exp() / (y + 3.0) - (x - y).relu() + (x.powf(2.0) + 1.0).ln()
        }
        let h = 1e-6;
        for &(x0, y0) in &[(0.5, 0.25), (-1.2, 0.7), (2.0, -0.4), (0.3, 1.9)] {
            let (x, y) = (Value::new(x0), Value::new(y0));
            f(&x, &y).backward();
            let at = |xv: f64, yv: f64| f(&Value::new(xv), &Value::new(yv)).data();
            let dx = (at(x0 + h, y0) - at(x0 - h, y0)) / (2.0 * h);
            let dy = (at(x0, y0 + h) - at(x0, y0 - h)) / (2.0 * h);
            assert!(
                (x.grad() - dx).abs() < 1e-6,
                "df/dx at ({x0}, {y0}): backward {} vs numeric {dx}",
                x.grad()
            );
            assert!(
                (y.grad() - dy).abs() < 1e-6,
                "df/dy at ({x0}, {y0}): backward {} vs numeric {dy}",
                y.grad()
            );
        }
    }

    #[test]
    fn mlp_learns_xor() {
        let mut rng = Rng::new(0);
        let net = Mlp::new(&[2, 4, 1], &mut rng);
        let data = [
            ([0.0, 0.0], 0.0),
            ([0.0, 1.0], 1.0),
            ([1.0, 0.0], 1.0),
            ([1.0, 1.0], 0.0),
        ];
        let mut loss = f64::INFINITY;
        for _ in 0..2000 {
            let total = data.iter().fold(Value::new(0.0), |acc, (x, target)| {
                let out = &net.forward(&[Value::new(x[0]), Value::new(x[1])])[0];
                acc + (out - *target).powf(2.0)
            });
            for p in net.parameters() {
                p.zero_grad();
            }
            total.backward();
            for p in net.parameters() {
                p.set_data(p.data() - 0.05 * p.grad());
            }
            loss = total.data();
        }
        assert!(loss < 0.01, "XOR loss still {loss} after training");
    }
}
