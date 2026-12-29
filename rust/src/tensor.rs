//! Lessons 1-2: the tensor.
//!
//! A tensor is NOT a nested array. It is:
//!   1. **storage**: one flat buffer of numbers,
//!   2. **shape**: how many entries along each dimension,
//!   3. **strides**: how far to jump in the buffer to take one step along each dimension,
//!   4. **offset**: where in the buffer element [0, 0, ...] lives.
//!
//! Element [i, j] lives at `offset + i*strides[0] + j*strides[1]`.
//!
//! Transpose, slicing and broadcasting only change shape, strides and offset. No numbers move,
//! which is why they're instant in PyTorch. It's also where PyTorch's surprises come from:
//! "not contiguous" errors, views that write into the original, and broadcast views you
//! can't write to.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

#[derive(Clone)]
pub struct Tensor {
    /// Shared by every view of the same data. Rc = shared ownership, RefCell = writable.
    storage: Rc<RefCell<Vec<f32>>>,
    /// Bumped on every write. Shared by all views, like the buffer. Autograd checks it to catch
    /// "you changed a number I saved for the backward pass" (lesson 4).
    version: Rc<Cell<u64>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
}

/// Strides for a freshly made tensor, laid out row by row ("row-major", PyTorch's default).
/// Shape [2, 3, 4] gives strides [12, 4, 1]: the last dimension is next-door neighbours.
pub fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![0; shape.len()];
    let mut step = 1;
    for d in (0..shape.len()).rev() {
        strides[d] = step;
        step *= shape[d];
    }
    strides
}

/// Stepping through `shape` in order with these strides walks memory in order, with no gaps
/// or repeats. Size-1 dims are ignored (you never step along them), as in PyTorch.
fn in_order(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1;
    for d in (0..shape.len()).rev() {
        if shape[d] == 1 {
            continue;
        }
        if strides[d] != expected {
            return false;
        }
        expected *= shape[d];
    }
    true
}

/// The shape two tensors broadcast to. Line the shapes up from the right; each pair of sizes
/// must be equal, or one of them must be 1 (which then stretches). Missing dims count as 1.
/// [2, 3] with [3] gives [2, 3]; [3, 1] with [1, 4] gives [3, 4].
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Vec<usize> {
    let n = a.len().max(b.len());
    let size_at = |s: &[usize], i: usize| if i < n - s.len() { 1 } else { s[i - (n - s.len())] };
    (0..n)
        .map(|i| match (size_at(a, i), size_at(b, i)) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            (x, y) => panic!("can't broadcast shapes {a:?} and {b:?}: sizes {x} and {y} clash"),
        })
        .collect()
}

/// Add numbers by splitting the list in half, summing each half, then adding the two.
///
/// **Why left to right fails.** Once the running total is big, each small number lands between
/// two representable floats and is rounded to one of them. Adding 2^24 = 16,777,216 copies of
/// 0.1 should total 1,677,721.6; left to right gives **1,935,089**, which is **15.3% too high**.
///
/// Too *high*, which is the part worth understanding: between 2^20 and 2^21 the gap between
/// neighbouring floats is 0.125, and 0.1 is more than half of that, so every addition rounds up
/// to a full 0.125 rather than down to nothing. The sum drifts upward until the gap reaches 0.25
/// at 2^21 — where 0.1 is now *less* than half a gap, every addition rounds to nothing, and the
/// accumulator stops for good at 2,097,152.
///
/// It does not get that far here. Reaching 2^21 takes 18,073,720 additions and this sum has
/// 16,777,216, so 2,097,152 is the answer to a longer computation, not to this one. (Quoting it
/// for this one is an easy mistake and overstates the error by ten points.)
///
/// **Why pairs work.** Halving keeps the partial sums similar in size, so the error grows like
/// log(n) instead of n: the same 16.7 million numbers come to 1,677,721.8, which is 0.0000089%
/// out. PyTorch's CPU sum does a version of this. It is also why the same sum can differ in its
/// last digits between CPU and GPU — different grouping, different rounding.
///
/// Every figure above is pinned by `tests/lesson5.rs`, including the 18,073,720. The percentages
/// are against the decimal baseline 1,677,721.6; the exact f32 total is 1,677,721.625, because
/// 0.1 is not 0.1 in f32 either, and being the larger baseline it gives the slightly smaller
/// overshoot (15.340291% against 15.340292%).
pub fn pairwise_sum(xs: &[f32]) -> f32 {
    if xs.len() <= 8 {
        return xs.iter().sum();
    }
    let mid = xs.len() / 2;
    pairwise_sum(&xs[..mid]) + pairwise_sum(&xs[mid..])
}

impl Tensor {
    // ---------- making tensors ----------

    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            n,
            "{} numbers can't fill shape {shape:?} ({n} slots)",
            data.len()
        );
        Tensor {
            storage: Rc::new(RefCell::new(data)),
            version: Rc::new(Cell::new(0)),
            shape: shape.to_vec(),
            strides: contiguous_strides(shape),
            offset: 0,
        }
    }

    pub fn full(shape: &[usize], value: f32) -> Tensor {
        Tensor::from_vec(vec![value; shape.iter().product()], shape)
    }

    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor::full(shape, 0.0)
    }

    pub fn ones(shape: &[usize]) -> Tensor {
        Tensor::full(shape, 1.0)
    }

    /// 0, 1, 2, ..., n-1 as a 1-D tensor.
    pub fn arange(n: usize) -> Tensor {
        Tensor::from_vec((0..n).map(|i| i as f32).collect(), &[n])
    }

    /// Uniform random numbers in [lo, hi), from a seeded generator.
    pub fn rand(shape: &[usize], lo: f32, hi: f32, rng: &mut crate::rng::Rng) -> Tensor {
        let n = shape.iter().product();
        Tensor::from_vec((0..n).map(|_| rng.range(lo as f64, hi as f64) as f32).collect(), shape)
    }

    /// A 0-dimensional tensor holding one number. Its shape is [] (and [].product() = 1).
    pub fn scalar(value: f32) -> Tensor {
        Tensor::from_vec(vec![value], &[])
    }

    // ---------- looking at a tensor ----------

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    /// How many times this buffer has been written to since it was made.
    pub fn version(&self) -> u64 {
        self.version.get()
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// True if both tensors read and write the same buffer (one is a view of the other).
    pub fn shares_storage_with(&self, other: &Tensor) -> bool {
        Rc::ptr_eq(&self.storage, &other.storage)
    }

    /// Contiguous = stepping through the elements in order walks the buffer in order with no
    /// gaps or repeats. Size-1 dims are ignored (you never step along them), as in PyTorch.
    pub fn is_contiguous(&self) -> bool {
        in_order(&self.shape, &self.strides)
    }

    /// Lesson 13: the elements as a slice of the buffer, with no copy, if they're in order.
    pub(crate) fn in_order(&self) -> Option<std::cell::Ref<'_, [f32]>> {
        let (o, n) = (self.offset, self.numel());
        self.is_contiguous()
            .then(|| std::cell::Ref::map(self.storage.borrow(), |v| &v[o..o + n]))
    }

    /// Lesson 13: if this is a transpose of the last two dims of an in-order tensor (like
    /// `w.t()`), that tensor's elements as a slice, with no copy. The GPU reads it as is.
    pub(crate) fn transposed_in_order(&self) -> Option<std::cell::Ref<'_, [f32]>> {
        let nd = self.ndim();
        if nd < 2 {
            return None;
        }
        let (mut shape, mut strides) = (self.shape.clone(), self.strides.clone());
        shape.swap(nd - 2, nd - 1);
        strides.swap(nd - 2, nd - 1);
        let (o, n) = (self.offset, self.numel());
        in_order(&shape, &strides).then(|| std::cell::Ref::map(self.storage.borrow(), |v| &v[o..o + n]))
    }

    fn storage_index(&self, index: &[usize]) -> usize {
        assert_eq!(
            index.len(),
            self.ndim(),
            "index {index:?} has {} coordinates but the tensor has {} dimensions",
            index.len(),
            self.ndim()
        );
        let mut pos = self.offset;
        for d in 0..index.len() {
            assert!(
                index[d] < self.shape[d],
                "index {index:?} is out of bounds for shape {:?}",
                self.shape
            );
            pos += index[d] * self.strides[d];
        }
        pos
    }

    pub fn get(&self, index: &[usize]) -> f32 {
        self.storage.borrow()[self.storage_index(index)]
    }

    /// Write one element. If this is a view, the original sees the change too: same buffer.
    pub fn set(&self, index: &[usize], value: f32) {
        let broadcast = self.shape.iter().zip(&self.strides).any(|(&n, &s)| n > 1 && s == 0);
        assert!(
            !broadcast,
            "can't write to a broadcast view: a stride is 0, so one stored number stands for many \
             elements and writing it would change them all. PyTorch refuses this too. \
             Call .contiguous() first to get a real copy."
        );
        let i = self.storage_index(index);
        self.storage.borrow_mut()[i] = value;
        self.version.set(self.version.get() + 1);
    }

    /// The single number in a one-element tensor.
    pub fn item(&self) -> f32 {
        assert_eq!(
            self.numel(),
            1,
            "item() needs exactly one element, this has {}",
            self.numel()
        );
        self.storage.borrow()[self.offset]
    }

    /// Where each element lives in the buffer, in logical (row-by-row) order. Works for any
    /// strides, so it's how every op reads a view without caring how it's laid out.
    fn storage_positions(&self) -> Vec<usize> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        // An odometer: bump the last digit; when it rolls over, reset it and bump the next.
        let mut index = vec![0usize; self.ndim()];
        let mut pos = self.offset;
        for _ in 0..n {
            out.push(pos);
            for d in (0..self.ndim()).rev() {
                index[d] += 1;
                pos += self.strides[d];
                if index[d] < self.shape[d] {
                    break;
                }
                pos -= self.strides[d] * self.shape[d];
                index[d] = 0;
            }
        }
        out
    }

    /// Lesson 7: walk a tensor one row (last dimension) at a time instead of one element at a
    /// time. Returns where each row starts in the buffer, the row length and the step between
    /// its elements. The inner loop over a row is then a plain loop the compiler can speed up.
    fn rows(&self) -> (Vec<usize>, usize, usize) {
        if self.ndim() == 0 {
            return (vec![self.offset], 1, 0);
        }
        let last = self.ndim() - 1;
        if self.numel() == 0 {
            return (vec![], self.shape[last], self.strides[last]);
        }
        (
            self.narrow(last, 0, 1).storage_positions(),
            self.shape[last],
            self.strides[last],
        )
    }

    /// All elements, in order, as a plain Vec (always a copy).
    pub fn to_vec(&self) -> Vec<f32> {
        let s = self.storage.borrow();
        if self.is_contiguous() {
            return s[self.offset..self.offset + self.numel()].to_vec();
        }
        let (starts, len, step) = self.rows();
        let mut out = Vec::with_capacity(self.numel());
        for st in starts {
            out.extend((0..len).map(|j| s[st + j * step]));
        }
        out
    }

    // ---------- views: new shape/strides/offset, same buffer ----------

    fn view_of(&self, shape: Vec<usize>, strides: Vec<usize>, offset: usize) -> Tensor {
        Tensor {
            storage: Rc::clone(&self.storage),
            version: Rc::clone(&self.version),
            shape,
            strides,
            offset,
        }
    }

    /// Swap two dimensions. Swaps their sizes and strides; no data moves.
    pub fn transpose(&self, d0: usize, d1: usize) -> Tensor {
        assert!(
            d0 < self.ndim() && d1 < self.ndim(),
            "transpose({d0}, {d1}) on a {}-D tensor",
            self.ndim()
        );
        let (mut shape, mut strides) = (self.shape.clone(), self.strides.clone());
        shape.swap(d0, d1);
        strides.swap(d0, d1);
        self.view_of(shape, strides, self.offset)
    }

    /// Matrix transpose (2-D only).
    pub fn t(&self) -> Tensor {
        assert_eq!(self.ndim(), 2, "t() is for 2-D tensors; use transpose() or permute()");
        self.transpose(0, 1)
    }

    /// Reorder all dimensions. permute(&[2, 0, 1]) puts the old dim 2 first.
    pub fn permute(&self, dims: &[usize]) -> Tensor {
        let mut sorted = dims.to_vec();
        sorted.sort_unstable();
        assert!(
            sorted == (0..self.ndim()).collect::<Vec<_>>(),
            "permute({dims:?}) must list each of the {} dims exactly once",
            self.ndim()
        );
        let shape = dims.iter().map(|&d| self.shape[d]).collect();
        let strides = dims.iter().map(|&d| self.strides[d]).collect();
        self.view_of(shape, strides, self.offset)
    }

    /// Keep `len` entries of dimension `dim`, starting at `start` (PyTorch's narrow, or x[2:5]).
    /// Just moves the offset forward and shrinks one size.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Tensor {
        assert!(dim < self.ndim(), "narrow: no dimension {dim}");
        assert!(
            start + len <= self.shape[dim],
            "narrow: {start}..{} is past size {}",
            start + len,
            self.shape[dim]
        );
        let mut shape = self.shape.clone();
        shape[dim] = len;
        self.view_of(shape, self.strides.clone(), self.offset + start * self.strides[dim])
    }

    /// Same numbers, new shape, no copy. Only possible when the data is in order (contiguous).
    pub fn view(&self, shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        assert_eq!(
            n,
            self.numel(),
            "view: shape {shape:?} has {n} elements but the tensor has {}",
            self.numel()
        );
        assert!(
            self.is_contiguous(),
            "view: this tensor isn't contiguous (its elements aren't in order in the buffer), so it \
             can't take a new shape without copying. PyTorch gives the same error. Use reshape(), \
             which copies when it has to, or contiguous().view()."
        );
        self.view_of(shape.to_vec(), contiguous_strides(shape), self.offset)
    }

    /// Like view, but copies first if it must. So you can't tell from the result whether it
    /// shares storage with the input: a famous PyTorch gotcha (check shares_storage_with).
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        if self.is_contiguous() {
            self.view(shape)
        } else {
            self.contiguous().view(shape)
        }
    }

    /// The same tensor laid out in order. Free if it already is, otherwise a fresh copy.
    pub fn contiguous(&self) -> Tensor {
        if self.is_contiguous() {
            self.clone()
        } else {
            Tensor::from_vec(self.to_vec(), &self.shape)
        }
    }

    /// Broadcasting as a view: a size-1 dim (or a missing leading dim) is stretched by giving
    /// it stride 0, so every step along it reads the same number again. No copying at all.
    pub fn expand(&self, shape: &[usize]) -> Tensor {
        assert!(
            shape.len() >= self.ndim(),
            "expand: can't go from {:?} down to {shape:?}",
            self.shape
        );
        let extra = shape.len() - self.ndim();
        let strides = (0..shape.len())
            .map(|d| {
                if d < extra {
                    return 0; // a new leading dim: every step re-reads the same data
                }
                let (n, s) = (self.shape[d - extra], self.strides[d - extra]);
                if n == shape[d] {
                    s
                } else if n == 1 {
                    0
                } else {
                    panic!(
                        "expand: dimension {} has size {n}; only size-1 dims can stretch to {}",
                        d - extra,
                        shape[d]
                    )
                }
            })
            .collect();
        self.view_of(shape.to_vec(), strides, self.offset)
    }

    // ---------- math: these make new tensors ----------

    /// Apply f to every element.
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor::from_vec(self.to_vec().into_iter().map(f).collect(), &self.shape)
    }

    /// Combine two tensors element by element, broadcasting them to a common shape first.
    /// This is the whole of broadcasting: expand both (stride-0 views), then walk them together.
    pub fn zip_with(&self, other: &Tensor, f: impl Fn(f32, f32) -> f32) -> Tensor {
        let shape = broadcast_shapes(&self.shape, &other.shape);
        let (a, b) = (self.expand(&shape), other.expand(&shape));
        let data = {
            let (sa, sb) = (a.storage.borrow(), b.storage.borrow());
            let ((ra, len, da), (rb, _, db)) = (a.rows(), b.rows());
            let mut out = Vec::with_capacity(a.numel());
            for (pa, pb) in ra.into_iter().zip(rb) {
                match (da, db) {
                    // The common cases get their own loops: same-shape rows, and a broadcast number.
                    (1, 1) => out.extend(sa[pa..pa + len].iter().zip(&sb[pb..pb + len]).map(|(&x, &y)| f(x, y))),
                    (1, 0) => out.extend(sa[pa..pa + len].iter().map(|&x| f(x, sb[pb]))),
                    _ => out.extend((0..len).map(|j| f(sa[pa + j * da], sb[pb + j * db]))),
                }
            }
            out
        };
        Tensor::from_vec(data, &shape)
    }

    pub fn add(&self, other: &Tensor) -> Tensor {
        self.zip_with(other, |x, y| x + y)
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.zip_with(other, |x, y| x - y)
    }

    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.zip_with(other, |x, y| x * y)
    }

    pub fn div(&self, other: &Tensor) -> Tensor {
        self.zip_with(other, |x, y| x / y)
    }

    /// Sum of every element, added in pairs (see [`pairwise_sum`]).
    pub fn sum(&self) -> f32 {
        pairwise_sum(&self.to_vec())
    }

    /// Add up along one dimension, keeping it as size 1 (PyTorch's sum(dim, keepdim=True)).
    /// [2, 3].sum_dim(1) gives [2, 1]: each row's total.
    pub fn sum_dim(&self, dim: usize) -> Tensor {
        assert!(dim < self.ndim(), "sum_dim: no dimension {dim}");
        let mut out_shape = self.shape.clone();
        out_shape[dim] = 1;
        // View the data as [outer, size, inner] and add the middle dimension away.
        let outer: usize = self.shape[..dim].iter().product();
        let size = self.shape[dim];
        let inner: usize = self.shape[dim + 1..].iter().product();
        let x = self.to_vec();
        let mut out = vec![0.0f32; outer * inner];
        for o in 0..outer {
            let acc = &mut out[o * inner..(o + 1) * inner];
            for j in 0..size {
                let row = &x[(o * size + j) * inner..(o * size + j + 1) * inner];
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += v;
                }
            }
        }
        Tensor::from_vec(out, &out_shape)
    }

    /// Undo broadcasting for gradients: add up every dimension that was stretched to reach this
    /// shape, so the result has `shape`. If a [3] bias was added to every row of a [2, 3] grid,
    /// its gradient is the column totals of the [2, 3] gradient.
    pub fn sum_to(&self, shape: &[usize]) -> Tensor {
        assert!(
            shape.len() <= self.ndim(),
            "sum_to: can't grow {:?} into {shape:?}",
            self.shape
        );
        let extra = self.ndim() - shape.len();
        let mut t = self.clone();
        for d in 0..self.ndim() {
            let target = if d < extra { 1 } else { shape[d - extra] };
            if t.shape[d] != target {
                assert_eq!(target, 1, "sum_to: {:?} doesn't broadcast to {shape:?}", self.shape);
                t = t.sum_dim(d);
            }
        }
        t.reshape(shape)
    }

    /// Matrix multiply, [m, k] x [k, n] = [m, n]. Works on views (like a transpose): they're
    /// copied into order first, then the fast kernel from lesson 7 does the work (or the GPU,
    /// inside a lesson 13 `device::use_gpu` scope).
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert!(self.ndim() == 2 && other.ndim() == 2, "matmul here is 2-D only");
        let (m, k, n) = (self.shape[0], self.shape[1], other.shape[1]);
        assert_eq!(
            k, other.shape[0],
            "matmul: {:?} x {:?}, inner sizes differ",
            self.shape, other.shape
        );
        Tensor::from_vec(crate::device::bmm(self, other, 1, m, k, n), &[m, n])
    }
}

impl Tensor {
    // ---------- lesson 6: batches, gathering and scattering ----------

    /// Batched matrix multiply: [batch, m, k] x [batch, k, n] = [batch, m, n].
    /// One ordinary matmul per batch entry.
    pub fn bmm(&self, other: &Tensor) -> Tensor {
        assert!(self.ndim() == 3 && other.ndim() == 3, "bmm wants two 3-D tensors");
        assert_eq!(self.shape[0], other.shape[0], "bmm: batch sizes differ");
        let (b, m, k, n) = (self.shape[0], self.shape[1], self.shape[2], other.shape[2]);
        assert_eq!(
            k, other.shape[1],
            "bmm: {:?} x {:?}, inner sizes differ",
            self.shape, other.shape
        );
        Tensor::from_vec(crate::device::bmm(self, other, b, m, k, n), &[b, m, n])
    }

    /// Rows `ids` of a [rows, width] table, as [ids.len(), width]. An embedding lookup.
    pub fn index_rows(&self, ids: &[usize]) -> Tensor {
        assert_eq!(self.ndim(), 2, "index_rows wants a [rows, width] table");
        let (rows, w) = (self.shape[0], self.shape[1]);
        let table = self.contiguous().to_vec();
        let mut out = Vec::with_capacity(ids.len() * w);
        for &id in ids {
            assert!(id < rows, "index_rows: row {id} of {rows}");
            out.extend_from_slice(&table[id * w..(id + 1) * w]);
        }
        Tensor::from_vec(out, &[ids.len(), w])
    }

    /// The reverse of index_rows, for gradients: add row i of self into row ids[i] of a
    /// [rows, width] table of zeros. A row looked up twice gets both gradients.
    pub fn index_add_rows(&self, ids: &[usize], rows: usize) -> Tensor {
        let w = self.shape[1];
        let g = self.to_vec();
        let mut out = vec![0.0f32; rows * w];
        for (i, &id) in ids.iter().enumerate() {
            for j in 0..w {
                out[id * w + j] += g[i * w + j];
            }
        }
        Tensor::from_vec(out, &[rows, w])
    }

    /// The reverse of narrow, for gradients: a tensor of zeros shaped `full`, with self placed at
    /// `start` along `dim`.
    /// Lesson 13's profiler found this was a tenth of a grokking step when it wrote one
    /// element at a time; it now copies a row at a time (same numbers, about 5x faster).
    pub fn pad_narrow(&self, full: &[usize], dim: usize, start: usize) -> Tensor {
        let out = Tensor::zeros(full);
        let window = out.narrow(dim, start, self.shape[dim]);
        let (starts, len, step) = window.rows();
        let src = self.to_vec();
        {
            let mut buf = out.storage.borrow_mut();
            for (st, row) in starts.into_iter().zip(src.chunks(len.max(1))) {
                if step == 1 {
                    buf[st..st + len].copy_from_slice(row);
                } else {
                    for (j, &v) in row.iter().enumerate() {
                        buf[st + j * step] = v;
                    }
                }
            }
        }
        out
    }
}

impl std::ops::Add for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: &Tensor) -> Tensor {
        Tensor::add(self, rhs)
    }
}

impl std::ops::Sub for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: &Tensor) -> Tensor {
        Tensor::sub(self, rhs)
    }
}

impl std::ops::Mul for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        Tensor::mul(self, rhs)
    }
}

impl std::ops::Div for &Tensor {
    type Output = Tensor;
    fn div(self, rhs: &Tensor) -> Tensor {
        Tensor::div(self, rhs)
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor(shape={:?}, strides={:?}, offset={}, data={:?})",
            self.shape,
            self.strides,
            self.offset,
            self.to_vec()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> Tensor {
        // [[0, 1, 2],
        //  [3, 4, 5]]
        Tensor::arange(6).view(&[2, 3])
    }

    #[test]
    fn strides_are_row_major() {
        assert_eq!(contiguous_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(grid().get(&[1, 2]), 5.0);
    }

    #[test]
    fn transpose_is_a_view_and_not_contiguous() {
        let a = grid();
        let t = a.t();
        assert_eq!(t.shape(), &[3, 2]);
        assert_eq!(t.strides(), &[1, 3]);
        assert!(t.shares_storage_with(&a));
        assert!(!t.is_contiguous());
        assert_eq!(t.to_vec(), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn writing_through_a_view_changes_the_original() {
        let a = grid();
        a.t().set(&[2, 1], 99.0); // t[2,1] is a[1,2]
        assert_eq!(a.get(&[1, 2]), 99.0);
    }

    #[test]
    #[should_panic(expected = "isn't contiguous")]
    fn view_refuses_a_transposed_tensor() {
        grid().t().view(&[6]);
    }

    #[test]
    fn reshape_copies_only_when_it_must() {
        let a = grid();
        assert!(a.reshape(&[3, 2]).shares_storage_with(&a));
        let r = a.t().reshape(&[6]);
        assert!(!r.shares_storage_with(&a));
        assert_eq!(r.to_vec(), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn narrow_moves_the_offset() {
        let col = grid().narrow(1, 1, 2); // columns 1..3
        assert_eq!(col.offset(), 1);
        assert_eq!(col.to_vec(), vec![1.0, 2.0, 4.0, 5.0]);
        assert!(!col.is_contiguous()); // there's a gap where column 0 was
    }

    #[test]
    fn permute_three_dims() {
        let a = Tensor::arange(24).view(&[2, 3, 4]);
        let p = a.permute(&[2, 0, 1]);
        assert_eq!(p.shape(), &[4, 2, 3]);
        assert_eq!(p.get(&[3, 1, 2]), a.get(&[1, 2, 3]));
    }

    #[test]
    fn expand_uses_stride_zero() {
        let row = Tensor::from_vec(vec![10.0, 20.0, 30.0], &[3]);
        let e = row.expand(&[4, 3]);
        assert_eq!(e.strides(), &[0, 1]);
        assert_eq!(e.get(&[3, 2]), 30.0);
        assert!(e.shares_storage_with(&row));
    }

    #[test]
    #[should_panic(expected = "broadcast view")]
    fn cannot_write_to_a_broadcast_view() {
        Tensor::ones(&[3]).expand(&[2, 3]).set(&[0, 0], 5.0);
    }

    #[test]
    fn broadcasting_add() {
        let row = Tensor::from_vec(vec![10.0, 20.0, 30.0], &[3]);
        assert_eq!((&grid() + &row).to_vec(), vec![10.0, 21.0, 32.0, 13.0, 24.0, 35.0]);

        let col = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3, 1]);
        let r = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], &[1, 4]);
        let out = &col * &r; // an outer product, by broadcasting alone
        assert_eq!(out.shape(), &[3, 4]);
        assert_eq!(out.get(&[2, 3]), 120.0);
    }

    #[test]
    fn broadcast_shape_rules() {
        assert_eq!(broadcast_shapes(&[2, 3], &[3]), vec![2, 3]);
        assert_eq!(broadcast_shapes(&[5, 1, 4], &[3, 1]), vec![5, 3, 4]);
        assert_eq!(broadcast_shapes(&[], &[2, 2]), vec![2, 2]);
    }

    #[test]
    #[should_panic(expected = "clash")]
    fn broadcast_mismatch_panics() {
        broadcast_shapes(&[2, 3], &[2]);
    }

    #[test]
    fn matmul_works_on_views() {
        let a = grid(); // [2, 3]
        let aat = a.matmul(&a.t()); // [2, 2], reads the transpose without copying
        assert_eq!(aat.to_vec(), vec![5.0, 14.0, 14.0, 50.0]);
    }

    #[test]
    fn sum_dim_and_sum_to() {
        let a = grid(); // [[0,1,2],[3,4,5]]
        assert_eq!(a.sum_dim(1).to_vec(), vec![3.0, 12.0]);
        assert_eq!(a.sum_dim(0).to_vec(), vec![3.0, 5.0, 7.0]);
        assert_eq!(a.t().sum_dim(0).to_vec(), vec![3.0, 12.0]); // works on views
        assert_eq!(a.sum_to(&[3]).to_vec(), vec![3.0, 5.0, 7.0]);
        assert_eq!(a.sum_to(&[2, 1]).to_vec(), vec![3.0, 12.0]);
        assert_eq!(a.sum_to(&[]).item(), 15.0);
    }

    #[test]
    fn writes_bump_the_shared_version() {
        let a = grid();
        let v = a.t();
        assert_eq!(a.version(), 0);
        v.set(&[0, 0], 1.0);
        assert_eq!(a.version(), 1); // a write through a view counts for the original
    }

    #[test]
    fn scalar_tensor_has_no_dims() {
        let s = Tensor::scalar(3.5);
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.numel(), 1);
        assert_eq!(s.item(), 3.5);
        assert_eq!((&grid() * &s).get(&[1, 1]), 14.0);
    }
}
