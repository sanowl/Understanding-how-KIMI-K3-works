//! The few numerical kernels the forward pass needs, as plain loops over slices.
//! Each matches its PyTorch counterpart in `k3/` (same epsilons, same thresholds).

use crate::weights::Tensor;

/// RMSNorm epsilon used everywhere in K3-mini (`k3/layers.py`).
pub const NORM_EPS: f32 = 1e-6;
/// `F.normalize` epsilon (L2 normalisation of KDA queries and keys).
pub const L2_EPS: f32 = 1e-12;
/// SiTU-GLU caps (Eq. 12): β1 for the gate branch, β2 for the up branch.
pub const SITU_BETA1: f32 = 4.0;
pub const SITU_BETA2: f32 = 25.0;

/// `y = W x` for an `nn.Linear` weight of shape `[out, in]`.
pub fn matvec(w: &Tensor, x: &[f32]) -> Vec<f32> {
    let cols = w.shape[1];
    assert_eq!(x.len(), cols, "matvec: input length {} but weight has {cols} columns", x.len());
    w.data.chunks_exact(cols).map(|row| dot(row, x)).collect()
}

/// `y = xᵀ M` for a row-major `[x.len(), cols]` block (expert weights are stored `[in, out]`).
pub fn vecmat(x: &[f32], m: &[f32], cols: usize) -> Vec<f32> {
    assert_eq!(m.len(), x.len() * cols, "vecmat: block size does not match");
    let mut y = vec![0.0; cols];
    for (&xi, row) in x.iter().zip(m.chunks_exact(cols)) {
        axpy(xi, row, &mut y);
    }
    y
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `y += a · x`
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// `x / sqrt(mean(x²) + eps)`, times `weight` if given.
pub fn rms_norm(x: &[f32], weight: Option<&[f32]>) -> Vec<f32> {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + NORM_EPS).sqrt();
    match weight {
        Some(w) => x.iter().zip(w).map(|(v, g)| v * inv * g).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}

/// In-place `x / max(‖x‖₂, eps)`, like `F.normalize`.
pub fn l2_normalize(x: &mut [f32]) {
    let n = dot(x, x).sqrt().max(L2_EPS);
    x.iter_mut().for_each(|v| *v /= n);
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `F.softplus` with its default threshold of 20 (linear above it).
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// In-place, numerically stable softmax.
pub fn softmax(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        total += *v;
    }
    x.iter_mut().for_each(|v| *v /= total);
}

/// Indices of the `k` largest values (order of the result is unspecified).
pub fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]));
    idx.truncate(k);
    idx
}

/// GLU activation applied to one (gate, up) pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// SwiGLU: `silu(g) · u`.
    Swiglu,
    /// SiTU-GLU: `β1·tanh(g/β1) · σ(g) · β2·tanh(u/β2)`, bounded by β1·β2.
    Situ,
}

impl Act {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "swiglu" => Some(Act::Swiglu),
            "situ" => Some(Act::Situ),
            _ => None,
        }
    }

    pub fn apply(self, g: f32, u: f32) -> f32 {
        match self {
            Act::Swiglu => silu(g) * u,
            Act::Situ => SITU_BETA1 * (g / SITU_BETA1).tanh() * sigmoid(g) * SITU_BETA2 * (u / SITU_BETA2).tanh(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_is_a_distribution_even_for_large_inputs() {
        let mut x = [1000.0, 1001.0, 999.0];
        softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(x[1] > x[0] && x[0] > x[2]);
    }

    #[test]
    fn situ_is_bounded_and_close_to_swiglu_near_zero() {
        assert!(Act::Situ.apply(1e4, 1e4).abs() <= SITU_BETA1 * SITU_BETA2);
        let (g, u) = (0.01, -0.02);
        assert!((Act::Situ.apply(g, u) - Act::Swiglu.apply(g, u)).abs() < 1e-7);
    }

    #[test]
    fn matvec_and_vecmat_agree_with_hand_computation() {
        let w = Tensor { shape: vec![2, 3], data: vec![1., 2., 3., 4., 5., 6.] };
        assert_eq!(matvec(&w, &[1., 0., -1.]), vec![-2., -2.]);
        assert_eq!(vecmat(&[1., -1.], &w.data, 3), vec![-3., -3., -3.]);
    }

    #[test]
    fn top_k_picks_the_largest() {
        let mut got = top_k(&[0.1, 0.9, 0.5, 0.7], 2);
        got.sort_unstable();
        assert_eq!(got, vec![1, 3]);
    }
}
