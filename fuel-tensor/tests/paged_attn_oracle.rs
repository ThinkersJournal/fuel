// SPDX-License-Identifier: MIT OR Apache-2.0
//! Phase 6d Track 1 lazy-IR oracle: `Tensor::paged_attn` realized
//! through the CPU executor matches the reference attention_paged_naive.
//!
//! Catches dispatch wiring (executor's PagedAttn arm + fuel-graph-cpu's
//! PagedAttn dispatch + reference's PagedAttn dispatch) for the lazy
//! path.

use fuel_ir::Shape;
use fuel_tensor::lazy::Tensor;

fn rand_f32(shape: &[usize], seed: u32) -> Vec<f32> {
    let n: usize = shape.iter().product();
    let mut s = seed;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(1103515245).wrapping_add(12345);
        v.push(((s >> 16) as u16 as f32 / 65535.0 - 0.5) * 0.5);
    }
    v
}

#[test]
fn lazy_paged_attn_decode_round_trip() {
    let (b, h, sq, sk, d) = (1usize, 2, 1, 16, 8);
    let block_size = 4;
    let blocks_per_seq = sk / block_size;
    let num_blocks = b * blocks_per_seq;

    let q_data = rand_f32(&[b, h, sq, d], 1);
    let kc_data = rand_f32(&[num_blocks, block_size, h, d], 2);
    let vc_data = rand_f32(&[num_blocks, block_size, h, d], 3);
    let bt_data: Vec<u32> = (0..num_blocks as u32).collect();
    let cl_data: Vec<u32> = vec![sk as u32; b];

    let scale = 1.0_f32 / (d as f32).sqrt();
    let q = Tensor::from_f32(
        q_data.clone(),
        Shape::from_dims(&[b, h, sq, d]),
        &fuel_tensor::Device::cpu(),
    )
    .unwrap();
    let kc = q
        .const_f32_like(
            kc_data.clone(),
            Shape::from_dims(&[num_blocks, block_size, h, d]),
        )
        .unwrap();
    let vc = q
        .const_f32_like(
            vc_data.clone(),
            Shape::from_dims(&[num_blocks, block_size, h, d]),
        )
        .unwrap();
    let bt = q
        .const_u32_like(bt_data.clone(), Shape::from_dims(&[b, blocks_per_seq]))
        .unwrap();
    let cl = q
        .const_u32_like(cl_data.clone(), Shape::from_dims(&[b]))
        .unwrap();
    let out = q
        .paged_attn(&kc, &vc, &bt, &cl, None, scale, block_size, None)
        .unwrap();

    // Executor path (production PagedAttn arm, cost-placement enabled) vs the
    // hard-CPU-pinned reference oracle — the two dispatch paths this test's
    // header claims to cover. (Was realize_f32() twice: a == a, coverage-free.)
    let cpu = out.realize_f32();
    let reference = out.realize_f32_reference();
    assert_eq!(cpu.len(), reference.len());
    for (i, (&a, &b)) in cpu.iter().zip(reference.iter()).enumerate() {
        let diff = (a - b).abs();
        let denom = a.abs().max(b.abs()).max(f32::MIN_POSITIVE);
        let rel = diff / denom;
        assert!(
            diff < 1e-5 || rel < 1e-5,
            "[{i}]: cpu={a} ref={b} (abs={diff} rel={rel})"
        );
    }
}

/// A windowed decode step equals softmax attention over the last `window`
/// keys only, computed here by hand, for two rows with different lengths and
/// shared key/value heads.
#[test]
fn windowed_paged_attn_attends_only_the_last_window_keys() {
    let (b, hq, hkv, d, block_size, max_blk) = (2usize, 4usize, 2usize, 3usize, 4usize, 2usize);
    let num_blocks = 4;
    let lens = [7usize, 3];
    let table: [u32; 4] = [3, 0, 2, 1];
    let q_data = rand_f32(&[b, hq, 1, d], 4);
    let kc_data = rand_f32(&[num_blocks, block_size, hkv, d], 5);
    let vc_data = rand_f32(&[num_blocks, block_size, hkv, d], 6);
    let cpu = fuel_tensor::Device::cpu();
    let q = Tensor::from_f32(q_data.clone(), Shape::from_dims(&[b, hq, 1, d]), &cpu).unwrap();
    let pool = Shape::from_dims(&[num_blocks, block_size, hkv, d]);
    let kc = q.const_f32_like(kc_data.clone(), pool.clone()).unwrap();
    let vc = q.const_f32_like(vc_data.clone(), pool).unwrap();
    let bt = q
        .const_u32_like(table.to_vec(), Shape::from_dims(&[b, max_blk]))
        .unwrap();
    let cl = q
        .const_u32_like(vec![lens[0] as u32, lens[1] as u32], Shape::from_dims(&[b]))
        .unwrap();
    let scale = 1.5_f32;

    for window in [1usize, 2, 5, 100] {
        let got = q
            .paged_attn_windowed(&kc, &vc, &bt, &cl, None, scale, block_size, None, window)
            .unwrap()
            .realize_f32();
        for bi in 0..b {
            for h in 0..hq {
                let kv_h = h / (hq / hkv);
                let row = &q_data[(bi * hq + h) * d..][..d];
                let at = |pos: usize| {
                    let block = table[bi * max_blk + pos / block_size] as usize;
                    ((block * block_size + pos % block_size) * hkv + kv_h) * d
                };
                let visible = lens[bi].saturating_sub(window)..lens[bi];
                let weights: Vec<f32> = visible
                    .clone()
                    .map(|p| {
                        let k = &kc_data[at(p)..][..d];
                        (scale * row.iter().zip(k).map(|(x, y)| x * y).sum::<f32>()).exp()
                    })
                    .collect();
                let total: f32 = weights.iter().sum();
                for c in 0..d {
                    let want: f32 = visible
                        .clone()
                        .zip(&weights)
                        .map(|(p, w)| w / total * vc_data[at(p) + c])
                        .sum();
                    let have = got[(bi * hq + h) * d + c];
                    assert!(
                        (have - want).abs() < 1e-5,
                        "window={window} row={bi} head={h} [{c}]: {have} vs {want}"
                    );
                }
            }
        }
    }
    assert!(
        q.paged_attn_windowed(&kc, &vc, &bt, &cl, None, scale, block_size, None, 0)
            .is_err(),
        "a zero window is refused"
    );
}
