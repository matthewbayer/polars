mod avx512;
#[allow(dead_code, unused_imports)]
mod bitpacked;
use std::hint::black_box;
use std::time::Instant;

type Pack = unsafe fn(&[i32; 256], i32, &mut [u8; 640]);

#[inline(never)]
fn portable(values: &[i32; 256], base: i32, out: &mut [u8; 640]) {
    let mut codes = [0u32; 256];
    for i in 0..256 {
        codes[i] = values[i].wrapping_sub(base) as u32;
    }
    bitpacked::encode(&codes, black_box(20), out);
}

#[inline(never)]
fn constant_width(values: &[i32; 256], base: i32, out: &mut [u8; 640]) {
    let mut codes = [0u32; 256];
    for i in 0..256 {
        codes[i] = values[i].wrapping_sub(base) as u32;
    }
    bitpacked::encode(&codes, 20, out);
}

fn main() {
    let has_f = is_x86_feature_detected!("avx512f");
    let vbmi = is_x86_feature_detected!("avx512vbmi");
    println!("avx512f={has_f} avx512vbmi={vbmi}");
    let mut arms: Vec<(&str, Pack)> =
        vec![("portable", portable), ("constant_width", constant_width)];
    if has_f {
        arms.push(("avx512f", avx512::pack20));
    }
    if has_f && vbmi {
        arms.push(("vbmi", avx512::pack20_vbmi));
    }

    let mut seed = 657239801u32;
    let mut blocks = Vec::new();
    for i in 0..4096 {
        let base = -329000 + (i % 151);
        let mut delta = [0i32; 256];
        for d in &mut delta {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *d = base + (seed & 0xfffff) as i32;
        }
        delta[i as usize % 256] = base;
        delta[(i as usize + 1) % 256] = base + 0xfffff;
        let mut expected = [0; 640];
        portable(&delta, base, &mut expected);
        for &(name, pack) in &arms {
            let mut actual = [0xaa; 640];
            unsafe {
                pack(&delta, base, &mut actual);
            }
            assert_eq!(actual, expected, "{name} block {i}");
        }
        blocks.push((base, delta));
    }
    println!("{} blocks match portable byte for byte", blocks.len());
    let mut times = vec![vec![]; arms.len()];
    let mut out = vec![[0; 640]; blocks.len()];
    for round in 0..13 {
        for j in 0..arms.len() {
            let k = (j + round) % arms.len();
            let (_, pack) = arms[k];
            let t = Instant::now();
            for _ in 0..80 {
                for ((base, values), dst) in blocks.iter().zip(&mut out) {
                    unsafe { pack(values, *base, dst) };
                }
                black_box(&out);
            }
            if round > 0 {
                times[k].push(t.elapsed().as_secs_f64() * 1e9 / (blocks.len() * 80) as f64);
            }
        }
    }
    for ((name, _), mut samples) in arms.into_iter().zip(times) {
        samples.sort_by(f64::total_cmp);
        println!(
            "{name} ns/256 keys {:.3} range {:.3}..{:.3}",
            (samples[5] + samples[6]) * 0.5,
            samples[0],
            samples[11]
        );
    }
}
