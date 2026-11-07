//! Bounded, allocation-light kernels. The C ABI accepts only validated contiguous
//! buffers from src/native.py; all exported calls are synchronous and retain no pointers.
use std::slice;

pub fn prize(n: usize, h: usize) -> f64 {
    match (n, h) {
        (1, 1) => 4.6,
        (2, 2) => 19.,
        (3, 3) => 53.,
        (3, 2) => 3.,
        (4, 4) => 100.,
        (4, 3) => 5.,
        (4, 2) => 3.,
        (5, 5) => 1000.,
        (5, 4) => 21.,
        (5, 3) => 3.,
        (6, 6) => 3000.,
        (6, 5) => 30.,
        (6, 4) => 10.,
        (6, 3) => 3.,
        (7, 7) => 10000.,
        (7, 6) => 288.,
        (7, 5) => 28.,
        (7, 4) => 4.,
        (7, 0) => 2.,
        (8, 8) => 50000.,
        (8, 7) => 800.,
        (8, 6) => 88.,
        (8, 5) => 10.,
        (8, 4) => 3.,
        (8, 0) => 2.,
        (9, 9) => 300000.,
        (9, 8) => 2000.,
        (9, 7) => 200.,
        (9, 6) => 20.,
        (9, 5) => 5.,
        (9, 4) => 3.,
        (9, 0) => 2.,
        (10, 9) => 8000.,
        (10, 8) => 800.,
        (10, 7) => 80.,
        (10, 6) => 5.,
        (10, 5) => 3.,
        (10, 0) => 2.,
        _ => 0.,
    }
}
fn mask(numbers: &[u8]) -> u128 {
    numbers.iter().fold(0, |m, &n| m | (1u128 << (n - 1)))
}
unsafe fn ticket_masks(ptr: *const u8, count: usize) -> Vec<(u128, usize)> {
    slice::from_raw_parts(ptr, count * 11)
        .chunks_exact(11)
        .map(|t| (mask(&t[1..1 + t[0] as usize]), t[0] as usize))
        .collect()
}

/// # Safety
/// draw: draw_len valid 1..=80 bytes; tickets: count rows of [size, 10 padded bytes]; out: 4 doubles.
#[no_mangle]
pub unsafe extern "C" fn lk_settle(
    draw: *const u8,
    draw_len: usize,
    tickets: *const u8,
    count: usize,
    out: *mut f64,
) {
    let draw = mask(slice::from_raw_parts(draw, draw_len));
    let mut result = [0.0_f64; 4];
    for (ticket, n) in ticket_masks(tickets, count) {
        let h = (ticket & draw).count_ones() as usize;
        result[0] = result[0].max(h as f64);
        result[1] += u8::from(h == n) as f64;
        result[2] += prize(n, h);
        result[3] += u8::from(h == n || prize(n, h) > 0.) as f64;
    }
    slice::from_raw_parts_mut(out, 4).copy_from_slice(&result);
}

/// # Safety
/// Valid ticket/draw buffers; table has 121 finite doubles indexed n*11+h;
/// floating is a bit mask of play sizes, out has five doubles. Python owns the
/// issue-versioned table so award amounts cannot drift between implementations.
#[no_mangle]
pub unsafe extern "C" fn lk_settle_rules(
    draw: *const u8,
    draw_len: usize,
    tickets: *const u8,
    count: usize,
    table: *const f64,
    floating: u32,
    out: *mut f64,
) {
    let draw = mask(slice::from_raw_parts(draw, draw_len));
    let table = slice::from_raw_parts(table, 121);
    let mut result = [0.0_f64; 5];
    for (ticket, n) in ticket_masks(tickets, count) {
        let h = (ticket & draw).count_ones() as usize;
        let fixed = table[n * 11 + h];
        result[0] = result[0].max(h as f64);
        result[1] += u8::from(h == n) as f64;
        result[2] += fixed;
        result[3] += u8::from(h == n || fixed > 0.) as f64;
        result[4] += u8::from(h == n && (floating & (1 << n)) != 0) as f64;
    }
    slice::from_raw_parts_mut(out, 5).copy_from_slice(&result);
}

/// # Safety
/// draws: count * 20 bytes (zero-based indices); tickets: ticket_count padded rows.
#[no_mangle]
pub unsafe extern "C" fn lk_any(
    draws: *const u8,
    count: usize,
    tickets: *const u8,
    ticket_count: usize,
) -> usize {
    let tickets = ticket_masks(tickets, ticket_count);
    slice::from_raw_parts(draws, count * 20)
        .chunks_exact(20)
        .filter(|row| {
            let draw = row.iter().fold(0, |m, &n| m | (1u128 << n));
            tickets.iter().any(|&(m, n)| {
                let h = (m & draw).count_ones() as usize;
                h == n || prize(n, h) > 0.
            })
        })
        .count()
}

/// # Safety
/// history: rows * 20 bytes, one-based numbers; out: 7 * 80 doubles.
#[no_mangle]
pub unsafe extern "C" fn lk_scores(history: *const u8, rows: usize, window: usize, out: *mut f64) {
    let history = slice::from_raw_parts(history, rows * 20);
    let mut freq = [0.; 80];
    for &n in &history[rows.saturating_sub(window) * 20..] {
        freq[n as usize - 1] += 1.;
    }
    let mut omit = [rows as f64; 80];
    let mut unseen = [true; 80];
    let mut left = 80;
    for (age, row) in history.chunks_exact(20).rev().enumerate() {
        for &n in row {
            let i = n as usize - 1;
            if unseen[i] {
                omit[i] = age as f64;
                unseen[i] = false;
                left -= 1;
            }
        }
        if left == 0 {
            break;
        }
    }
    let mut last = [0.; 80];
    for &n in &history[(rows - 1) * 20..] {
        last[n as usize - 1] = 1.;
    }
    let odd: f64 = freq.iter().step_by(2).sum();
    let even: f64 = freq.iter().skip(1).step_by(2).sum();
    let mut zones = [0.; 4];
    for (i, &f) in freq.iter().enumerate() {
        zones[i / 20] += f;
    }
    let min_zone = zones.iter().copied().fold(f64::INFINITY, f64::min);
    let mut raw = [[0.; 80]; 7];
    for i in 0..80 {
        raw[0][i] = freq[i];
        raw[1][i] = -freq[i];
        raw[2][i] = omit[i];
        raw[3][i] = last[i];
        raw[4][i] = if last[i] == 1. { -1. } else { freq[i] };
        raw[5][i] = if (i % 2 == 0) == (even > odd) {
            freq[i]
        } else {
            -1.
        };
        raw[6][i] = if zones[i / 20] == min_zone {
            freq[i]
        } else {
            -1.
        };
    }
    let out = slice::from_raw_parts_mut(out, 560);
    for (r, row) in raw.iter().enumerate() {
        let mut order: Vec<usize> = (0..80).collect();
        order.sort_unstable_by(|&a, &b| row[a].total_cmp(&row[b]));
        let mut start = 0;
        while start < 80 {
            let mut end = start + 1;
            while end < 80 && row[order[end]] == row[order[start]] {
                end += 1;
            }
            let rank = (start + end - 1) as f64 / 2. / 79.;
            for &i in &order[start..end] {
                out[r * 80 + i] = rank;
            }
            start = end;
        }
    }
}

/// # Safety
/// pool: len unique 1..80 bytes; evidence: 80 finite doubles; out: count * pick bytes.
#[no_mangle]
pub unsafe extern "C" fn lk_tickets(
    pool: *const u8,
    len: usize,
    evidence: *const f64,
    pick: usize,
    count: usize,
    alpha: f64,
    out: *mut u8,
) {
    let pool = slice::from_raw_parts(pool, len);
    let evidence = slice::from_raw_parts(evidence, 80);
    let mut exposures = [0usize; 81];
    let mut seen: Vec<Vec<u8>> = Vec::with_capacity(count);
    for _ in 0..count {
        let mut order: Vec<usize> = (0..len).collect();
        let score = |i: usize| {
            alpha * evidence[pool[i] as usize - 1]
                + (1. - alpha) / (1 + exposures[pool[i] as usize]) as f64
        };
        order.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
        let mut indices: Vec<usize> = (0..pick).collect();
        let ticket = loop {
            let mut ticket: Vec<u8> = indices.iter().map(|&i| pool[order[i]]).collect();
            ticket.sort_unstable();
            if !seen.contains(&ticket) {
                break ticket;
            }
            let j = (0..pick)
                .rev()
                .find(|&j| indices[j] != len - pick + j)
                .expect("validated combination count");
            indices[j] += 1;
            for k in j + 1..pick {
                indices[k] = indices[k - 1] + 1;
            }
        };
        for &n in &ticket {
            exposures[n as usize] += 1;
        }
        seen.push(ticket);
    }
    for (chunk, ticket) in slice::from_raw_parts_mut(out, count * pick)
        .chunks_exact_mut(pick)
        .zip(seen)
    {
        chunk.copy_from_slice(&ticket);
    }
}

/// # Safety
/// prefix: (n+width+1)*cols doubles; starts: blocks*repeats uint64; out: repeats*cols doubles, initially zero.
#[no_mangle]
pub unsafe extern "C" fn lk_bootstrap(
    prefix: *const f64,
    n: usize,
    cols: usize,
    width: usize,
    starts: *const u64,
    repeats: usize,
    out: *mut f64,
) {
    let prefix = slice::from_raw_parts(prefix, (n + width + 1) * cols);
    let out = slice::from_raw_parts_mut(out, repeats * cols);
    let blocks = n.div_ceil(width);
    let starts = slice::from_raw_parts(starts, blocks * repeats);
    // Sample-major traversal keeps the entire accumulator row hot in cache.
    for r in 0..repeats {
        let row = &mut out[r * cols..(r + 1) * cols];
        for b in 0..blocks {
            let start = starts[b * repeats + r] as usize;
            let end = start + width.min(n - b * width);
            for c in 0..cols {
                row[c] += prefix[end * cols + c] - prefix[start * cols + c];
            }
        }
        for v in row {
            *v /= n as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masks_cover_upper_numbers_and_prizes() {
        assert_eq!(mask(&[1, 64, 65, 80]).count_ones(), 4);
        assert_eq!(prize(10, 10), 0.);
        assert_eq!(prize(9, 9), 300000.);
        assert_eq!(prize(7, 0), 2.);
        assert_eq!(prize(4, 0), 0.);
    }
}
