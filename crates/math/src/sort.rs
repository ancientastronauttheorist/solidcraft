//! Type-erased stable slice sorting for cold call sites.
//!
//! Calling `[T]::sort_by` or `[T]::sort_by_key` monomorphizes the standard library's full
//! drift-sort + quicksort + small-sort + merge stack (~3–5 KB of code) for every unique
//! `(T, closure)` pair. Routing cold sorts through [`SliceSort`] compiles the stable sort body
//! once (over `usize` indices) and applies the resulting permutation in place with at most
//! `len - 1` swaps and zero `unsafe`.

use std::cmp::Ordering;

/// Compute destination ranks `rank[old_pos] = new_pos` for stably sorting `len` elements.
///
/// Returns an empty vector (zero heap allocations) when `len <= 1` or the input is already
/// non-decreasing under `cmp`.
#[inline(never)]
fn sort_ranks(len: usize, cmp: &mut dyn FnMut(usize, usize) -> Ordering) -> Vec<usize> {
    if len <= 1 {
        return Vec::new();
    }
    let mut sorted = true;
    for i in 1..len {
        if cmp(i - 1, i) == Ordering::Greater {
            sorted = false;
            break;
        }
    }
    if sorted {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_by(|&a, &b| cmp(a, b));
    let mut rank = vec![0usize; len];
    for (new_pos, &old_pos) in order.iter().enumerate() {
        if let Some(slot) = rank.get_mut(old_pos) {
            *slot = new_pos;
        }
    }
    rank
}

/// Apply a rank permutation (`rank[old_pos] = new_pos`) in place in at most `len - 1` swaps.
#[inline(never)]
fn apply_ranks<T>(slice: &mut [T], rank: &mut [usize]) {
    let len = slice.len();
    if rank.len() != len {
        return;
    }
    for i in 0..len {
        while let Some(&target) = rank.get(i) {
            if target == i || target >= len || rank.get(target) == Some(&target) {
                break;
            }
            slice.swap(i, target);
            rank.swap(i, target);
        }
    }
}

/// Stably sort `slice` with comparator `cmp` without monomorphizing drift-sort per `(T, F)`.
pub fn by<T, F: FnMut(&T, &T) -> Ordering>(slice: &mut [T], mut cmp: F) {
    let mut rank = sort_ranks(slice.len(), &mut |a, b| match (slice.get(a), slice.get(b)) {
        (Some(x), Some(y)) => cmp(x, y),
        _ => Ordering::Equal,
    });
    if !rank.is_empty() {
        apply_ranks(slice, &mut rank);
    }
}

/// Stably sort `slice` by key `key` without monomorphizing drift-sort per `(T, F, K)`.
pub fn by_key<T, K: Ord, F: FnMut(&T) -> K>(slice: &mut [T], mut key: F) {
    let mut rank = sort_ranks(slice.len(), &mut |a, b| match (slice.get(a), slice.get(b)) {
        (Some(x), Some(y)) => key(x).cmp(&key(y)),
        _ => Ordering::Equal,
    });
    if !rank.is_empty() {
        apply_ranks(slice, &mut rank);
    }
}

/// Stably sort `slice` by cached key `key` without monomorphizing drift-sort per `(T, F, K)`.
pub fn by_cached_key<T, K: Ord, F: FnMut(&T) -> K>(slice: &mut [T], mut key: F) {
    if slice.len() <= 1 {
        return;
    }
    let keys: Vec<K> = slice.iter().map(&mut key).collect();
    let mut rank = sort_ranks(slice.len(), &mut |a, b| match (keys.get(a), keys.get(b)) {
        (Some(x), Some(y)) => x.cmp(y),
        _ => Ordering::Equal,
    });
    if !rank.is_empty() {
        apply_ranks(slice, &mut rank);
    }
}

/// Extension methods for type-erased stable sorting of slices and vectors.
pub trait SliceSort<T> {
    /// Stably sort in place via the shared type-erased rank sorter.
    fn sort_erased(&mut self)
    where
        T: Ord;

    /// Stably sort in place with comparator `cmp` via the shared type-erased rank sorter.
    fn sort_by_erased<F: FnMut(&T, &T) -> Ordering>(&mut self, cmp: F);

    /// Stably sort in place by key `key` via the shared type-erased rank sorter.
    fn sort_by_key_erased<K: Ord, F: FnMut(&T) -> K>(&mut self, key: F);

    /// Stably sort in place by cached key `key` via the shared type-erased rank sorter.
    fn sort_by_cached_key_erased<K: Ord, F: FnMut(&T) -> K>(&mut self, key: F);
}

impl<T> SliceSort<T> for [T] {
    fn sort_erased(&mut self)
    where
        T: Ord,
    {
        by(self, Ord::cmp);
    }

    fn sort_by_erased<F: FnMut(&T, &T) -> Ordering>(&mut self, cmp: F) {
        by(self, cmp);
    }

    fn sort_by_key_erased<K: Ord, F: FnMut(&T) -> K>(&mut self, key: F) {
        by_key(self, key);
    }

    fn sort_by_cached_key_erased<K: Ord, F: FnMut(&T) -> K>(&mut self, key: F) {
        by_cached_key(self, key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_singleton_and_already_sorted() {
        let mut empty: Vec<i32> = Vec::new();
        empty.sort_by_erased(i32::cmp);
        assert!(empty.is_empty());

        let mut one = vec![42];
        one.sort_by_erased(i32::cmp);
        assert_eq!(one, vec![42]);

        let mut sorted = vec![1, 2, 2, 5, 9];
        sorted.sort_by_erased(i32::cmp);
        assert_eq!(sorted, vec![1, 2, 2, 5, 9]);
    }

    #[test]
    fn preserves_stability_and_handles_non_copy_strings() {
        let mut items: Vec<(i32, String)> = vec![
            (3, "a".into()),
            (1, "b".into()),
            (3, "c".into()),
            (2, "d".into()),
            (1, "e".into()),
            (3, "f".into()),
            (0, "g".into()),
            (2, "h".into()),
        ];
        let mut expected = items.clone();
        expected.sort_by_key(|(k, _)| *k);
        items.sort_by_key_erased(|(k, _)| *k);
        assert_eq!(items, expected);

        let mut cached = vec![(3, "a".to_string()), (1, "b".into()), (3, "c".into()), (1, "d".into())];
        let mut expected_cached = cached.clone();
        expected_cached.sort_by_cached_key(|(k, _)| *k);
        cached.sort_by_cached_key_erased(|(k, _)| *k);
        assert_eq!(cached, expected_cached);
    }

    #[test]
    fn matches_std_sort_by_across_pseudorandom_sizes() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in [2, 3, 4, 7, 16, 33, 128] {
            let mut a: Vec<(u64, usize)> = (0..len).map(|i| (next() % 11, i)).collect();
            let mut b = a.clone();
            a.sort_by(|x, y| x.0.cmp(&y.0));
            b.sort_by_erased(|x, y| x.0.cmp(&y.0));
            assert_eq!(a, b, "len={len}");
        }
    }
}
