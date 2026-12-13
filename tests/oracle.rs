use fast_levenshtein::{all_pairs, distances};
use std::ffi::{c_long, c_void, CString};

fn reference(a: &[u8], b: &[u8]) -> c_long {
    let mut row: Vec<_> = (0..=a.len()).collect();
    for (i, &y) in b.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &x) in a.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (above + 1)
                .min(row[j] + 1)
                .min(diagonal + usize::from(x != y));
            diagonal = above;
        }
    }
    row[a.len()] as c_long
}

fn check(words: &[&[u8]]) {
    let actual = all_pairs(words);
    let mut expected = Vec::new();
    for i in 0..words.len() {
        for j in i + 1..words.len() {
            expected.push(reference(words[i], words[j]));
        }
    }
    assert_eq!(actual, expected);
}

fn generated(lengths: &[usize], alphabet: usize, seed: u64) {
    let mut state = seed;
    let words: Vec<Vec<u8>> = lengths
        .iter()
        .map(|&len| {
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((state >> 32) as usize % alphabet) as u8
                })
                .collect()
        })
        .collect();
    check(&words.iter().map(Vec::as_slice).collect::<Vec<_>>());
}

#[test]
fn layout_empty_duplicates_and_binary() {
    check(&[]);
    check(&[b"kitten"]);
    check(&[
        b"sitting", b"", b"kitten", b"sitting", b"\0\xffa", b"", b"a",
    ]);
}

#[test]
fn lane_widths_block_boundaries_and_mixed_heights() {
    let lengths = [
        256, 4, 127, 1023, 1, 16, 65, 0, 33, 129, 64, 65, 63, 15, 66, 257, 18, 32, 62, 255, 7, 9,
        8, 128, 31, 384, 769, 768, 767, 383, 385, 64, 65, 64, 1025, 1285, 1029, 1024,
    ];
    for (seed, alphabet) in [2, 17, 256].into_iter().enumerate() {
        generated(&lengths, alphabet, seed as u64);
    }
    generated(&[1179, 1390], 23, 0x5a5a);
    generated(&[1088, 1089], 11, 0x5a5a);
    generated(&[1100, 1100], 1, 42);
}

#[test]
fn full_and_partial_flat_tiles() {
    let lengths: Vec<_> = (0..150).map(|i| (i * 37) % 71).collect();
    generated(&lengths, 37, 47);
}

#[test]
fn c_abi_uses_c_owned_allocations() {
    unsafe extern "C" {
        fn free(pointer: *mut c_void);
    }
    let words = ["three", "", "one", "three", "two"].map(|s| CString::new(s).unwrap());
    let pointers = words.each_ref().map(|s| s.as_ptr());
    let expected = all_pairs(&words.each_ref().map(|s| s.as_bytes()));
    unsafe {
        let result = distances(pointers.as_ptr(), pointers.len() as i32);
        assert!(!result.is_null());
        let result = &mut *result;
        assert_eq!(result.count as usize, expected.len());
        assert_eq!(
            std::slice::from_raw_parts(result.distances, expected.len()),
            expected
        );
        free(result.distances.cast());
        free((result as *mut fast_levenshtein::DistancesResult).cast());
        assert!(distances(std::ptr::null(), -1).is_null());
        assert!(distances(std::ptr::null(), i32::MAX).is_null());
    }
}

#[test]
fn balanced_equal_length_groups() {
    for count in [7, 8, 9, 13, 14, 15, 16, 17] {
        let mut lengths = vec![170; count];
        lengths.splice(2..2, [19, 0, 65, 100, 167]);
        generated(&lengths, 13, count as u64);
    }
}
