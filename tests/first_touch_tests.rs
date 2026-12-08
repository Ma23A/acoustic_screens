use screens_rust::parallel::first_touch::{
    chunk_ranges, distinct_nodes, first_touch_zero, for_each_chunk, parse_cpu_list,
    sample_thread_placement, NumaSample,
};

#[test]
fn first_touch_writers_follow_chunk_ranges() {
    let (values, writers) = first_touch_zero(10, 4);
    assert_eq!(values, vec![0.0; 10]);
    let ranges = chunk_ranges(10, 4);
    assert_eq!(ranges, vec![(0, 3), (3, 6), (6, 9), (9, 10)]);
    for (k, (start, end)) in ranges.iter().copied().enumerate() {
        for writer in &writers[start..end] {
            assert_eq!(*writer, k);
        }
    }
}

#[test]
fn chunk_work_uses_the_same_ranges() {
    let n = 10;
    let threads = 4;
    let hits = std::sync::Mutex::new(Vec::new());
    for_each_chunk(n, threads, |k, start, end| {
        hits.lock().unwrap().push((k, (start, end)));
    });
    let mut hits = hits.into_inner().unwrap();
    hits.sort_unstable();
    assert_eq!(
        hits,
        chunk_ranges(n, threads)
            .into_iter()
            .enumerate()
            .collect::<Vec<_>>()
    );
}

#[test]
fn cpu_list_parses_ranges() {
    let cpus = parse_cpu_list("0-3,8,10-11").unwrap();
    assert_eq!(cpus, vec![0, 1, 2, 3, 8, 10, 11]);
}

#[test]
fn distinct_nodes_count_unique_ids() {
    let samples = [
        NumaSample {
            cpu: 0,
            node: Some(0),
        },
        NumaSample {
            cpu: 1,
            node: Some(0),
        },
        NumaSample {
            cpu: 8,
            node: Some(1),
        },
        NumaSample { cpu: 9, node: None },
    ];
    assert_eq!(distinct_nodes(&samples), 2);
}

#[test]
fn placement_sample_reports_real_cpus() {
    let samples = sample_thread_placement(2);
    assert_eq!(samples.len(), 2);
    assert!(samples.iter().all(|sample| sample.cpu >= 0));
    if samples.iter().all(|sample| sample.node.is_some()) {
        assert!(distinct_nodes(&samples) >= 1);
    }
}
