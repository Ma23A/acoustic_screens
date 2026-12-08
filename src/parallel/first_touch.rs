//! Первое касание: страницу записывает тот поток, который будет вести её блок.
//!
//! `vec![0.0; n]` получает от ядра обещание нулей и не размещает страницу.
//! Первая настоящая запись в блоке делается потоком этого блока.

use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumaSample {
    pub cpu: i32,
    pub node: Option<i32>,
}

pub fn chunk_len(n: usize, threads: usize) -> usize {
    assert!(threads >= 1, "число потоков должно быть не меньше 1");
    if n == 0 {
        0
    } else {
        n.div_ceil(threads)
    }
}

/// Непрерывные блоки той же нарезки, что и первое касание.
pub fn chunk_ranges(n: usize, threads: usize) -> Vec<(usize, usize)> {
    let len = chunk_len(n, threads);
    if len == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < n {
        let end = (start + len).min(n);
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Обнуляет массив блоками. Возвращает номер потока, который записал каждый элемент.
pub fn first_touch_zero(n: usize, threads: usize) -> (Vec<f64>, Vec<usize>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut values = vec![0.0; n];
    let mut writers = vec![usize::MAX; n];
    let len = chunk_len(n, threads);
    std::thread::scope(|scope| {
        for (k, (chunk, marks)) in values
            .chunks_mut(len)
            .zip(writers.chunks_mut(len))
            .enumerate()
        {
            scope.spawn(move || {
                for (value, mark) in chunk.iter_mut().zip(marks.iter_mut()) {
                    *value = 0.0;
                    *mark = k;
                }
                std::hint::black_box(chunk.as_ptr());
            });
        }
    });
    (values, writers)
}

/// Тот же набор блоков, что у первого касания: поток блока и вызывает `work`.
pub fn for_each_chunk<F>(n: usize, threads: usize, work: F)
where
    F: Fn(usize, usize, usize) + Sync + Send,
{
    let ranges = chunk_ranges(n, threads);
    let work = &work;
    std::thread::scope(|scope| {
        for (k, (start, end)) in ranges.into_iter().enumerate() {
            scope.spawn(move || work(k, start, end));
        }
    });
}

pub fn parse_cpu_list(text: &str) -> Result<Vec<i32>, &'static str> {
    let mut cpus = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((left, right)) = part.split_once('-') {
            let start: i32 = left.parse().map_err(|_| "не разобран список CPU")?;
            let end: i32 = right.parse().map_err(|_| "не разобран список CPU")?;
            if end < start {
                return Err("диапазон CPU убывает");
            }
            for cpu in start..=end {
                cpus.push(cpu);
            }
        } else {
            cpus.push(part.parse().map_err(|_| "не разобран список CPU")?);
        }
    }
    Ok(cpus)
}

pub fn load_node_cpus() -> Vec<(i32, Vec<i32>)> {
    let root = Path::new("/sys/devices/system/node");
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(_) => return Vec::new(),
    };
    let mut nodes = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(rest) = name.strip_prefix("node") else {
            continue;
        };
        let Ok(id) = rest.parse::<i32>() else {
            continue;
        };
        let Ok(text) = fs::read_to_string(entry.path().join("cpulist")) else {
            continue;
        };
        if let Ok(cpus) = parse_cpu_list(text.trim()) {
            nodes.push((id, cpus));
        }
    }
    nodes.sort_by_key(|(id, _)| *id);
    nodes
}

fn current_cpu() -> i32 {
    extern "C" {
        fn sched_getcpu() -> i32;
    }
    let cpu = unsafe { sched_getcpu() };
    assert!(cpu >= 0, "sched_getcpu не вернул процессор");
    cpu
}

pub fn sample_thread_placement(threads: usize) -> Vec<NumaSample> {
    assert!(threads >= 1, "число потоков должно быть не меньше 1");
    let maps = load_node_cpus();
    let mut samples = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(scope.spawn(|| {
                let cpu = current_cpu();
                let node = maps
                    .iter()
                    .find(|(_, cpus)| cpus.contains(&cpu))
                    .map(|(id, _)| *id);
                NumaSample { cpu, node }
            }));
        }
        for handle in handles {
            samples.push(handle.join().unwrap());
        }
    });
    samples
}

pub fn distinct_nodes(samples: &[NumaSample]) -> usize {
    let mut nodes: Vec<i32> = samples.iter().filter_map(|sample| sample.node).collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes.len()
}
