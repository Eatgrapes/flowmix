use rten::{RunOptions, ThreadPool};
use std::{
    env,
    sync::{Arc, OnceLock},
    thread,
};

// Share a modest CPU budget across all player workers. Preserve an explicit
// RTen thread setting, including single-threaded playback hosts.
pub(crate) fn options() -> Option<RunOptions> {
    static POOL: OnceLock<Option<Arc<ThreadPool>>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        if env::var_os("RTEN_NUM_THREADS").is_some() {
            return None;
        }
        let cpus = thread::available_parallelism().map_or(1, usize::from);
        Some(Arc::new(ThreadPool::with_num_threads(
            cpus.div_ceil(4).min(4),
        )))
    });
    pool.as_ref()
        .map(|p| RunOptions::default().with_thread_pool(Some(Arc::clone(p))))
}
