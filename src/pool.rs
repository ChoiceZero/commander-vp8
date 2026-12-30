//! A few threads that wait asleep for work.
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Work = &'static (dyn Fn(usize) + Sync);

#[derive(Default)]
struct State {
    work: Option<Work>,
    round: u64,
    /// How many threads may still join.
    seats: usize,
    busy: usize,
    failed: bool,
    over: bool,
}

pub struct Pool {
    shared: Arc<(Mutex<State>, Condvar, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}

impl Pool {
    pub fn new(size: usize) -> Self {
        let shared = Arc::new((Mutex::new(State::default()), Condvar::new(), Condvar::new()));
        let threads = (1..size)
            .map_while(|number| {
                let shared = shared.clone();
                let run = move || {
                    let (state, start, done) = &*shared;
                    let mut round = 0;
                    loop {
                        let mut now = state.lock().unwrap();
                        while now.round == round && !now.over {
                            now = start.wait(now).unwrap();
                        }
                        if now.over {
                            return;
                        }
                        round = now.round;
                        let Some(work) = now.work.filter(|_| now.seats > 0) else { continue };
                        now.seats -= 1;
                        now.busy += 1;
                        drop(now);
                        let failed = catch_unwind(AssertUnwindSafe(|| work(number))).is_err();
                        let mut now = state.lock().unwrap();
                        now.busy -= 1;
                        now.failed |= failed;
                        drop(now);
                        done.notify_one();
                    }
                };
                // Fewer threads take longer, but work. After one fails there are no more, so that the numbers have no gap.
                std::thread::Builder::new().name("vp8".into()).spawn(run).ok()
            })
            .collect();
        Self { shared, threads }
    }

    pub fn size(&self) -> usize {
        self.threads.len() + 1
    }

    /// Runs this here, and on up to `threads - 1` others that get here in time. The work has to share itself out: when it
    /// returns here, there must be none left.
    pub fn run(&self, threads: usize, work: &(dyn Fn(usize) + Sync)) {
        if threads.min(self.size()) < 2 {
            return work(0);
        }
        let (state, start, done) = &*self.shared;
        // Safety: nobody has it any more when this function ends, not even with a panic
        let kept: Work = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Work>(work) };
        {
            let mut now = state.lock().unwrap();
            now.work = Some(kept);
            now.round += 1;
            now.seats = threads - 1;
        }
        (1..threads.min(self.size())).for_each(|_| start.notify_one());
        let mine = catch_unwind(AssertUnwindSafe(|| work(0)));
        let mut now = state.lock().unwrap();
        now.work = None;
        while now.busy > 0 {
            now = done.wait(now).unwrap();
        }
        let failed = std::mem::take(&mut now.failed);
        drop(now);
        if let Err(panic) = mine {
            std::panic::resume_unwind(panic);
        }
        assert!(!failed, "a thread of the encoder failed");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.0.lock().unwrap().over = true;
        self.shared.1.notify_all();
        for thread in self.threads.drain(..) {
            thread.join().ok();
        }
    }
}
