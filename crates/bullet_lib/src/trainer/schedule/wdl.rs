use std::{f32::consts::PI, fmt::Debug};

use acyclib::trainer::logger::ansi;

/// WDL lambda scheduling. Types implementing this trait output a WDL lambda
/// at each point in training, indexed by batch and superbatch.
pub trait WdlScheduler: Clone + Debug + Send + Sync + 'static {
    /// The WDL lambda for the current batch and superbatch.
    /// Most schedulers do not depend on the batch index.
    fn blend(&self, batch: usize, superbatch: usize, max: usize) -> f32;
    /// A colourful display representation of the WDL lambda scheduler.
    fn colourful(&self) -> String;
}

/// A WDL-lambda that stays constant throughout training.
#[derive(Clone, Debug)]
pub struct ConstantWDL {
    pub value: f32,
}

impl WdlScheduler for ConstantWDL {
    fn blend(&self, _batch: usize, _superbatch: usize, _max: usize) -> f32 {
        self.value
    }

    fn colourful(&self) -> String {
        format!("constant {}", ansi(self.value, 31))
    }
}

/// A WDL-lambda that transitions between a start and end value over training.
#[derive(Clone, Debug)]
pub struct LinearWDL {
    pub start: f32,
    pub end: f32,
}

impl WdlScheduler for LinearWDL {
    fn blend(&self, _batch: usize, superbatch: usize, max: usize) -> f32 {
        let grad = (self.end - self.start) / (max - 1).max(1) as f32;
        self.start + grad * (superbatch - 1) as f32
    }

    fn colourful(&self) -> String {
        format!("linear taper start {} end {}", ansi(self.start, 31), ansi(self.end, 31))
    }
}

/// Warm up to a sub-scheduler over `warmup_batches` batches.
#[derive(Clone, Debug)]
pub struct Warmup<WDL: WdlScheduler> {
    pub inner: WDL,
    pub warmup_batches: usize,
}

impl<WDL: WdlScheduler> WdlScheduler for Warmup<WDL> {
    fn blend(&self, batch: usize, superbatch: usize, max: usize) -> f32 {
        let base_wdl = self.inner.blend(batch, superbatch, max);
        // batch loops within superbatches, so we must check we're
        // actually at the start of training to correctly implement
        // warmup.
        if superbatch == 1 && batch < self.warmup_batches {
            // linearly interpolate up from base_wdl / warmup_batches
            base_wdl / (self.warmup_batches - batch) as f32
        } else {
            base_wdl
        }
    }

    fn colourful(&self) -> String {
        // < BASE_SCHEDULER_TEXT >, warmup over {} batches
        format!("{}, warmup over {} batches", self.inner.colourful(), ansi(self.warmup_batches, 31))
    }
}

#[derive(Clone, Debug)]
pub struct LinearDecayWDL {
    pub start: f32,
    pub end: f32,
    pub final_superbatch: usize,
}

impl WdlScheduler for LinearDecayWDL {
    fn blend(&self, _batch: usize, superbatch: usize, max: usize) -> f32 {
        if superbatch >= self.final_superbatch {
            return self.end;
        }

        let lambda = superbatch as f32 / max as f32;
        self.start + lambda * (self.end - self.start)
    }

    fn colourful(&self) -> String {
        format!(
            "start at {} and linearly decay to {} at superbatch {}",
            ansi(self.start, 31),
            ansi(self.end, 31),
            ansi(self.final_superbatch, 31),
        )
    }
}

#[derive(Clone, Debug)]
pub struct CosineDecayWDL {
    pub start: f32,
    pub end: f32,
    pub final_superbatch: usize,
}

impl WdlScheduler for CosineDecayWDL {
    fn blend(&self, _batch: usize, superbatch: usize, max: usize) -> f32 {
        if superbatch >= self.final_superbatch {
            return self.end;
        }

        let progress = superbatch as f32 / max as f32;
        let lambda = 1.0 - 0.5 * (1.0 + (PI * progress).cos());
        self.start + lambda * (self.end - self.start)
    }

    fn colourful(&self) -> String {
        format!(
            "start at {} and cosine decay to {} at superbatch {}",
            ansi(self.start, 31),
            ansi(self.end, 31),
            ansi(self.final_superbatch, 31),
        )
    }
}

#[derive(Clone, Debug)]
pub struct RangedLinearDecayWDL {
    pub initial_wdl: f32,
    pub final_wdl: f32,
    pub start_superbatch: usize,
    pub end_superbatch: usize,
}

impl WdlScheduler for RangedLinearDecayWDL {
    fn blend(&self, _batch: usize, superbatch: usize, _max: usize) -> f32 {
        if superbatch <= self.start_superbatch {
            return self.initial_wdl;
        }
        if superbatch >= self.end_superbatch {
            return self.final_wdl;
        }

        let lambda = (superbatch - self.start_superbatch) as f32
            / (self.end_superbatch - self.start_superbatch).max(1) as f32;
        self.initial_wdl + (self.final_wdl - self.initial_wdl) * lambda
    }

    fn colourful(&self) -> String {
        format!(
            "linear decay {} to {} at superbatch {} to {}",
            ansi(self.initial_wdl, 31),
            ansi(self.final_wdl, 31),
            ansi(self.start_superbatch, 31),
            ansi(self.end_superbatch, 31),
        )
    }
}

#[derive(Clone, Debug)]
pub struct RangedCosineDecayWDL {
    pub initial_wdl: f32,
    pub final_wdl: f32,
    pub start_superbatch: usize,
    pub end_superbatch: usize,
}

impl WdlScheduler for RangedCosineDecayWDL {
    fn blend(&self, _batch: usize, superbatch: usize, _max: usize) -> f32 {
        if superbatch <= self.start_superbatch {
            return self.initial_wdl;
        }
        if superbatch >= self.end_superbatch {
            return self.final_wdl;
        }

        let progress = (superbatch - self.start_superbatch) as f32
            / (self.end_superbatch - self.start_superbatch).max(1) as f32;
        let lambda = 1.0 - 0.5 * (1.0 + (PI * progress).cos());
        self.initial_wdl + lambda * (self.final_wdl - self.initial_wdl)
    }

    fn colourful(&self) -> String {
        format!(
            "cosine decay {} to {} at superbatch {} to {}",
            ansi(self.initial_wdl, 31),
            ansi(self.final_wdl, 31),
            ansi(self.start_superbatch, 31),
            ansi(self.end_superbatch, 31),
        )
    }
}

#[derive(Clone, Debug)]
pub struct RangedExponentialDecayWDL {
    pub initial_wdl: f32,
    pub final_wdl: f32,
    pub start_superbatch: usize,
    pub end_superbatch: usize,
}

impl WdlScheduler for RangedExponentialDecayWDL {
    fn blend(&self, _batch: usize, superbatch: usize, _max: usize) -> f32 {
        if superbatch <= self.start_superbatch {
            return self.initial_wdl;
        }
        if superbatch >= self.end_superbatch {
            return self.final_wdl;
        }

        let progress = (superbatch - self.start_superbatch) as f32
            / (self.end_superbatch - self.start_superbatch).max(1) as f32;
        self.initial_wdl * (self.final_wdl / self.initial_wdl).powf(progress)
    }

    fn colourful(&self) -> String {
        format!(
            "exponential decay {} to {} at superbatch {} to {}",
            ansi(self.initial_wdl, 31),
            ansi(self.final_wdl, 31),
            ansi(self.start_superbatch, 31),
            ansi(self.end_superbatch, 31),
        )
    }
}

/// Sequence two sub-schedulers, switching over at `first_scheduler_final_superbatch`
#[derive(Clone, Debug)]
pub struct Sequence<First: WdlScheduler, Second: WdlScheduler> {
    pub first: First,
    pub second: Second,
    pub first_scheduler_final_superbatch: usize,
}

impl<First: WdlScheduler, Second: WdlScheduler> WdlScheduler for Sequence<First, Second> {
    fn blend(&self, batch: usize, superbatch: usize, max: usize) -> f32 {
        let midpoint = self.first_scheduler_final_superbatch;

        if superbatch <= midpoint {
            self.first.blend(batch, superbatch, midpoint)
        } else {
            self.second.blend(batch, superbatch - midpoint, max - midpoint)
        }
    }

    fn colourful(&self) -> String {
        // < LEFT_SCHEDULER_TEXT >, then after {} superbatches, < RIGHT_SCHEDULER_TEXT>
        format!(
            "{}, then after {} superbatches, {}",
            self.first.colourful(),
            ansi(self.first_scheduler_final_superbatch, 32),
            self.second.colourful()
        )
    }
}
