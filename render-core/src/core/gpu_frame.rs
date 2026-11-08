//! The frame guard (render-engine.md §2.14): a frame's GPU work under error
//! scopes, so a validation error drops work instead of panicking the render
//! thread.
//!
//! - **Normal frames** encode everything into one encoder under one scope that
//!   spans encode → finish → submit. An error there means the whole submit was
//!   refused (wgpu runs none of an invalid submit): the frame isn't presented
//!   (the wall keeps the last one) and the next [`ISOLATE_FRAMES`] frames
//!   isolate.
//! - **Isolating frames** encode each [`Part`] into its own encoder under its
//!   own scope and submit only the parts that encoded cleanly, in one submit.
//!   A failing leg marks its plan rejected: the leg stops drawing (its
//!   composite holds the last good frame) and the rest of the frame — the
//!   other leg, the masters, the warp — still reaches the wall.
//! - A rejected plan is retried every [`RETRY`] while isolating; frames isolate
//!   for as long as any plan they draw is rejected, so a retry that fails again
//!   costs that leg's frame, never the wall's.
//!
//! A pass error surfaces when its pass ends or its encoder finishes, both
//! before the submit, so the part's scope sees it. The extra command buffers
//! (up to 4 instead of 1) are paid only while something is wrong.

use std::time::{Duration, Instant};

use crate::compositor::PassPlan;
use crate::gpu::GpuContext;
use crate::gpu_timing::GpuTimer;
use crate::perf::GpuPass;

/// Frames that isolate after an error, re-armed by every new one (~5 s).
pub(super) const ISOLATE_FRAMES: u32 = 300;
/// A rejected plan is tried again this often.
pub(super) const RETRY: Duration = Duration::from_secs(5);

/// A frame's command buffers, in submit order.
#[derive(Clone, Copy)]
pub(super) enum Part {
    /// Timestamp resolve, warp bake, bake tile, feeds.
    Pre = 0,
    Live = 1,
    Design = 2,
    /// Live × design → masters → warp → swapchain.
    Final = 3,
}

impl Part {
    fn name(self) -> &'static str {
        match self {
            Part::Pre => "frame setup (bakes, feeds)",
            Part::Live => "live leg",
            Part::Design => "design leg",
            Part::Final => "final pass",
        }
    }
}

pub(super) struct FrameEncoder<'g> {
    gpu: &'g GpuContext,
    /// Normal frame: the one scope + encoder.
    whole: Option<(wgpu::ErrorScopeGuard, wgpu::CommandEncoder)>,
    /// Isolating frame: each part's buffer, if it encoded cleanly.
    parts: [Option<wgpu::CommandBuffer>; 4],
    /// Isolating frame: a part was refused.
    any_failed: bool,
}

/// What [`FrameEncoder::finish`] hands to the submit.
pub(super) struct Finished<'g> {
    gpu: &'g GpuContext,
    whole: Option<(wgpu::ErrorScopeGuard, wgpu::CommandBuffer)>,
    parts: [Option<wgpu::CommandBuffer>; 4],
    any_failed: bool,
}

/// The outcome of [`Finished::submit`].
pub(super) struct Submitted {
    pub(super) index: wgpu::SubmissionIndex,
    /// The submit (or, on a normal frame, anything in it) was refused: nothing
    /// of this frame ran, so don't present it.
    pub(super) dropped: bool,
    /// Something failed this frame: isolate the next ones.
    pub(super) isolate: bool,
}

impl<'g> FrameEncoder<'g> {
    pub(super) fn new(gpu: &'g GpuContext, isolate: bool, label: &'static str) -> Self {
        let whole = (!isolate).then(|| {
            let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            (scope, encoder)
        });
        Self { gpu, whole, parts: [None, None, None, None], any_failed: false }
    }

    /// Encode one part. `Err` (isolating frames only) = the GPU refused it and
    /// its commands were dropped; the message is already logged and counted.
    pub(super) fn part(&mut self, part: Part, f: impl FnOnce(&mut wgpu::CommandEncoder)) -> Result<(), String> {
        if let Some((_, encoder)) = self.whole.as_mut() {
            f(encoder);
            return Ok(());
        }
        let scope = self.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(part.name()) });
        f(&mut encoder);
        let commands = encoder.finish();
        match crate::gpu_guard::ready(scope.pop()).flatten() {
            Some(e) => {
                self.any_failed = true;
                Err(self.gpu.guard.scoped(part.name(), e))
            }
            None => {
                self.parts[part as usize] = Some(commands);
                Ok(())
            }
        }
    }

    pub(super) fn finish(self) -> Finished<'g> {
        Finished {
            gpu: self.gpu,
            whole: self.whole.map(|(scope, encoder)| (scope, encoder.finish())),
            parts: self.parts,
            any_failed: self.any_failed,
        }
    }
}

impl Finished<'_> {
    pub(super) fn submit(self) -> Submitted {
        let gpu = self.gpu;
        match self.whole {
            Some((scope, commands)) => {
                let index = gpu.queue.submit(std::iter::once(commands));
                let error = crate::gpu_guard::ready(scope.pop()).flatten();
                let dropped = error.is_some();
                if let Some(e) = error {
                    gpu.guard.scoped("frame", e);
                }
                Submitted { index, dropped, isolate: dropped }
            }
            None => {
                let (index, error) = crate::gpu_guard::scope(&gpu.device, || gpu.queue.submit(self.parts.into_iter().flatten()));
                let dropped = error.is_some();
                if let Some(e) = error {
                    gpu.guard.scoped("frame submit", e);
                }
                Submitted { index, dropped, isolate: dropped || self.any_failed }
            }
        }
    }
}

/// What happened to one leg under the guard.
#[derive(Default)]
pub(super) struct LegOutcome {
    /// Its commands were encoded (consumed clip slots must be handed back,
    /// even when the part was then dropped).
    pub(super) encoded: bool,
    /// It drew cleanly.
    pub(super) drawn: bool,
    /// Newly rejected this frame: the message.
    pub(super) rejected: Option<String>,
    /// A rejected plan drew cleanly again.
    pub(super) recovered: bool,
}

/// One leg into `view` under the guard: skipped while its plan is rejected
/// (retried every [`RETRY`]).
pub(super) fn guarded_leg(
    fe: &mut FrameEncoder<'_>,
    part: Part,
    plan: &mut PassPlan,
    view: &wgpu::TextureView,
    timer: &mut Option<GpuTimer>,
    pass: GpuPass,
) -> LegOutcome {
    if plan.gpu_rejected_at.is_some_and(|t| t.elapsed() < RETRY) {
        return LegOutcome::default();
    }
    let gpu = fe.gpu;
    let result = fe.part(part, |encoder| super::encode_leg(plan, gpu, encoder, view, timer, pass));
    let was_rejected = plan.gpu_rejected_at.is_some();
    match result {
        Ok(()) => {
            plan.gpu_rejected_at = None;
            LegOutcome { encoded: true, drawn: true, rejected: None, recovered: was_rejected }
        }
        Err(message) => {
            plan.gpu_rejected_at = Some(Instant::now());
            if !was_rejected {
                crate::gpu_guard::note_plan_rejected();
            }
            LegOutcome { encoded: true, drawn: false, rejected: (!was_rejected).then_some(message), recovered: false }
        }
    }
}

/// Is any plan this frame may draw rejected (so the frame must isolate)?
pub(super) fn rejected(plan: Option<&PassPlan>) -> bool {
    plan.is_some_and(|p| p.gpu_rejected_at.is_some())
}
