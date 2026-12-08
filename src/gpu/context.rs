use super::execution::CommandRing;
#[cfg(all(
    feature = "vulkan",
    feature = "dashi-winit"
))]
use crate::gpu::vulkan::Display as VulkanDisplay;
#[cfg(feature = "webgpu")]
use crate::gpu::webgpu::Context as WebGpuContext;
use crate::gpu::{ContextFeatures, ContextInfo, GpuMemoryStats, VulkanContext};
use crate::{
    BindTable, BindTableLayout, Buffer, BufferStateRequirement, CommandQueue, ComputePipeline,
    ComputePipelineLayout, DisplayStatus, Fence, ImageView, NativeImageDescriptor, QueueType,
    Result, ShaderStageMask, SubmitInfo,
};

#[cfg(any(feature = "vulkan", feature = "webgpu"))]
enum ContextBackend {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanContext),
    #[cfg(feature = "webgpu")]
    WebGpu(WebGpuContext),
}

/// Public GPU context facade that dispatches to the selected backend.
#[cfg(any(feature = "vulkan", feature = "webgpu"))]
pub struct Context {
    backend: ContextBackend,
}

#[cfg(any(feature = "vulkan", feature = "webgpu"))]
impl Context {
    /// Returns VMA allocation statistics for Vulkan contexts. Other backends
    /// return `None` because they cannot report the same allocation scope.
    pub fn gpu_memory_stats(&self) -> Result<Option<GpuMemoryStats>> {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.gpu_memory_stats().map(Some),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => Ok(None),
        }
    }
    /// Construct a [`Context`] with windowing support.
    pub fn new(info: &ContextInfo) -> Result<Self> {
        #[cfg(feature = "webgpu")]
        {
            return Ok(Self {
                backend: ContextBackend::WebGpu(WebGpuContext::new(info)?),
            });
        }
        #[cfg(feature = "vulkan")]
        {
            return Ok(Self {
                backend: ContextBackend::Vulkan(VulkanContext::new(info)?),
            });
        }
        #[allow(unreachable_code)]
        Err(crate::gpu::vulkan::GPUError::Unimplemented(
            "No GPU backend enabled",
        ))
    }

    /// Construct a [`Context`] without any windowing support.
    pub fn headless(info: &ContextInfo) -> Result<Self> {
        #[cfg(feature = "webgpu")]
        {
            return Ok(Self {
                backend: ContextBackend::WebGpu(WebGpuContext::headless(info)?),
            });
        }
        #[cfg(feature = "vulkan")]
        {
            return Ok(Self {
                backend: ContextBackend::Vulkan(VulkanContext::headless(info)?),
            });
        }
        #[allow(unreachable_code)]
        Err(crate::gpu::vulkan::GPUError::Unimplemented(
            "No GPU backend enabled",
        ))
    }

    /// Explicitly destroy the context and release backend resources.
    pub fn destroy(self) {
        match self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy(),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy(),
        }
    }

    pub(crate) fn vulkan(&self) -> Option<&VulkanContext> {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => Some(ctx),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => Some(&*ctx),
        }
    }

    pub(crate) fn vulkan_mut(&mut self) -> Option<&mut VulkanContext> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => Some(ctx),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => Some(&mut *ctx),
        }
    }

    pub fn begin_command_queue(
        &mut self,
        queue_type: QueueType,
        debug_name: &str,
        is_secondary: bool,
    ) -> Result<CommandQueue> {
        self.pool_mut(queue_type).begin(debug_name, is_secondary)
    }

    pub fn submit_command_queue(
        &mut self,
        queue: &mut CommandQueue,
        info: &SubmitInfo,
    ) -> Result<crate::Handle<Fence>> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.submit(queue, info),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.submit(queue, info),
        }
    }

    pub fn wait_fence(&mut self, fence: crate::Handle<Fence>) -> Result<()> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.wait(fence),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.wait(fence),
        }
    }

    pub fn poll_fence(&mut self, fence: crate::Handle<Fence>) -> Result<bool> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.poll_fence(fence),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.poll_fence(fence),
        }
    }

    pub fn destroy_command_queue(&mut self, queue: CommandQueue) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy_cmd_queue(queue),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy_cmd_queue(queue),
        }
    }

    pub fn destroy_buffer(&mut self, handle: crate::Handle<Buffer>) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy_buffer(handle),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy_buffer(handle),
        }
    }

    pub fn destroy_bind_table(&mut self, handle: crate::Handle<BindTable>) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy_bind_table(handle),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy_bind_table(handle),
        }
    }

    pub fn override_bind_table_buffer_state(
        &mut self,
        table: crate::Handle<BindTable>,
        requirement: BufferStateRequirement,
    ) -> Result<()> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.override_bind_table_buffer_state(table, requirement),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_ctx) => Ok(()),
        }
    }

    pub fn bind_table_buffer_requirements(
        &self,
        table: crate::Handle<BindTable>,
        stages: ShaderStageMask,
    ) -> Vec<BufferStateRequirement> {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.bind_table_buffer_requirements(table, stages),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_ctx) => Vec::new(),
        }
    }

    pub fn destroy_bind_table_layout(&mut self, handle: crate::Handle<BindTableLayout>) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy_bind_table_layout(handle),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy_bind_table_layout(handle),
        }
    }

    /// Caller must wait for every submission using this pipeline to finish.
    pub fn destroy_graphics_pipeline(&mut self, handle: crate::Handle<crate::GraphicsPipeline>) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy_graphics_pipeline(handle),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy_graphics_pipeline(handle),
        }
    }

    /// Caller must retire pipelines using the layout before destroying it.
    pub fn destroy_graphics_pipeline_layout(
        &mut self,
        handle: crate::Handle<crate::GraphicsPipelineLayout>,
    ) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy_graphics_pipeline_layout(handle),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy_graphics_pipeline_layout(handle),
        }
    }

    pub fn destroy_compute_pipeline(&mut self, handle: crate::Handle<ComputePipeline>) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy_compute_pipeline(handle),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy_compute_pipeline(handle),
        }
    }

    pub fn destroy_compute_pipeline_layout(
        &mut self,
        handle: crate::Handle<ComputePipelineLayout>,
    ) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.destroy_compute_pipeline_layout(handle),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.destroy_compute_pipeline_layout(handle),
        }
    }

    /// Allocate `count` GPU timers for the active backend.
    pub fn init_gpu_timers(&mut self, count: usize) -> Result<()> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.init_gpu_timers(count),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => {
                #[cfg(target_arch = "wasm32")]
                return ctx.report_unimplemented("GPU timers");
                #[cfg(not(target_arch = "wasm32"))]
                return ctx.init_gpu_timers(count);
            }
        }
    }

    /// Remap recorded timer indices below `count` into a caller-owned query bank.
    /// `None` suppresses those timers while preserving timers outside the range.
    /// End the capture after recording/submitting its work; do not nest captures.
    /// Read results using physical indices after the submission completes.
    pub fn begin_gpu_timer_capture(&mut self, count: usize, base: Option<usize>) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.begin_gpu_timer_capture(count, base),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => {}
        }
    }

    /// Restore unmodified timer indices and return the logical indices begun in the capture.
    pub fn end_gpu_timer_capture(&mut self) -> Vec<usize> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.end_gpu_timer_capture(),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => Vec::new(),
        }
    }

    /// Read a completed timestamp interval without blocking. Call only after the
    /// owning submission completes to avoid reading a preceding use of the query.
    /// Returns None for unavailable, wrapped or unsupported timestamp pairs.
    pub fn get_gpu_timestamp_interval(
        &mut self,
        frame: usize,
    ) -> Option<crate::GpuTimestampInterval> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.get_gpu_timestamp_interval(frame),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => None,
        }
    }

    /// Return the elapsed GPU time for `frame` in milliseconds, if available.
    pub fn get_elapsed_gpu_time_ms(&mut self, frame: usize) -> Option<f32> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.get_elapsed_gpu_time_ms(frame),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => {
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = ctx;
                    None
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    ctx.get_elapsed_gpu_time_ms(frame)
                }
            }
        }
    }

    pub fn make_command_ring(&mut self, info: &crate::CommandQueueInfo2) -> Result<CommandRing> {
        CommandRing::new(self, info.debug_name, 3, info.queue_type)
    }

    #[cfg(all(
        feature = "vulkan",
        feature = "dashi-winit"
    ))]
    pub fn prepare_display_from_state(
        &mut self,
        display: &mut VulkanDisplay,
        close_requested: bool,
    ) -> Result<Option<DisplayStatus>> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.prepare_display_from_state(display, close_requested),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => Err(crate::GPUError::Unimplemented(
                "prepare_display_from_state requires the Vulkan winit display backend",
            )),
        }
    }

    #[cfg(all(
        feature = "vulkan",
        feature = "dashi-winit"
    ))]
    pub fn prepare_display(&mut self, display: &mut VulkanDisplay) -> Result<DisplayStatus> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.prepare_display(display),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => Err(crate::GPUError::Unimplemented(
                "prepare_display requires the Vulkan winit display backend",
            )),
        }
    }

    /// Query hardware feature support in API-agnostic terms.
    pub fn features(&self) -> ContextFeatures {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.features(),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.features(),
        }
    }

    pub fn native_image_descriptor(&mut self, image: ImageView) -> Result<NativeImageDescriptor> {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.native_image_descriptor(image),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_ctx) => Ok(NativeImageDescriptor::default()),
        }
    }

    pub(crate) fn backend_mut_ptr(&mut self) -> *mut VulkanContext {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx as *mut VulkanContext,
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(ctx) => ctx.backend_mut_ptr(),
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "webgpu"))]
impl std::ops::Deref for Context {
    type Target = VulkanContext;

    fn deref(&self) -> &Self::Target {
        self.vulkan().expect("Vulkan backend not active")
    }
}

#[cfg(any(feature = "vulkan", feature = "webgpu"))]
impl std::ops::DerefMut for Context {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.vulkan_mut().expect("Vulkan backend not active")
    }
}

#[cfg(all(feature = "vulkan", any(windows, unix)))]
impl Context {
    pub(super) fn external_vulkan(&self) -> Result<&VulkanContext> {
        #[allow(unreachable_patterns)]
        match &self.backend {
            ContextBackend::Vulkan(ctx) => Ok(ctx),
            _ => Err(crate::GPUError::Unimplemented(
                "External resources require Vulkan",
            )),
        }
    }
    pub(super) fn external_vulkan_mut(&mut self) -> Result<&mut VulkanContext> {
        #[allow(unreachable_patterns)]
        match &mut self.backend {
            ContextBackend::Vulkan(ctx) => Ok(ctx),
            _ => Err(crate::GPUError::Unimplemented(
                "External resources require Vulkan",
            )),
        }
    }
}

impl Context {
    /// Whether a sampled depth attachment supports the requested sample count.
    pub fn supports_depth_format(&self, format: crate::Format, samples: crate::SampleCount) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.supports_depth_format(format, samples),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => false,
        }
    }

    /// Whether compute shaders support subgroup election and arithmetic reductions.
    /// Query at pipeline initialization; this does not imply a fixed subgroup size.
    pub fn supports_compute_subgroup_arithmetic(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.supports_compute_subgroup_arithmetic(),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => false,
        }
    }

    pub fn mesh_shader_capabilities(&self) -> crate::MeshShaderCapabilities {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            ContextBackend::Vulkan(ctx) => ctx.mesh_shader_capabilities(),
            #[cfg(feature = "webgpu")]
            ContextBackend::WebGpu(_) => crate::MeshShaderCapabilities::default(),
        }
    }
}
