mod common;

use common::ValidationContext;
use dashi::driver::command::{BeginRenderPass, CopyImageBuffer};
use dashi::*;
use serial_test::serial;

#[test]
#[serial]
fn float_depth_clear_copies_to_host_without_stencil_aspect() {
    let mut ctx = ValidationContext::headless(&Default::default()).unwrap();
    assert!(ctx.supports_depth_format(Format::D32F, SampleCount::S1));
    assert!(!ctx.supports_depth_format(Format::RGBA32F, SampleCount::S1));
    let image = ctx
        .make_image(&ImageInfo {
            dim: [2, 2, 1],
            format: Format::D32F,
            ..Default::default()
        })
        .unwrap();
    let buffer = ctx
        .make_buffer(&BufferInfo {
            byte_size: 16,
            visibility: MemoryVisibility::CpuAndGpu,
            ..Default::default()
        })
        .unwrap();
    let viewport = Viewport {
        area: FRect2D {
            x: 0.0,
            y: 0.0,
            w: 2.0,
            h: 2.0,
        },
        scissor: Rect2D {
            x: 0,
            y: 0,
            w: 2,
            h: 2,
        },
        ..Default::default()
    };
    let pass = ctx
        .make_render_pass(&RenderPassInfo {
            viewport,
            subpasses: &[SubpassDescription {
                depth_stencil_attachment: Some(&AttachmentDescription {
                    format: Format::D32F,
                    ..Default::default()
                }),
                color_attachments: &[],
                subpass_dependencies: &[],
            }],
            debug_name: "float depth clear",
        })
        .unwrap();
    let stream = CommandStream::new()
        .begin()
        .begin_render_pass(&BeginRenderPass {
            viewport,
            render_pass: pass,
            depth_attachment: Some(ImageView {
                img: image,
                aspect: AspectMask::Depth,
                ..Default::default()
            }),
            depth_clear: Some(ClearValue::DepthStencil {
                depth: 0.000001,
                stencil: 0,
            }),
            ..Default::default()
        })
        .stop_drawing()
        .copy_image_to_buffer(&CopyImageBuffer {
            src: image,
            dst: buffer,
            ..Default::default()
        })
        .end();
    let mut queue = ctx
        .begin_command_queue(QueueType::Graphics, "float depth readback", false)
        .unwrap();
    stream.append(&mut queue).unwrap();
    let fence = ctx.submit(&mut queue, &Default::default()).unwrap();
    ctx.wait(fence).unwrap();
    let values = ctx.map_buffer::<f32>(buffer.into()).unwrap();
    assert_eq!(values, &[0.000001; 4]);
    ctx.unmap_buffer(buffer).unwrap();
    ctx.destroy_cmd_queue(queue);
}
