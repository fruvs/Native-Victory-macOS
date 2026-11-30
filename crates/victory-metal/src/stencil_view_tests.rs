use super::*;
use objc2_foundation::NSString;

#[test]
fn stencil_shader_view_gathers_green_and_tracks_changes_to_the_parent() {
    let Ok(metal) = Metal::new() else { return };
    let mut desc = TextureDesc::d2(Format::D32FloatS8, 2, 2);
    desc.render_target = true;
    let depth = metal.create_texture(&desc).unwrap();
    let view = metal.create_stencil_view(&depth, (0, 1)).unwrap().unwrap();
    assert_eq!(view.tex.pixelFormat(), MTLPixelFormat::X32_Stencil8);
    let color = metal
        .create_texture(&TextureDesc::d2(Format::R32Float, 2, 2))
        .unwrap();
    assert!(metal.create_stencil_view(&color, (0, 1)).unwrap().is_none());

    let library = metal.dev.newLibraryWithSource_options_error(&NSString::from_str(r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void probe(texture2d<float> stencil [[texture(0)]], device uint4* out [[buffer(0)]]) {
            constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
            out[0] = as_type<uint4>(stencil.gather(s, float2(0.5), int2(0), component::y));
            out[1] = as_type<uint4>(stencil.gather(s, float2(0.5), int2(0), component::x));
        }
    "#), None).unwrap();
    let function = library
        .newFunctionWithName(&NSString::from_str("probe"))
        .unwrap();
    let pipeline = metal
        .dev
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let queue = metal.dev.newCommandQueue().unwrap();
    let staging = metal
        .dev
        .newBufferWithLength_options(512, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let readback = metal
        .dev
        .newBufferWithLength_options(32, MTLResourceOptions::StorageModeShared)
        .unwrap();

    for [top_left, top_right, bottom_left, bottom_right] in [[0, 1, 5, 251], [3, 9, 17, 64]] {
        let bytes = staging.contents().as_ptr().cast::<u8>();
        // SAFETY: 256-byte rows cover two texels each and the preceding GPU command has completed.
        unsafe {
            bytes.write(top_left);
            bytes.add(1).write(top_right);
            bytes.add(256).write(bottom_left);
            bytes.add(257).write(bottom_right);
        }
        let command = queue.commandBuffer().unwrap();
        let blit = command.blitCommandEncoder().unwrap();
        // SAFETY: both rows and the texture region fit, and level and slice zero exist.
        unsafe {
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                &staging, 0, 256, 512, size([2, 2, 1]), &depth.tex, 0, 0, origin([0; 3]),
                MTLBlitOption::StencilFromDepthStencil,
            );
        }
        blit.endEncoding();
        let encoder = command.computeCommandEncoder().unwrap();
        encoder.setComputePipelineState(&pipeline);
        // SAFETY: the two bindings match the kernel and the readback holds both vectors.
        unsafe {
            encoder.setTexture_atIndex(Some(&view.tex), 0);
            encoder.setBuffer_offset_atIndex(Some(&readback), 0, 0);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size([1; 3]), size([1; 3]));
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
        // SAFETY: the completed command wrote eight u32 values into this shared buffer.
        let words =
            unsafe { std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u32>(), 8) };
        assert_eq!(
            &words[..4],
            &[bottom_left, bottom_right, top_right, top_left].map(u32::from)
        );
        assert_eq!(&words[4..], &[0; 4]);
    }
}
